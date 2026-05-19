#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.runtime.real_kv_dump import full_layer_seq_snapshot, scan_full_attn_cache_nonzero
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qwen35.pure.cuda_fixed_plan import LAYER_TYPES


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated non-negative integers")
    return values


def select_full_layers(text: str) -> list[int]:
    if text.strip().lower() == "all":
        return [i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"]
    return parse_ints(text)


def make_prompt_ids(tokenizer, tokens: int) -> list[int]:
    base = (
        "qfast long context physical KV mapping trace. "
        "The payload repeats enough text to fill a deterministic token stream. "
    )
    text = base
    while len(tokenizer.encode(text).ids) < tokens:
        text += base
    return list(tokenizer.encode(text).ids)[:tokens]


def summarize_nonzero(rows: list[dict[str, Any]]) -> dict[str, Any]:
    nonzero = [row for row in rows if row["valid_nonzero"]]
    if not nonzero:
        return {
            "nonzero_block_count": 0,
            "first_nonzero_start": None,
            "last_nonzero_end": None,
            "nonzero_tokens_capacity": 0,
        }
    return {
        "nonzero_block_count": len(nonzero),
        "first_nonzero_start": min(row["physical_start"] for row in nonzero),
        "last_nonzero_end": max(row["physical_end"] for row in nonzero),
        "nonzero_tokens_capacity": sum(row["physical_end"] - row["physical_start"] for row in nonzero),
    }


def map_logical_regions(seq_len: int, *, recent_tokens: int, selected_old_tokens: int, block_tokens: int) -> dict[str, Any]:
    recent_start = max(0, seq_len - recent_tokens)
    selected_end = min(recent_start, selected_old_tokens)
    return {
        "selected_old_logical": {"start": 0, "end": selected_end},
        "unrelated_old_logical": {"start": selected_end, "end": recent_start},
        "recent_logical": {"start": recent_start, "end": seq_len},
        "block_tokens": block_tokens,
        "note": "logical ranges are not physical cache ranges unless mapping_mode is linear.",
    }


def capture_snapshot(runtime: QFastRuntime, session: QFastSession, *, layers: list[int], block_tokens: int, recent_tokens: int, selected_old_tokens: int) -> dict[str, Any]:
    seq_rows = full_layer_seq_snapshot(runtime)
    seq_by_layer = {row["layer"]: row for row in seq_rows}
    layer_rows = []
    for layer in layers:
        scan = scan_full_attn_cache_nonzero(runtime, layer, token_start=0, token_end=runtime.max_seq, block_tokens=block_tokens)
        physical_rows = [
            {
                "physical_start": row.token_start,
                "physical_end": row.token_end,
                "valid_nonzero": row.valid_nonzero,
                "k_abs_max": row.k_abs_max,
                "v_abs_max": row.v_abs_max,
            }
            for row in scan
        ]
        seq = seq_by_layer.get(layer, {"item_seq": 0, "dispatch_full_seq": 0})
        logical_end = int(session.seq_len)
        physical_end = int(seq["item_seq"])
        dispatch_end = int(seq["dispatch_full_seq"])
        linear = logical_end == physical_end == dispatch_end
        layer_rows.append(
            {
                "layer": layer,
                "session_seq_len": logical_end,
                "item_seq": physical_end,
                "dispatch_full_seq": dispatch_end,
                "mapping_mode": "linear" if linear else "nonlinear_or_windowed",
                "logical_to_physical_assumption_safe": bool(linear),
                "physical_summary": summarize_nonzero(physical_rows),
                "physical_blocks": physical_rows,
            }
        )
    return {
        "session_seq_len": int(session.seq_len),
        "full_layer_seq": seq_rows,
        "logical_regions": map_logical_regions(
            int(session.seq_len),
            recent_tokens=recent_tokens,
            selected_old_tokens=selected_old_tokens,
            block_tokens=block_tokens,
        ),
        "layers": layer_rows,
    }


def fill_session(session: QFastSession, prompt_ids: list[int], *, mode: str, targets: list[int], capture) -> str:
    if mode == "chunked":
        session.prefill_ids(prompt_ids)
        capture(len(prompt_ids))
        return "chunked"
    if mode == "token":
        target_set = set(targets)
        for index, token_id in enumerate(prompt_ids, start=1):
            session.append_token(int(token_id))
            if index in target_set:
                capture(index)
        session.sync_cpp_tokens()
        return "token"
    if mode != "auto":
        raise ValueError(f"unknown fill mode: {mode}")
    try:
        session.prefill_ids(prompt_ids)
        capture(len(prompt_ids))
        return "chunked"
    except Exception:
        session.reset()
        return fill_session(session, prompt_ids, mode="token", targets=targets, capture=capture)


def main() -> int:
    parser = argparse.ArgumentParser(description="Trace logical KV positions against physical full-attn cache slots.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--targets", type=parse_ints, default=parse_ints("1024,2048,4096"))
    parser.add_argument("--layers", type=select_full_layers, default=select_full_layers("3,7"))
    parser.add_argument("--block-tokens", type=int, default=512)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--selected-old-tokens", type=int, default=4096)
    parser.add_argument("--fill-mode", choices=["auto", "chunked", "token"], default="token")
    parser.add_argument("--max-seq-margin", type=int, default=64)
    parser.add_argument("--out", default="qfast/profiles/kv_physical_mapping_trace_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    prompt_ids = make_prompt_ids(tokenizer, args.prompt_tokens)
    targets = sorted({target for target in args.targets if 0 < target <= len(prompt_ids)})
    if len(prompt_ids) not in targets:
        targets.append(len(prompt_ids))
    runtime = QFastRuntime(
        model_dir=Path(args.model_dir),
        qfast_path=args.qfast_path,
        max_seq=args.prompt_tokens + args.max_seq_margin,
    )
    session = QFastSession(runtime)
    snapshots: list[dict[str, Any]] = []

    def capture(label_tokens: int) -> None:
        snap = capture_snapshot(
            runtime,
            session,
            layers=args.layers,
            block_tokens=args.block_tokens,
            recent_tokens=args.recent_tokens,
            selected_old_tokens=args.selected_old_tokens,
        )
        snap["target_tokens"] = int(label_tokens)
        snapshots.append(snap)

    try:
        fill_used = fill_session(session, prompt_ids, mode=args.fill_mode, targets=targets, capture=capture)
        runtime.kv_block_table.relabel(
            total_logical_tokens=session.seq_len,
            recent_tokens=args.recent_tokens,
            selected_block_ids=(),
        )
    finally:
        runtime.close()

    result = {
        "mode": "kv-physical-mapping-trace",
        "prompt_tokens": len(prompt_ids),
        "targets": targets,
        "layers": args.layers,
        "block_tokens": args.block_tokens,
        "recent_tokens": args.recent_tokens,
        "selected_old_tokens": args.selected_old_tokens,
        "fill_mode": args.fill_mode,
        "fill_used": fill_used,
        "env": {
            "QFAST_DECODE_DISABLE_DISPATCH": os.environ.get("QFAST_DECODE_DISABLE_DISPATCH"),
            "QFAST_DECODE_DISPATCH_MAX_KV_LEN": os.environ.get("QFAST_DECODE_DISPATCH_MAX_KV_LEN"),
            "QFAST_FULL_ATTN_DECODE_WINDOW": os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW"),
            "QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ": os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"),
        },
        "snapshots": snapshots,
        "kv_block_table": runtime.kv_block_table.to_dict(),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("mode:", result["mode"])
    print("trace_path:", out_path)
    print("target\tlayer\tseq\titem_seq\tfull_seq\tmapping\tnonzero_range")
    for snap in snapshots:
        for row in snap["layers"]:
            summary = row["physical_summary"]
            print(
                f"{snap['target_tokens']}\t{row['layer']}\t{row['session_seq_len']}\t"
                f"{row['item_seq']}\t{row['dispatch_full_seq']}\t{row['mapping_mode']}\t"
                f"{summary['first_nonzero_start']}..{summary['last_nonzero_end']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
