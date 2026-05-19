#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime
from qfast.tools.profile_decode_events import add_names, prepare_prompt_state
from qfast.tools.profile_prefill_chunks import load_tokenizer, make_prompt


def summarize_full_attention_layers(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    layer_types: dict[int, str] = {}
    for row in records:
        if row["op_name"] in {"layer_total", "decode_layers_total"}:
            continue
        layer = int(row["layer"])
        layer_types[layer] = str(row["layer_type_name"])
        grouped[layer][str(row["op_name"])] += float(row["ms"])
    for layer, ops in sorted(grouped.items()):
        if layer_types.get(layer) != "full_attention":
            continue
        total = sum(ops.values())
        rows.append(
            {
                "layer": layer,
                "total_ms": total,
                "rope_kv_write_attention_ms": ops.get("rope_kv_write_attention", 0.0),
                "full_qkv_projection_ms": ops.get("full_qkv_projection", 0.0),
                "full_int4_o_projection_ms": ops.get("full_int4_o_projection", 0.0),
                "full_qk_norm_rope_ms": ops.get("full_qk_norm_rope", 0.0),
                "full_qk_scores_ms": ops.get("full_qk_scores", 0.0),
                "full_softmax_ms": ops.get("full_softmax", 0.0),
                "full_v_accumulate_ms": ops.get("full_v_accumulate", 0.0),
                "rope_share": ops.get("rope_kv_write_attention", 0.0) / total if total > 0 else 0.0,
            }
        )
    return rows


def parse_seq_lens(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("no sequence lengths provided")
    if any(v <= 0 for v in values):
        raise ValueError("sequence lengths must be positive")
    return values


def run_case(runtime: QFastRuntime, prompt_ids: list[int], decode_tokens: int, window: int) -> dict[str, Any]:
    runtime.reset_sequence_state()
    prompt_prepare_mode = prepare_prompt_state(runtime, prompt_ids)
    runtime.prefill_profile_reset()
    runtime.prefill_profile_enable(True)
    start = time.perf_counter()
    runtime.generate_argmax_bf16_from_current(decode_tokens)
    wall_seconds = time.perf_counter() - start
    runtime.prefill_profile_enable(False)
    records = add_names(runtime.prefill_profile_records())
    full_rows = summarize_full_attention_layers(records)
    windows = []
    if full_rows:
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in records:
            if row["op_name"] in {"layer_total", "decode_layers_total"}:
                continue
            if row["layer_type_name"] != "full_attention":
                continue
            grouped[int(row["chunk_index"]) // window].append(row)
        for idx, rows in sorted(grouped.items()):
            total = sum(float(r["ms"]) for r in rows)
            rope = sum(float(r["ms"]) for r in rows if r["op_name"] == "rope_kv_write_attention")
            qkv = sum(float(r["ms"]) for r in rows if r["op_name"] == "full_qkv_projection")
            o_proj = sum(float(r["ms"]) for r in rows if r["op_name"] == "full_int4_o_projection")
            windows.append(
                {
                    "window_index": idx,
                    "token_start": idx * window,
                    "token_end_exclusive": min(decode_tokens, (idx + 1) * window),
                    "measured_ms_per_token": total / len({int(r["chunk_index"]) for r in rows}),
                    "rope_kv_write_attention_ms_per_token": rope / len({int(r["chunk_index"]) for r in rows}),
                    "full_qkv_projection_ms_per_token": qkv / len({int(r["chunk_index"]) for r in rows}),
                    "full_int4_o_projection_ms_per_token": o_proj / len({int(r["chunk_index"]) for r in rows}),
                    "rope_share": rope / total if total > 0 else 0.0,
                }
            )
    return {
        "prompt_prepare_mode": prompt_prepare_mode,
        "wall_seconds": wall_seconds,
        "wall_ms_per_token": wall_seconds * 1000 / decode_tokens,
        "full_attention_layers": full_rows,
        "full_attention_windows": windows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile qfast full-attention layers over decode length.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--decode-lens", default="128,512,1024,2048")
    parser.add_argument("--max-seq", type=int, default=None)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--out", default="qfast/profiles/full_attention_layers_latest.json")
    args = parser.parse_args()

    decode_lens = parse_seq_lens(args.decode_lens)
    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    _, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    max_seq = args.max_seq if args.max_seq is not None else len(prompt_ids) + max(decode_lens) + 8

    runtime = QFastRuntime(model_dir=model_dir, qfast_path=args.qfast_path, max_seq=max_seq)
    rows: list[dict[str, Any]] = []
    try:
        for decode_tokens in decode_lens:
            if len(prompt_ids) + decode_tokens > max_seq:
                raise RuntimeError(f"max_seq too small for prompt={len(prompt_ids)} and decode={decode_tokens}")
            rows.append(run_case(runtime, prompt_ids, decode_tokens, args.window))
    finally:
        runtime.close()

    result = {
        "mode": "qfast-full-attention-layer-profile",
        "prompt_target_tokens": args.prompt_tokens,
        "prompt_actual_tokens": len(prompt_ids),
        "decode_lengths": decode_lens,
        "max_seq": max_seq,
        "window": args.window,
        "rows": rows,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("prompt_tokens:", len(prompt_ids))
    print("window:", args.window)
    for row in rows:
        print("decode_tokens:", row["full_attention_windows"][-1]["token_end_exclusive"] if row["full_attention_windows"] else 0)
        print("wall_ms_per_token:", round(row["wall_ms_per_token"], 6))
        for layer_row in row["full_attention_layers"][:4]:
            print(
                "layer:",
                layer_row["layer"],
                "total_ms:",
                round(layer_row["total_ms"], 6),
                "rope_ms:",
                round(layer_row["rope_kv_write_attention_ms"], 6),
                "rope_share:",
                round(layer_row["rope_share"], 6),
            )
        if row["full_attention_windows"]:
            first = row["full_attention_windows"][0]
            last = row["full_attention_windows"][-1]
            print(
                "window_growth:",
                json.dumps(
                    {
                        "first": first,
                        "last": last,
                        "rope_ratio": (last["rope_kv_write_attention_ms_per_token"] / first["rope_kv_write_attention_ms_per_token"])
                        if first["rope_kv_write_attention_ms_per_token"] > 0
                        else None,
                        "total_ratio": (last["measured_ms_per_token"] / first["measured_ms_per_token"])
                        if first["measured_ms_per_token"] > 0
                        else None,
                    },
                    sort_keys=True,
                ),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
