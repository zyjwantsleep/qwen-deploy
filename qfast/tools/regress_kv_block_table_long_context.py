#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.old_kv_int8 import attention_output, pack_int8_symmetric, tensor_error, unpack_int8_symmetric
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.runtime.real_kv_dump import dump_full_attn_cache_entry
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, LAYER_TYPES


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_paths(text: str) -> list[str]:
    allowed = {"normal", "fallback", "windowed"}
    values = [item.strip() for item in text.split(",") if item.strip()]
    bad = [item for item in values if item not in allowed]
    if bad or not values:
        raise argparse.ArgumentTypeError(f"expected comma-separated paths from {sorted(allowed)}")
    return values


@contextmanager
def decode_env(path: str, *, window: int):
    keys = ["QFAST_DECODE_DISABLE_DISPATCH", "QFAST_DECODE_DISPATCH_MAX_KV_LEN", "QFAST_FULL_ATTN_DECODE_WINDOW"]
    old = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        if path == "fallback":
            os.environ["QFAST_DECODE_DISABLE_DISPATCH"] = "1"
        elif path == "windowed":
            os.environ["QFAST_DECODE_DISABLE_DISPATCH"] = "1"
            os.environ["QFAST_FULL_ATTN_DECODE_WINDOW"] = str(int(window))
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def make_prompt_ids(tokenizer, tokens: int) -> list[int]:
    base = (
        "qfast KV block table long-context consistency regression. "
        "This deterministic prompt covers recent raw context, selected old chunks, unrelated old chunks, "
        "windowed decode, fallback decode, chunk prefill, and INT8 KV candidates.\n"
    )
    text = base
    while len(tokenizer.encode(text).ids) < tokens:
        text += base
    return list(tokenizer.encode(text).ids)[:tokens]


def probe_query(seed: str) -> np.ndarray:
    values = [ord(ch) for ch in seed] or [1]
    arr = np.zeros((FULL_NUM_HEADS, FULL_HEAD_DIM), dtype=np.float32)
    for h in range(FULL_NUM_HEADS):
        for d in range(FULL_HEAD_DIM):
            arr[h, d] = float(((values[(h * 17 + d) % len(values)] % 101) - 50) / 50.0)
    return arr


def selected_ids_for_old_prefix(runtime: QFastRuntime, *, selected_old_tokens: int, recent_tokens: int, total_tokens: int) -> list[int]:
    recent_start = max(0, total_tokens - recent_tokens)
    selected_end = min(recent_start, selected_old_tokens)
    return [
        entry.block_id
        for entry in runtime.kv_block_table.entries_for_logical_range(0, selected_end)
        if entry.valid
    ]


def sample_entries(entries, *, samples_per_status: int):
    rows = list(entries)
    if len(rows) <= samples_per_status:
        return rows
    picks = [rows[0]]
    if samples_per_status >= 3:
        picks.append(rows[len(rows) // 2])
    if samples_per_status >= 2:
        picks.append(rows[-1])
    if samples_per_status > 3:
        step = max(1, len(rows) // samples_per_status)
        picks = [rows[min(i * step, len(rows) - 1)] for i in range(samples_per_status)]
    out = []
    seen = set()
    for item in picks:
        if item.block_id in seen:
            continue
        out.append(item)
        seen.add(item.block_id)
    return out


def validate_table(runtime: QFastRuntime, *, path: str, total_tokens: int) -> dict[str, Any]:
    full_layers = {i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"}
    valid_paths = {"chunk_prefill", "normal_dispatch_decode", "fallback_decode", "windowed_decode", "graph_decode"}
    errors: list[str] = []
    status_counts: dict[str, int] = {}
    path_counts: dict[str, int] = {}
    invalid_count = 0
    nonlinear_valid = 0
    for entry in runtime.kv_block_table.entries:
        status_counts[entry.status] = status_counts.get(entry.status, 0) + 1
        path_counts[entry.write_path] = path_counts.get(entry.write_path, 0) + 1
        if entry.layer not in full_layers:
            errors.append(f"block {entry.block_id}: non-full-attn layer {entry.layer}")
        if entry.write_path not in valid_paths:
            errors.append(f"block {entry.block_id}: bad write_path {entry.write_path}")
        if entry.logical_start < 0 or entry.logical_end > total_tokens or entry.logical_end <= entry.logical_start:
            errors.append(f"block {entry.block_id}: bad logical range {entry.logical_start}-{entry.logical_end}")
        if entry.physical_start < 0 or entry.physical_end < entry.physical_start:
            errors.append(f"block {entry.block_id}: bad physical range {entry.physical_start}-{entry.physical_end}")
        if entry.valid and entry.physical_end <= entry.physical_start:
            errors.append(f"block {entry.block_id}: valid entry has empty physical range")
        if not entry.valid:
            invalid_count += 1
            if entry.status != "released":
                errors.append(f"block {entry.block_id}: invalid entry status is {entry.status}, expected released")
        if entry.valid and not entry.linear:
            nonlinear_valid += 1
    if path == "normal" and path_counts.get("normal_dispatch_decode", 0) <= 0:
        errors.append("normal path did not record normal_dispatch_decode")
    if path == "fallback" and path_counts.get("fallback_decode", 0) <= 0:
        errors.append("fallback path did not record fallback_decode")
    if path == "windowed" and path_counts.get("windowed_decode", 0) <= 0:
        errors.append("windowed path did not record windowed_decode")
    if path == "windowed" and invalid_count <= 0:
        errors.append("windowed path did not release any overwritten physical KV entries")
    return {
        "ok": not errors,
        "errors": errors[:50],
        "entry_count": len(runtime.kv_block_table.entries),
        "status_counts": status_counts,
        "path_counts": path_counts,
        "invalid_count": invalid_count,
        "nonlinear_valid_count": nonlinear_valid,
    }


def profile_int8_from_table(runtime: QFastRuntime, *, samples_per_status: int, layers: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    wanted = {"recent_raw", "selected_old", "unrelated_old"}
    for status in sorted(wanted):
        entries = [
            entry
            for entry in runtime.kv_block_table.entries_for_status(status)
            if entry.layer in layers and entry.physical_tokens > 0
        ]
        for entry in sample_entries(entries, samples_per_status=samples_per_status):
            dump = dump_full_attn_cache_entry(runtime, entry)
            q = probe_query(f"{entry.layer}:{status}:{entry.logical_start}:{entry.physical_start}")
            k_pack = pack_int8_symmetric(dump.cache_keys)
            v_pack = pack_int8_symmetric(dump.cache_values)
            k_restore = unpack_int8_symmetric(k_pack)
            v_restore = unpack_int8_symmetric(v_pack)
            out_ref = attention_output(q, dump.cache_keys, dump.cache_values)
            out_int8 = attention_output(q, k_restore, v_restore)
            rows.append(
                {
                    "block_id": entry.block_id,
                    "layer": entry.layer,
                    "status": status,
                    "logical_start": entry.logical_start,
                    "logical_end": entry.logical_end,
                    "physical_start": entry.physical_start,
                    "physical_end": entry.physical_end,
                    "write_path": entry.write_path,
                    "linear": entry.linear,
                    "token_count": dump.token_count,
                    "k_error": tensor_error(dump.cache_keys, k_restore),
                    "v_error": tensor_error(dump.cache_values, v_restore),
                    "attention_error": tensor_error(out_ref, out_int8),
                    "ratio": (k_pack.bytes + v_pack.bytes)
                    / max(1, 2 * dump.token_count * dump.heads * dump.head_dim * 2),
                }
            )
    return rows


def run_case(args, tokenizer, *, target: int, path: str) -> dict[str, Any]:
    prefill_tokens = target - args.decode_tokens
    prefix_tokens = min(prefill_tokens, args.prefill_prefix_tokens)
    prompt_ids = make_prompt_ids(tokenizer, prefix_tokens)
    decode_ids = make_prompt_ids(tokenizer, args.decode_tokens + 8)[: args.decode_tokens]
    runtime = QFastRuntime(
        model_dir=Path(args.model_dir),
        qfast_path=args.qfast_path,
        max_seq=target + args.max_seq_margin,
    )
    session = QFastSession(runtime)
    try:
        session.prefill_ids(prompt_ids)
        fill_decode_tokens = prefill_tokens - prefix_tokens
        if path == "normal":
            remaining_fill = fill_decode_tokens
            while remaining_fill > 0:
                take = min(int(args.fill_decode_chunk), remaining_fill)
                session.generate_argmax_fast(take, use_graph=False)
                remaining_fill -= take
            with decode_env(path, window=args.window_tokens):
                for token_id in decode_ids:
                    session.append_token(int(token_id))
        else:
            fill_ids = make_prompt_ids(tokenizer, fill_decode_tokens + args.decode_tokens + 8)
            fill_ids = fill_ids[:fill_decode_tokens]
            with decode_env(path, window=args.window_tokens):
                for token_id in fill_ids:
                    session.append_token(int(token_id))
                for token_id in decode_ids:
                    session.append_token(int(token_id))
        total_tokens = session.seq_len
        selected_ids = selected_ids_for_old_prefix(
            runtime,
            selected_old_tokens=args.selected_old_tokens,
            recent_tokens=args.recent_tokens,
            total_tokens=total_tokens,
        )
        runtime.kv_block_table.relabel(
            total_logical_tokens=total_tokens,
            recent_tokens=args.recent_tokens,
            selected_block_ids=selected_ids,
        )
        validation = validate_table(runtime, path=path, total_tokens=total_tokens)
        int8_rows = profile_int8_from_table(runtime, samples_per_status=args.samples_per_status, layers=args.layers)
        result = {
            "target": target,
            "path": path,
            "prefill_tokens": prefix_tokens,
            "normal_fill_decode_tokens": fill_decode_tokens,
            "decode_tokens": args.decode_tokens,
            "session_seq_len": total_tokens,
            "selected_block_ids_sample": selected_ids[:32],
            "selected_block_count": len(selected_ids),
            "validation": validation,
            "int8_rows": int8_rows,
            "kv_block_table": runtime.kv_block_table.to_dict() if args.include_table else None,
        }
    finally:
        runtime.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Regress qfast KV block table consistency on long-context paths.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--targets", type=parse_ints, default=parse_ints("8192,16384,24576"))
    parser.add_argument("--paths", type=parse_paths, default=parse_paths("normal,fallback,windowed"))
    parser.add_argument("--decode-tokens", type=int, default=2)
    parser.add_argument("--prefill-prefix-tokens", type=int, default=8190)
    parser.add_argument("--fill-decode-chunk", type=int, default=512)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--selected-old-tokens", type=int, default=4096)
    parser.add_argument("--window-tokens", type=int, default=2048)
    parser.add_argument("--layers", type=parse_ints, default=parse_ints("3,7,11,15"))
    parser.add_argument("--samples-per-status", type=int, default=1)
    parser.add_argument("--max-seq-margin", type=int, default=64)
    parser.add_argument("--include-table", action="store_true")
    parser.add_argument("--out", default="qfast/profiles/kv_block_table_long_context_regression_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    cases = []
    for target in args.targets:
        for path in args.paths:
            print(f"running target={target} path={path}", flush=True)
            try:
                cases.append(run_case(args, tokenizer, target=target, path=path))
            except Exception as exc:
                cases.append(
                    {
                        "target": target,
                        "path": path,
                        "prefill_tokens": min(target - args.decode_tokens, args.prefill_prefix_tokens),
                        "normal_fill_decode_tokens": max(0, target - args.decode_tokens - args.prefill_prefix_tokens),
                        "decode_tokens": args.decode_tokens,
                        "session_seq_len": None,
                        "selected_block_ids_sample": [],
                        "selected_block_count": 0,
                        "validation": {
                            "ok": False,
                            "errors": [f"{type(exc).__name__}: {exc}"],
                            "entry_count": 0,
                            "status_counts": {},
                            "path_counts": {},
                            "invalid_count": 0,
                            "nonlinear_valid_count": 0,
                        },
                        "int8_rows": [],
                        "kv_block_table": None,
                    }
                )
    summary = {
        "case_count": len(cases),
        "failed_cases": [
            {"target": case["target"], "path": case["path"], "errors": case["validation"]["errors"]}
            for case in cases
            if not case["validation"]["ok"]
        ],
        "max_attention_mean_abs": max(
            (row["attention_error"]["mean_abs"] for case in cases for row in case["int8_rows"]),
            default=0.0,
        ),
        "min_attention_cosine": min(
            (row["attention_error"]["cosine"] for case in cases for row in case["int8_rows"]),
            default=1.0,
        ),
    }
    result = {
        "mode": "kv-block-table-long-context-regression",
        "targets": args.targets,
        "paths": args.paths,
        "recent_tokens": args.recent_tokens,
        "selected_old_tokens": args.selected_old_tokens,
        "window_tokens": args.window_tokens,
        "layers": args.layers,
        "samples_per_status": args.samples_per_status,
        "summary": summary,
        "cases": cases,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("failed_cases:", len(summary["failed_cases"]))
    print("max_attention_mean_abs:", f"{summary['max_attention_mean_abs']:.6f}")
    print("min_attention_cosine:", f"{summary['min_attention_cosine']:.8f}")
    print("target\tpath\tok\tentries\tstatuses\tpaths\tint8_rows")
    for case in cases:
        print(
            f"{case['target']}\t{case['path']}\t{case['validation']['ok']}\t"
            f"{case['validation']['entry_count']}\t{case['validation']['status_counts']}\t"
            f"{case['validation']['path_counts']}\t{len(case['int8_rows'])}"
        )
    return 1 if summary["failed_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
