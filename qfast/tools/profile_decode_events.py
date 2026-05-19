#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime
from qfast.tools.profile_prefill_chunks import load_tokenizer, make_prompt
from qfast.tools.profile_prefill_events import OP_NAMES, LAYER_TYPE_NAMES, add_names


def set_qkvz_grouped_decode(mode: str) -> None:
    if mode == "v1":
        os.environ["QFAST_QKVZ_GROUPED_DECODE"] = "1"
    elif mode == "v2":
        os.environ["QFAST_QKVZ_GROUPED_DECODE"] = "2"
    else:
        os.environ.pop("QFAST_QKVZ_GROUPED_DECODE", None)


def set_mlp_decode_mode(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_MLP_DECODE_MODE", None)
    else:
        os.environ["QFAST_MLP_DECODE_MODE"] = mode


def set_mlp_down_mode(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_MLP_DOWN_MODE", None)
    else:
        os.environ["QFAST_MLP_DOWN_MODE"] = mode


def set_linear_proj_profile(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_LINEAR_PROJ_DECODE_PROFILE", None)
    else:
        os.environ["QFAST_LINEAR_PROJ_DECODE_PROFILE"] = mode


def prepare_prompt_state(runtime: QFastRuntime, prompt_ids: list[int]) -> str:
    if getattr(runtime, "_embed_weight_dtype", "") == "bf16":
        last_hidden = runtime.prefill_prefix_chunks_bf16_to_current(prompt_ids)
        if last_hidden and last_hidden != getattr(runtime, "_hidden_a", 0):
            runtime.copy_hidden_to_device(runtime.copy_hidden_to_host(last_hidden))
        return "bf16_chunk_prefill"

    last_hidden = 0
    for token_id in prompt_ids:
        hidden = runtime.embed_token_to_device(int(token_id))
        last_hidden = runtime.run_layers_from_device(hidden)
    if last_hidden and last_hidden != getattr(runtime, "_hidden_a", 0):
        runtime.copy_hidden_to_device(runtime.copy_hidden_to_host(last_hidden))
    return "token_warmup"


def summarize_decode(records: list[dict[str, Any]], steps: int) -> dict[str, Any]:
    measured_total = sum(float(r["ms"]) for r in records if r["op_name"] not in {"layer_total", "decode_layers_total"})
    by_op: dict[str, float] = defaultdict(float)
    by_token: dict[int, float] = defaultdict(float)
    by_token_op: dict[str, float] = defaultdict(float)
    by_layer_type_op: dict[str, float] = defaultdict(float)
    by_layer_total: dict[int, float] = defaultdict(float)
    event_record_count: dict[str, int] = defaultdict(int)
    mlp_gate_up_launches = 2 if os.environ.get("QFAST_MLP_DECODE_MODE") == "split" else 1
    kernels_per_record = {
        "decode_final_norm": 2,
        "lm_head": 1,
        "sampling_argmax": 2,
        "token_embedding": 1,
        "input_norm": 2,
        "int4_qkv_z_projection": 1,
        "int4_a_b_projection": 1,
        "linear_attention_scan": 2,
        "int4_o_projection": 1,
        "residual_norm": 3,
        "int4_gate_up_silu": mlp_gate_up_launches,
        "int4_down": 1,
        "down_residual": 1,
        "full_qkv_projection": 3,
        "rope_kv_write_attention": 1,
        "full_int4_o_projection": 1,
        "int4_qkv_only_projection": 1,
        "int4_z_only_projection": 1,
        "int4_a_only_projection": 1,
        "int4_b_only_projection": 1,
    }

    for row in records:
        op = str(row["op_name"])
        ms = float(row["ms"])
        token = int(row["chunk_index"])
        if op == "layer_total":
            by_layer_total[int(row["layer"])] += ms
            continue
        if op == "decode_layers_total":
            continue
        by_op[op] += ms
        by_token[token] += ms
        by_token_op[f"{token}::{op}"] += ms
        by_layer_type_op[f"{row['layer_type_name']}::{op}"] += ms
        event_record_count[op] += 1

    def rows_from(mapping: dict[Any, float], total: float) -> list[dict[str, Any]]:
        return [
            {"name": str(name), "ms": ms, "share": (ms / total) if total > 0 else 0.0}
            for name, ms in sorted(mapping.items(), key=lambda kv: kv[1], reverse=True)
        ]

    by_op_rows = rows_from(by_op, measured_total)
    return {
        "measured_operator_ms": measured_total,
        "measured_ms_per_token": measured_total / steps if steps > 0 else 0.0,
        "by_op": by_op_rows,
        "by_token": rows_from(by_token, measured_total),
        "by_token_op": rows_from(by_token_op, measured_total),
        "by_layer_type_op": rows_from(by_layer_type_op, measured_total),
        "by_layer_total": rows_from(by_layer_total, sum(by_layer_total.values())),
        "event_records_by_op": [
            {"name": name, "records": count, "records_per_token": count / steps if steps > 0 else 0.0}
            for name, count in sorted(event_record_count.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "kernel_launch_estimate_by_op": [
            {
                "name": name,
                "launches": count * kernels_per_record.get(name, 1),
                "launches_per_token": count * kernels_per_record.get(name, 1) / steps if steps > 0 else 0.0,
            }
            for name, count in sorted(
                event_record_count.items(),
                key=lambda kv: kv[1] * kernels_per_record.get(kv[0], 1),
                reverse=True,
            )
        ],
    }


def summarize_token_windows(records: list[dict[str, Any]], steps: int, window: int = 128) -> list[dict[str, Any]]:
    if steps <= 0:
        return []
    windows: list[dict[str, Any]] = []
    for start in range(0, steps, window):
        end = min(steps, start + window)
        rows = [
            row
            for row in records
            if start <= int(row["chunk_index"]) < end
            and row["op_name"] not in {"layer_total", "decode_layers_total"}
        ]
        total = sum(float(row["ms"]) for row in rows)
        by_op: dict[str, float] = defaultdict(float)
        for row in rows:
            by_op[str(row["op_name"])] += float(row["ms"])
        token_count = end - start
        top_ops = [
            {
                "name": name,
                "ms_per_token": ms / token_count if token_count > 0 else 0.0,
                "share": ms / total if total > 0 else 0.0,
            }
            for name, ms in sorted(by_op.items(), key=lambda kv: kv[1], reverse=True)[:12]
        ]
        windows.append(
            {
                "token_start": start,
                "token_end_exclusive": end,
                "tokens": token_count,
                "measured_ms_per_token": total / token_count if token_count > 0 else 0.0,
                "rope_kv_write_attention_ms_per_token": by_op.get("rope_kv_write_attention", 0.0) / token_count
                if token_count > 0
                else 0.0,
                "linear_attention_scan_ms_per_token": by_op.get("linear_attention_scan", 0.0) / token_count
                if token_count > 0
                else 0.0,
                "linear_input_projection_ms_per_token": (
                    by_op.get("int4_qkv_z_projection", 0.0)
                    + by_op.get("int4_a_b_projection", 0.0)
                    + by_op.get("int4_qkv_only_projection", 0.0)
                    + by_op.get("int4_z_only_projection", 0.0)
                    + by_op.get("int4_a_only_projection", 0.0)
                    + by_op.get("int4_b_only_projection", 0.0)
                )
                / token_count
                if token_count > 0
                else 0.0,
                "int4_qkv_z_projection_ms_per_token": by_op.get("int4_qkv_z_projection", 0.0) / token_count
                if token_count > 0
                else 0.0,
                "lm_head_ms_per_token": by_op.get("lm_head", 0.0) / token_count if token_count > 0 else 0.0,
                "top_ops": top_ops,
            }
        )
    return windows


def summarize_window_growth(windows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(windows) < 2:
        return {}
    first = windows[0]
    last = windows[-1]

    def ratio(key: str) -> float | None:
        base = float(first.get(key, 0.0))
        value = float(last.get(key, 0.0))
        return value / base if base > 0 else None

    return {
        "first_window": {"token_start": first["token_start"], "token_end_exclusive": first["token_end_exclusive"]},
        "last_window": {"token_start": last["token_start"], "token_end_exclusive": last["token_end_exclusive"]},
        "measured_ms_per_token_ratio": ratio("measured_ms_per_token"),
        "rope_kv_write_attention_ms_per_token_ratio": ratio("rope_kv_write_attention_ms_per_token"),
        "linear_attention_scan_ms_per_token_ratio": ratio("linear_attention_scan_ms_per_token"),
        "linear_input_projection_ms_per_token_ratio": ratio("linear_input_projection_ms_per_token"),
        "int4_qkv_z_projection_ms_per_token_ratio": ratio("int4_qkv_z_projection_ms_per_token"),
        "lm_head_ms_per_token_ratio": ratio("lm_head_ms_per_token"),
    }


def recommendation(summary: dict[str, Any]) -> dict[str, Any]:
    shares = {row["name"]: row["share"] for row in summary["by_op"]}
    int4_gemv = sum(
        shares.get(name, 0.0)
        for name in (
            "int4_qkv_z_projection",
            "int4_a_b_projection",
            "int4_o_projection",
            "int4_gate_up_silu",
            "int4_down",
            "full_qkv_projection",
            "full_int4_o_projection",
            "int4_qkv_only_projection",
            "int4_z_only_projection",
            "int4_a_only_projection",
            "int4_b_only_projection",
        )
    )
    kv_scan = shares.get("linear_attention_scan", 0.0) + shares.get("rope_kv_write_attention", 0.0)
    lm_head = shares.get("lm_head", 0.0)
    small_ops = sum(
        shares.get(name, 0.0)
        for name in (
            "decode_final_norm",
            "sampling_argmax",
            "token_embedding",
            "input_norm",
            "residual_norm",
            "down_residual",
        )
    )
    ranked = sorted(
        [
            ("int4_gemv", int4_gemv),
            ("kv_cache_attention_scan", kv_scan),
            ("lm_head", lm_head),
            ("small_op_fusion", small_ops),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "shares": {
            "int4_gemv": int4_gemv,
            "kv_cache_attention_scan": kv_scan,
            "lm_head": lm_head,
            "small_op_fusion": small_ops,
        },
        "priority_order": [{"target": name, "share": share} for name, share in ranked],
        "first_priority": ranked[0][0] if ranked else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA-event profile qfast decode by token/layer/operator.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--out", default="qfast/profiles/decode_events_latest.json")
    parser.add_argument("--qkvz-grouped-decode", choices=["off", "v1", "v2"], default="off")
    parser.add_argument("--mlp-decode-mode", choices=["default", "fused", "split"], default="default")
    parser.add_argument("--mlp-down-mode", choices=["default", "fused", "split"], default="default")
    parser.add_argument("--linear-proj-profile", choices=["default", "split"], default="default")
    args = parser.parse_args()
    set_qkvz_grouped_decode(args.qkvz_grouped_decode)
    set_mlp_decode_mode(args.mlp_decode_mode)
    set_mlp_down_mode(args.mlp_down_mode)
    set_linear_proj_profile(args.linear_proj_profile)

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    _, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    max_seq = max(args.max_seq, len(prompt_ids) + args.new_tokens + 8)
    runtime = QFastRuntime(model_dir=model_dir, qfast_path=args.qfast_path, max_seq=max_seq)
    try:
        runtime.reset_sequence_state()
        prompt_prepare_mode = prepare_prompt_state(runtime, prompt_ids)
        decode_strategy = runtime.decode_strategy_snapshot(use_graph=False, batch=1, q_len=1)
        runtime.prefill_profile_reset()
        runtime.splitseq_reset_hit_count()
        runtime.prefill_profile_enable(True)
        decode_wall_start = time.perf_counter()
        tokens = runtime.generate_argmax_bf16_from_current(args.new_tokens)
        decode_wall_seconds = time.perf_counter() - decode_wall_start
        runtime.prefill_profile_enable(False)
        splitseq_hits = runtime.splitseq_hit_count()
        records = add_names(runtime.prefill_profile_records())
    finally:
        try:
            runtime.prefill_profile_enable(False)
        finally:
            runtime.close()

    summary = summarize_decode(records, args.new_tokens)
    windows = summarize_token_windows(records, args.new_tokens)
    result = {
        "mode": "qfast-decode-events-profile",
        "prompt_actual_tokens": len(prompt_ids),
        "new_tokens": args.new_tokens,
        "generated_tokens": tokens,
        "prompt_prepare_mode": prompt_prepare_mode,
        "decode_strategy": decode_strategy,
        "decode_wall_seconds": decode_wall_seconds,
        "decode_wall_ms_per_token": decode_wall_seconds * 1000 / args.new_tokens,
        "decode_measured_ms_per_token": summary["measured_ms_per_token"],
        "splitseq_hit_count": splitseq_hits,
        "qkvz_grouped_decode": args.qkvz_grouped_decode,
        "mlp_decode_mode": args.mlp_decode_mode,
        "mlp_down_mode": args.mlp_down_mode,
        "linear_proj_profile": args.linear_proj_profile,
        "summary": summary,
        "token_window_summary": windows,
        "token_window_growth": summarize_window_growth(windows),
        "recommendation": recommendation(summary),
        "records": records,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("prompt_tokens:", len(prompt_ids))
    print("prompt_prepare_mode:", prompt_prepare_mode)
    print("new_tokens:", args.new_tokens)
    print("records:", len(records))
    print("decode_wall_ms_per_token:", round(result["decode_wall_ms_per_token"], 6))
    print("decode_measured_ms_per_token:", round(summary["measured_ms_per_token"], 6))
    print("splitseq_hit_count:", splitseq_hits)
    print("first_priority:", result["recommendation"]["first_priority"])
    for row in summary["by_op"][:14]:
        print("op:", row["name"], "ms:", round(row["ms"], 6), "share:", round(row["share"], 6))
    print("kernel_launch_estimate_top:")
    for row in summary["kernel_launch_estimate_by_op"][:8]:
        print("op:", row["name"], "launches_per_token:", round(row["launches_per_token"], 3))
    if windows:
        print("token_window_summary:")
        for row in windows:
            print(
                "window:",
                f"{row['token_start']}-{row['token_end_exclusive'] - 1}",
                "measured_ms_per_token:", round(row["measured_ms_per_token"], 6),
                "rope_kv_ms_per_token:", round(row["rope_kv_write_attention_ms_per_token"], 6),
            )
        if result["token_window_growth"]:
            print("token_window_growth:", json.dumps(result["token_window_growth"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
