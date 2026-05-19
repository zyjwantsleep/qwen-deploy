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
from qfast.tools.profile_prefill_chunks import load_tokenizer, make_prompt
from qwen35.pure.cuda_fixed_plan import NUM_LAYERS


OP_NAMES = {
    0: "embedding",
    1: "layer_total",
    2: "input_norm",
    3: "int4_qkv_z_projection",
    4: "int4_a_b_projection",
    5: "linear_attention_scan",
    6: "int4_o_projection",
    7: "residual_norm",
    8: "int4_gate_up_silu",
    9: "int4_down",
    10: "down_residual",
    11: "full_qkv_projection",
    12: "rope_kv_write_attention",
    13: "full_int4_o_projection",
    14: "copy_back",
    15: "full_qk_norm_rope",
    16: "full_kv_write",
    17: "full_qk_scores",
    18: "full_softmax",
    19: "full_v_accumulate",
    20: "decode_final_norm",
    21: "lm_head",
    22: "sampling_argmax",
    23: "token_embedding",
    24: "decode_layers_total",
    25: "int4_qkv_only_projection",
    26: "int4_z_only_projection",
    27: "int4_a_only_projection",
    28: "int4_b_only_projection",
}

LAYER_TYPE_NAMES = {
    -1: "none",
    0: "linear_attention",
    1: "full_attention",
}


def add_names(records: list[dict[str, int | float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in records:
        row = dict(item)
        row["op_name"] = OP_NAMES.get(int(item["op"]), f"op_{item['op']}")
        row["layer_type_name"] = LAYER_TYPE_NAMES.get(int(item["layer_type"]), f"type_{item['layer_type']}")
        rows.append(row)
    return rows


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    measured_total = sum(float(r["ms"]) for r in records if r["op_name"] != "layer_total")
    layer_total = sum(float(r["ms"]) for r in records if r["op_name"] == "layer_total")

    by_op: dict[str, float] = defaultdict(float)
    by_layer_type_op: dict[str, float] = defaultdict(float)
    by_chunk: dict[int, float] = defaultdict(float)
    by_chunk_layer: dict[str, float] = defaultdict(float)
    by_layer: dict[int, float] = defaultdict(float)

    for row in records:
        op_name = str(row["op_name"])
        ms = float(row["ms"])
        if op_name == "layer_total":
            by_layer[int(row["layer"])] += ms
            continue
        by_op[op_name] += ms
        by_layer_type_op[f"{row['layer_type_name']}::{op_name}"] += ms
        by_chunk[int(row["chunk_index"])] += ms
        by_chunk_layer[f"{row['chunk_index']}::{row['layer']}"] += ms

    def rows_from(mapping: dict[Any, float], total: float) -> list[dict[str, Any]]:
        return [
            {
                "name": str(name),
                "ms": ms,
                "share": (ms / total) if total > 0 else 0.0,
            }
            for name, ms in sorted(mapping.items(), key=lambda kv: kv[1], reverse=True)
        ]

    return {
        "measured_operator_ms": measured_total,
        "layer_total_ms": layer_total,
        "by_op": rows_from(by_op, measured_total),
        "by_layer_type_op": rows_from(by_layer_type_op, measured_total),
        "by_chunk": rows_from(by_chunk, measured_total),
        "by_chunk_layer": rows_from(by_chunk_layer, measured_total),
        "by_layer_total": rows_from(by_layer, layer_total),
    }


def recommendation(summary: dict[str, Any]) -> dict[str, Any]:
    op_share = {row["name"]: row["share"] for row in summary["by_op"]}
    int4_proj = sum(
        op_share.get(name, 0.0)
        for name in (
            "int4_qkv_z_projection",
            "int4_a_b_projection",
            "int4_o_projection",
            "int4_gate_up_silu",
            "int4_down",
        )
    )
    linear_scan = op_share.get("linear_attention_scan", 0.0)
    rope_kv_attention = op_share.get("rope_kv_write_attention", 0.0)
    small_ops = sum(
        op_share.get(name, 0.0)
        for name in (
            "input_norm",
            "residual_norm",
            "down_residual",
            "copy_back",
        )
    )

    ranked = sorted(
        [
            ("int4_tile8x64_fused_dequant_matmul", int4_proj),
            ("linear_attention_chunk_scan", linear_scan),
            ("qkv_rope_kv_write_attention", rope_kv_attention),
            ("small_op_fusion", small_ops),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "shares": {
            "int4_projection_family": int4_proj,
            "linear_attention_scan": linear_scan,
            "rope_kv_write_attention": rope_kv_attention,
            "small_ops": small_ops,
        },
        "priority_order": [{"target": name, "share": share} for name, share in ranked],
        "first_priority": ranked[0][0] if ranked else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA-event profile qfast prefill by chunk/layer/operator.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=1200)
    parser.add_argument("--layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--out", default="qfast/profiles/prefill_events_latest.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    _, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    chunks = [prompt_ids[i : i + args.chunk] for i in range(0, len(prompt_ids), args.chunk)]

    runtime = QFastRuntime(
        model_dir=model_dir,
        qfast_path=args.qfast_path,
        max_seq=max(args.max_seq, len(prompt_ids) + 8),
    )
    wall_start = time.perf_counter()
    try:
        runtime.reset_sequence_state()
        runtime.prefill_profile_reset()
        runtime.prefill_profile_enable(True)
        seq = 0
        for index, chunk in enumerate(chunks):
            runtime.prefill_profile_set_chunk(index, seq, len(chunk))
            runtime.prefill_prefix_chunk_bf16_to_current(chunk, layers=args.layers)
            seq += len(chunk)
        runtime.prefill_profile_enable(False)
        wall_seconds = time.perf_counter() - wall_start
        records = add_names(runtime.prefill_profile_records())
    finally:
        try:
            runtime.prefill_profile_enable(False)
        finally:
            runtime.close()

    summary = summarize(records)
    result = {
        "mode": "qfast-prefill-events-profile",
        "profile_note": (
            "Full-attention detail records are profiling probes. They split the fused "
            "attention kernel into QK norm/RoPE bucket, KV write, QK scores, softmax, "
            "and V accumulate for bottleneck attribution; wall time includes probe overhead."
        ),
        "prompt_target_tokens": args.prompt_tokens,
        "prompt_actual_tokens": len(prompt_ids),
        "chunk_size": args.chunk,
        "chunk_count": len(chunks),
        "layers": args.layers,
        "wall_seconds": wall_seconds,
        "wall_ms_per_token": wall_seconds * 1000 / len(prompt_ids),
        "summary": summary,
        "recommendation": recommendation(summary),
        "records": records,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("prompt_tokens:", len(prompt_ids))
    print("chunk_size:", args.chunk)
    print("wall_ms_per_token:", round(result["wall_ms_per_token"], 6))
    print("records:", len(records))
    print("measured_operator_ms:", round(summary["measured_operator_ms"], 6))
    print("first_priority:", result["recommendation"]["first_priority"])
    for row in summary["by_op"][:12]:
        print("op:", row["name"], "ms:", round(row["ms"], 6), "share:", round(row["share"], 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
