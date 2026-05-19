#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import (
    FULL_HEAD_DIM,
    FULL_NUM_HEADS,
    FULL_NUM_KV_HEADS,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LAYER_TYPES,
    LINEAR_CHANNELS,
    LINEAR_CONV_KERNEL,
    LINEAR_KEY_DIM,
    LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
)


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def bytes_to_mib(value: int | float) -> float:
    return float(value) / (1024.0 * 1024.0)


def smi_memory() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    except Exception:
        return None
    total, used, free = [int(item.strip()) for item in out.split(",")]
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def qfast_weight_breakdown(qfast_path: Path) -> dict[str, Any]:
    qfast = QFastFile(qfast_path)
    by_role: dict[str, int] = {}
    by_dtype_layout: dict[str, int] = {}
    for item in qfast.tensors:
        by_role[item.role] = by_role.get(item.role, 0) + item.payload_size
        key = f"{item.dtype}::{item.layout}"
        by_dtype_layout[key] = by_dtype_layout.get(key, 0) + item.payload_size
    return {
        "total_bytes": sum(item.payload_size for item in qfast.tensors),
        "total_mib": bytes_to_mib(sum(item.payload_size for item in qfast.tensors)),
        "by_role": [
            {"name": name, "bytes": value, "mib": bytes_to_mib(value)}
            for name, value in sorted(by_role.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "by_dtype_layout": [
            {"name": name, "bytes": value, "mib": bytes_to_mib(value)}
            for name, value in sorted(by_dtype_layout.items(), key=lambda kv: kv[1], reverse=True)
        ],
    }


def runtime_ledger(max_seq: int, *, kv_cache_dtype_bytes: int, prefill_chunk: int, logits_blocks: int) -> dict[str, Any]:
    full_layers = sum(1 for item in LAYER_TYPES if item == "full_attention")
    linear_layers = sum(1 for item in LAYER_TYPES if item == "linear_attention")
    flat = FULL_NUM_HEADS * FULL_HEAD_DIM
    kv_flat = FULL_NUM_KV_HEADS * FULL_HEAD_DIM
    split_tiles = (max_seq + 31) // 32
    logit_tile_count = (VOCAB_SIZE + 7) // 8
    logit_block_capacity = max(logits_blocks, logit_tile_count)

    full_kv_cache = full_layers * 2 * max_seq * flat * kv_cache_dtype_bytes
    linear_conv_state = linear_layers * LINEAR_CHANNELS * LINEAR_CONV_KERNEL * 4
    linear_recurrent_state = linear_layers * LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM * 4

    single_scratch_counts = {
        "norm": HIDDEN_SIZE,
        "partial": 8,
        "mixed": LINEAR_CHANNELS,
        "a": LINEAR_VALUE_HEADS,
        "b": LINEAR_VALUE_HEADS,
        "z": LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
        "conv_out": LINEAR_CHANNELS,
        "core": LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
        "attn_out": HIDDEN_SIZE,
        "residual": HIDDEN_SIZE,
        "post": HIDDEN_SIZE,
        "gate": INTERMEDIATE_SIZE,
        "up": INTERMEDIATE_SIZE,
        "mid": INTERMEDIATE_SIZE,
        "mlp": HIDDEN_SIZE,
        "q_raw": flat * 2,
        "k_raw": kv_flat,
        "v_raw": kv_flat,
        "query": flat,
        "q_gate": flat,
        "gated": flat,
    }
    single_scratch = sum(single_scratch_counts.values()) * 4
    hidden_pingpong = 2 * HIDDEN_SIZE * 4
    prefill_buffers = (
        prefill_chunk * HIDDEN_SIZE * 4 * 6
        + prefill_chunk * 8 * 4
        + prefill_chunk * LINEAR_CHANNELS * 4 * 2
        + prefill_chunk * LINEAR_VALUE_HEADS * 4 * 2
        + prefill_chunk * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM * 4 * 2
        + prefill_chunk * flat * 2 * 4
        + prefill_chunk * kv_flat * 4 * 2
        + prefill_chunk * flat * 4
        + prefill_chunk * INTERMEDIATE_SIZE * 4
    )
    prefill_scores = prefill_chunk * FULL_NUM_HEADS * max_seq * 4
    splitseq_scratch = 2 * FULL_NUM_HEADS * split_tiles * 4 + split_tiles * flat * 4
    logits_scratch = (
        VOCAB_SIZE * 4
        + logit_tile_count * 4
        + logit_block_capacity * 4 * 2
        + 4
        + 4
        + 256 * 4
        + 256 * 4
    )
    final_norm = HIDDEN_SIZE * 4
    runtime_non_weight = (
        full_kv_cache
        + linear_conv_state
        + linear_recurrent_state
        + single_scratch
        + hidden_pingpong
        + prefill_buffers
        + prefill_scores
        + splitseq_scratch
        + logits_scratch
        + final_norm
    )
    rows = [
        ("full_attn_kv_cache", full_kv_cache),
        ("linear_recurrent_state", linear_recurrent_state),
        ("linear_conv_state", linear_conv_state),
        ("single_token_scratch", single_scratch),
        ("hidden_pingpong", hidden_pingpong),
        ("prefill_buffers", prefill_buffers),
        ("prefill_scores", prefill_scores),
        ("splitseq_scratch", splitseq_scratch),
        ("logits_scratch", logits_scratch),
        ("final_norm", final_norm),
    ]
    return {
        "max_seq": max_seq,
        "full_layers": full_layers,
        "linear_layers": linear_layers,
        "kv_cache_dtype_bytes": kv_cache_dtype_bytes,
        "bytes_per_token": full_layers * 2 * flat * kv_cache_dtype_bytes,
        "mib_per_token": bytes_to_mib(full_layers * 2 * flat * kv_cache_dtype_bytes),
        "runtime_non_weight_bytes": runtime_non_weight,
        "runtime_non_weight_mib": bytes_to_mib(runtime_non_weight),
        "components": [
            {"name": name, "bytes": value, "mib": bytes_to_mib(value)}
            for name, value in sorted(rows, key=lambda kv: kv[1], reverse=True)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate qfast runtime GPU memory by component.")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--max-seq", type=parse_ints, default=parse_ints("8192,16384,24576,32768"))
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--prefill-chunk", type=int, default=64)
    parser.add_argument("--logits-blocks", type=int, default=16384)
    parser.add_argument("--out", default="qfast/profiles/kv_memory_ledger_latest.json")
    args = parser.parse_args()

    kv_bytes = 2 if args.kv_cache_dtype == "bf16" else 4
    weights = qfast_weight_breakdown(ROOT / args.qfast_path)
    runtime_rows = [
        runtime_ledger(
            max_seq,
            kv_cache_dtype_bytes=kv_bytes,
            prefill_chunk=args.prefill_chunk,
            logits_blocks=args.logits_blocks,
        )
        for max_seq in args.max_seq
    ]
    result = {
        "mode": "qfast-kv-memory-ledger",
        "qfast_path": args.qfast_path,
        "kv_cache_dtype": args.kv_cache_dtype,
        "prefill_chunk": args.prefill_chunk,
        "logits_blocks": args.logits_blocks,
        "nvidia_smi_before": smi_memory(),
        "weights": weights,
        "runtime": runtime_rows,
        "estimated_total": [
            {
                "max_seq": row["max_seq"],
                "weights_mib": weights["total_mib"],
                "runtime_non_weight_mib": row["runtime_non_weight_mib"],
                "estimated_total_mib": weights["total_mib"] + row["runtime_non_weight_mib"],
                "mib_per_token": row["mib_per_token"],
            }
            for row in runtime_rows
        ],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("weights_mib:", round(weights["total_mib"], 3))
    print("max_seq\test_total_mib\truntime_mib\tkv_mib\tmib_per_token")
    for row in runtime_rows:
        kv_mib = next(item["mib"] for item in row["components"] if item["name"] == "full_attn_kv_cache")
        print(
            f"{row['max_seq']}\t"
            f"{weights['total_mib'] + row['runtime_non_weight_mib']:.3f}\t"
            f"{row['runtime_non_weight_mib']:.3f}\t"
            f"{kv_mib:.3f}\t"
            f"{row['mib_per_token']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
