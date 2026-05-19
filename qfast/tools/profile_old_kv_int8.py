#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.kv_block_manager import bytes_to_mib, full_attn_layers, kv_bytes_per_token
from qfast.runtime.old_kv_int8 import (
    attention_output,
    old_kv_int8_memory_bytes,
    pack_int8_symmetric,
    tensor_error,
    unpack_int8_symmetric,
)
from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def run_once(*, tokens: int, heads: int, head_dim: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Scaled random values approximate post-RoPE normalized KV ranges without
    # needing to touch qfast runtime state.
    q = rng.normal(loc=0.0, scale=0.5, size=(heads, head_dim)).astype(np.float32)
    k = rng.normal(loc=0.0, scale=0.5, size=(tokens, heads, head_dim)).astype(np.float32)
    v = rng.normal(loc=0.0, scale=0.5, size=(tokens, heads, head_dim)).astype(np.float32)

    packed_k = pack_int8_symmetric(k)
    packed_v = pack_int8_symmetric(v)
    k2 = unpack_int8_symmetric(packed_k)
    v2 = unpack_int8_symmetric(packed_v)
    out_ref = attention_output(q, k, v)
    out_int8 = attention_output(q, k2, v2)

    bf16_bytes = 2 * tokens * heads * head_dim * 2
    int8_bytes = packed_k.bytes + packed_v.bytes
    return {
        "tokens": tokens,
        "heads": heads,
        "head_dim": head_dim,
        "seed": seed,
        "k_error": tensor_error(k, k2),
        "v_error": tensor_error(v, v2),
        "attention_error": tensor_error(out_ref, out_int8),
        "memory": {
            "bf16_bytes": bf16_bytes,
            "bf16_mib": bytes_to_mib(bf16_bytes),
            "int8_bytes": int8_bytes,
            "int8_mib": bytes_to_mib(int8_bytes),
            "ratio_vs_bf16": int8_bytes / bf16_bytes if bf16_bytes else 0.0,
            "saved_mib": bytes_to_mib(bf16_bytes - int8_bytes),
        },
    }


def mixed_budget_rows(*, contexts: list[int], recent_tokens: int, selected_old_tokens: int) -> list[dict[str, Any]]:
    raw_bf16_per_token = kv_bytes_per_token(kv_cache_dtype="bf16")
    int8_per_token = full_attn_layers() * old_kv_int8_memory_bytes(1, FULL_NUM_HEADS, FULL_HEAD_DIM)
    rows = []
    for total in contexts:
        old_tokens = max(0, total - recent_tokens)
        selected = min(selected_old_tokens, old_tokens)
        unrelated = max(0, old_tokens - selected)
        all_bf16 = total * raw_bf16_per_token
        mixed = recent_tokens * raw_bf16_per_token + selected * int8_per_token
        rows.append(
            {
                "context_tokens": total,
                "recent_bf16_tokens": recent_tokens,
                "selected_old_int8_tokens": selected,
                "unrelated_old_released_tokens": unrelated,
                "all_bf16_mib": bytes_to_mib(all_bf16),
                "mixed_mib": bytes_to_mib(mixed),
                "saved_mib": bytes_to_mib(all_bf16 - mixed),
                "raw_bf16_mib_per_token": bytes_to_mib(raw_bf16_per_token),
                "old_int8_mib_per_token": bytes_to_mib(int8_per_token),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline old KV INT8 pack/unpack and attention error validation.")
    parser.add_argument("--tokens", type=parse_ints, default=parse_ints("512,1024,2048"))
    parser.add_argument("--heads", type=int, default=FULL_NUM_HEADS)
    parser.add_argument("--head-dim", type=int, default=FULL_HEAD_DIM)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--contexts", type=parse_ints, default=parse_ints("16384,24576,32768"))
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--selected-old-tokens", type=int, default=4096)
    parser.add_argument("--out", default="qfast/profiles/old_kv_int8_profile_latest.json")
    args = parser.parse_args()

    runs = [
        run_once(tokens=tokens, heads=args.heads, head_dim=args.head_dim, seed=args.seed + idx)
        for idx, tokens in enumerate(args.tokens)
    ]
    result = {
        "mode": "old-kv-int8-offline-profile",
        "tokens": args.tokens,
        "heads": args.heads,
        "head_dim": args.head_dim,
        "recent_tokens": args.recent_tokens,
        "selected_old_tokens": args.selected_old_tokens,
        "pack_unpack": runs,
        "mixed_budget": mixed_budget_rows(
            contexts=args.contexts,
            recent_tokens=args.recent_tokens,
            selected_old_tokens=args.selected_old_tokens,
        ),
        "notes": [
            "Offline symmetric per-vector INT8 reference only.",
            "Does not change qfast default path or attention kernels.",
            "Scale overhead is included for K and V per token/head vector.",
        ],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("tokens\tk_mean\tv_mean\tattn_mean\tattn_cos\tint8_ratio\tsaved_mib")
    for row in runs:
        print(
            f"{row['tokens']}\t"
            f"{row['k_error']['mean_abs']:.6f}\t"
            f"{row['v_error']['mean_abs']:.6f}\t"
            f"{row['attention_error']['mean_abs']:.6f}\t"
            f"{row['attention_error']['cosine']:.8f}\t"
            f"{row['memory']['ratio_vs_bf16']:.4f}\t"
            f"{row['memory']['saved_mib']:.3f}"
        )
    print("context\tall_bf16_mib\tmixed_mib\tsaved_mib\treleased_tokens")
    for row in result["mixed_budget"]:
        print(
            f"{row['context_tokens']}\t{row['all_bf16_mib']:.1f}\t"
            f"{row['mixed_mib']:.1f}\t{row['saved_mib']:.1f}\t"
            f"{row['unrelated_old_released_tokens']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
