#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.kv_block_manager import KVBlockManager, bytes_to_mib


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan qfast simplified KV block budget/reuse/crop policy.")
    parser.add_argument("--tokens", type=int, default=24576)
    parser.add_argument("--block-tokens", type=int, default=512)
    parser.add_argument("--recent-window-tokens", type=int, default=8192)
    parser.add_argument("--budget-mib", type=float, default=1536.0)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32", "fp8", "int8"], default="bf16")
    parser.add_argument("--compression-ratio", type=float, default=0.25)
    parser.add_argument("--selected-blocks", default="0")
    parser.add_argument("--out", default="qfast/profiles/kv_block_plan_latest.json")
    args = parser.parse_args()

    selected = [int(item.strip()) for item in args.selected_blocks.split(",") if item.strip()]
    manager = KVBlockManager(
        block_tokens=args.block_tokens,
        kv_cache_dtype=args.kv_cache_dtype,
        compression_ratio=args.compression_ratio,
    )
    system = min(args.block_tokens, args.tokens)
    if system:
        manager.append_tokens(system, label="system_prefix", pinned=True, priority=100)
    remaining = max(0, args.tokens - system)
    old = max(0, remaining - args.recent_window_tokens)
    if old:
        manager.append_tokens(old, label="old_history", priority=1)
    recent = min(args.recent_window_tokens, remaining)
    if recent:
        manager.append_tokens(recent, label="recent_raw", priority=10)

    plan = manager.plan(
        budget_mib=args.budget_mib,
        recent_window_tokens=args.recent_window_tokens,
        selected_block_ids=selected,
        allow_compress=True,
    )
    data = {
        "mode": "qfast-kv-block-plan",
        "tokens": args.tokens,
        "block_tokens": args.block_tokens,
        "recent_window_tokens": args.recent_window_tokens,
        "kv_cache_dtype": args.kv_cache_dtype,
        "raw_bytes_per_token": manager.raw_bytes_per_token,
        "raw_mib_per_token": bytes_to_mib(manager.raw_bytes_per_token),
        "compression_ratio": args.compression_ratio,
        "selected_blocks": selected,
        "plan": plan.to_dict(),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", data["mode"])
    print("profile_path:", out_path)
    print("tokens:", args.tokens)
    print("block_tokens:", args.block_tokens)
    print("raw_mib_per_token:", f"{data['raw_mib_per_token']:.6f}")
    print("budget_mib:", f"{args.budget_mib:.3f}")
    print("raw_resident_tokens:", plan.raw_resident_tokens)
    print("compressed_tokens:", plan.compressed_tokens)
    print("evicted_tokens:", plan.evicted_tokens)
    print("effective_mib:", f"{plan.total_effective_mib:.3f}")
    print("over_budget_mib:", f"{bytes_to_mib(plan.over_budget_bytes):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
