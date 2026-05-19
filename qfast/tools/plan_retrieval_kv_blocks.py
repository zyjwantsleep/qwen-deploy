#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.kv_block_manager import KVBlockManager, bytes_to_mib
from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.tools.profile_prefill_chunks import load_tokenizer


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_floats(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive numbers")
    return values


def token_counter(tokenizer):
    def count(text: str) -> int:
        return len(tokenizer.encode(text).ids)

    return count


def chunk_range(item: dict[str, Any]) -> tuple[int, int]:
    if "token_start" in item and "token_end" in item:
        return int(item["token_start"]), int(item["token_end"])
    match = re.search(r"_(\d+)_(\d+)$", str(item.get("chunk_id", "")))
    if match:
        return int(match.group(1)), int(match.group(2))
    token_count = int(item.get("token_count", 0))
    return 0, token_count


def block_ids_for_range(start: int, end: int, block_tokens: int) -> list[int]:
    if end <= start:
        return []
    first = start // block_tokens
    last = (end - 1) // block_tokens
    return list(range(first, last + 1))


def build_synthetic_retrieval(
    *,
    tokenizer,
    turns: int,
    raw_recent_tokens: int,
    chunk_token_target: int,
    top_k: int,
    max_prompt_tokens: int,
) -> dict[str, Any]:
    memory = LongConversationMemory(
        token_counter=token_counter(tokenizer),
        raw_recent_tokens=raw_recent_tokens,
        chunk_token_target=chunk_token_target,
    )
    for i in range(1, turns + 1):
        topic = "KV cache FP8 quantization and disk KV cache" if i % 5 == 0 else "MLP INT4 gate up fused decode"
        memory.add_message("user", f"turn {i}: please analyze {topic} for qfast long decode.")
        memory.add_message(
            "assistant",
            f"turn {i}: notes cover {topic}, full-attention splitseq, linear projection launch cost, and stability.",
        )
    plan = memory.compose_prompt(
        system_prompt="You are a qfast local inference assistant. Use retrieved context when relevant.",
        current_user="For long multi-turn decode, should we prioritize FP8 KV cache, disk KV cache, or MLP speed?",
        top_k=top_k,
        max_prompt_tokens=max_prompt_tokens,
    )
    archived_token_end = max((chunk.token_end for chunk in memory.archived_chunks), default=0)
    estimated_total_tokens = archived_token_end + plan.recent_tokens_est
    return {
        "mode": "synthetic_retrieval_for_kv_blocks",
        "turns": turns,
        "raw_recent_tokens": raw_recent_tokens,
        "chunk_token_target": chunk_token_target,
        "top_k": top_k,
        "max_prompt_tokens": max_prompt_tokens,
        "prompt_tokens_est": plan.prompt_tokens_est,
        "recent_tokens_est": plan.recent_tokens_est,
        "retrieved_tokens_est": plan.retrieved_tokens_est,
        "summary_tokens_est": plan.summary_tokens_est,
        "archived_chunk_count": plan.archived_chunk_count,
        "estimated_total_tokens": estimated_total_tokens,
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
                "time_range": item.chunk.time_range,
                "token_start": item.chunk.token_start,
                "token_end": item.chunk.token_end,
                "token_count": item.chunk.token_count,
                "keywords": list(item.chunk.keywords[:12]),
                "entities": list(item.chunk.entities[:12]),
                "key_facts": list(item.chunk.key_facts[:8]),
                "summary": item.chunk.summary,
            }
            for item in plan.retrieved
        ],
    }


def load_or_build_retrieval(args) -> dict[str, Any]:
    if args.retrieval_json:
        data = json.loads((ROOT / args.retrieval_json).read_text(encoding="utf-8"))
        retrieved = data.get("retrieved", [])
        estimated_total = int(
            data.get("estimated_total_tokens")
            or data.get("total_tokens")
            or (max((chunk_range(item)[1] for item in retrieved), default=0) + int(data.get("recent_tokens_est", 0)))
        )
        data["estimated_total_tokens"] = estimated_total
        return data
    tokenizer = load_tokenizer(Path(args.model_dir))
    return build_synthetic_retrieval(
        tokenizer=tokenizer,
        turns=args.turns,
        raw_recent_tokens=args.raw_recent_tokens,
        chunk_token_target=args.chunk_token_target,
        top_k=args.top_k,
        max_prompt_tokens=max(args.targets),
    )


def make_manager(total_tokens: int, *, block_tokens: int, kv_cache_dtype: str, compression_ratio: float) -> KVBlockManager:
    manager = KVBlockManager(
        block_tokens=block_tokens,
        kv_cache_dtype=kv_cache_dtype,
        compression_ratio=compression_ratio,
    )
    if total_tokens > 0:
        first = min(block_tokens, total_tokens)
        manager.append_tokens(first, label="system_or_early_prefix", pinned=True, priority=100)
        if total_tokens > first:
            manager.append_tokens(total_tokens - first, label="conversation_history", priority=1)
    return manager


def summarize_plan(plan, *, total_tokens: int, raw_full_mib: float) -> dict[str, Any]:
    keep_raw = [item for item in plan.decisions if item.action == "keep_raw"]
    selected_raw = [item for item in keep_raw if item.reason == "selected_reuse"]
    recent_raw = [item for item in keep_raw if item.reason == "recent_window"]
    pinned_raw = [item for item in keep_raw if item.reason == "pinned"]
    released_mib = raw_full_mib - plan.total_effective_mib
    return {
        "total_tokens": total_tokens,
        "raw_full_mib": raw_full_mib,
        "effective_mib": plan.total_effective_mib,
        "released_mib": released_mib,
        "raw_resident_tokens": plan.raw_resident_tokens,
        "compressed_tokens": plan.compressed_tokens,
        "evicted_tokens": plan.evicted_tokens,
        "pinned_raw_tokens": sum(item.block.token_count for item in pinned_raw),
        "recent_raw_tokens": sum(item.block.token_count for item in recent_raw),
        "selected_raw_tokens": sum(item.block.token_count for item in selected_raw),
        "selected_raw_blocks": [item.block.block_id for item in selected_raw],
        "over_budget_mib": bytes_to_mib(plan.over_budget_bytes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Map retrieval chunks to qfast KV block planning.")
    parser.add_argument("--retrieval-json", default=None, help="Existing retrieval plan JSON relative to repo root.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--turns", type=int, default=260)
    parser.add_argument("--targets", type=parse_ints, default=parse_ints("12288,24576,32768"))
    parser.add_argument("--block-tokens", type=int, default=512)
    parser.add_argument("--raw-recent-tokens", type=int, default=8192)
    parser.add_argument("--chunk-token-target", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--budget-mib", type=parse_floats, default=parse_floats("1024,1536,2048"))
    parser.add_argument("--kv-cache-dtypes", default="bf16,fp8")
    parser.add_argument("--compression-ratio", type=float, default=0.25)
    parser.add_argument("--out", default="qfast/profiles/retrieval_kv_block_plan_latest.json")
    args = parser.parse_args()

    retrieval = load_or_build_retrieval(args)
    retrieved = list(retrieval.get("retrieved", []))
    selected_block_ids = sorted(
        {
            block_id
            for item in retrieved
            for block_id in block_ids_for_range(*chunk_range(item), block_tokens=args.block_tokens)
        }
    )
    selected_chunks = [
        {
            "chunk_id": item.get("chunk_id"),
            "score": item.get("score"),
            "time_range": item.get("time_range"),
            "token_start": chunk_range(item)[0],
            "token_end": chunk_range(item)[1],
            "block_ids": block_ids_for_range(*chunk_range(item), block_tokens=args.block_tokens),
            "keywords": item.get("keywords", []),
        }
        for item in retrieved
    ]

    rows = []
    dtype_values = [item.strip() for item in args.kv_cache_dtypes.split(",") if item.strip()]
    base_tokens = int(retrieval.get("estimated_total_tokens", 0))
    for target in args.targets:
        total_tokens = max(base_tokens, int(target))
        for dtype in dtype_values:
            manager = make_manager(
                total_tokens,
                block_tokens=args.block_tokens,
                kv_cache_dtype=dtype,
                compression_ratio=args.compression_ratio,
            )
            raw_full_mib = bytes_to_mib(total_tokens * manager.raw_bytes_per_token)
            for budget in args.budget_mib:
                plan = manager.plan(
                    budget_mib=budget,
                    recent_window_tokens=args.raw_recent_tokens,
                    selected_block_ids=selected_block_ids,
                    allow_compress=True,
                )
                rows.append(
                    {
                        "target": target,
                        "kv_cache_dtype": dtype,
                        "budget_mib": budget,
                        "raw_bytes_per_token": manager.raw_bytes_per_token,
                        "raw_mib_per_token": bytes_to_mib(manager.raw_bytes_per_token),
                        "selected_block_ids": selected_block_ids,
                        "summary": summarize_plan(plan, total_tokens=total_tokens, raw_full_mib=raw_full_mib),
                        "plan": plan.to_dict(),
                    }
                )

    result = {
        "mode": "retrieval-to-kv-block-plan",
        "retrieval_source": args.retrieval_json or "synthetic",
        "block_tokens": args.block_tokens,
        "raw_recent_tokens": args.raw_recent_tokens,
        "chunk_token_target": args.chunk_token_target,
        "top_k": args.top_k,
        "compression_ratio": args.compression_ratio,
        "retrieval": {
            key: retrieval.get(key)
            for key in (
                "mode",
                "turns",
                "prompt_tokens_est",
                "recent_tokens_est",
                "retrieved_tokens_est",
                "summary_tokens_est",
                "archived_chunk_count",
                "estimated_total_tokens",
            )
        },
        "selected_chunks": selected_chunks,
        "selected_block_ids": selected_block_ids,
        "rows": rows,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("selected_block_ids:", ",".join(str(item) for item in selected_block_ids) or "none")
    print("target\tdtype\tbudget_mib\traw_full_mib\teffective_mib\treleased_mib\traw_tokens\tcompressed\tevicted\tselected_raw")
    for row in rows:
        summary = row["summary"]
        print(
            f"{row['target']}\t{row['kv_cache_dtype']}\t{row['budget_mib']:.0f}\t"
            f"{summary['raw_full_mib']:.1f}\t{summary['effective_mib']:.1f}\t"
            f"{summary['released_mib']:.1f}\t{summary['raw_resident_tokens']}\t"
            f"{summary['compressed_tokens']}\t{summary['evicted_tokens']}\t"
            f"{summary['selected_raw_tokens']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
