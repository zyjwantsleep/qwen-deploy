#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.kv_block_table import KVBlockTable
from qfast.runtime.long_context_block_index import plan_text_kv_blocks
from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qwen35.pure.cuda_fixed_plan import LAYER_TYPES


def token_counter(tokenizer):
    def count(text: str) -> int:
        return len(tokenizer.encode(text).ids)

    return count


def full_layers() -> list[int]:
    return [i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"]


def build_synthetic_memory(tokenizer, *, turns: int, raw_recent_tokens: int, chunk_token_target: int) -> LongConversationMemory:
    memory = LongConversationMemory(
        token_counter=token_counter(tokenizer),
        raw_recent_tokens=raw_recent_tokens,
        chunk_token_target=chunk_token_target,
    )
    topics = [
        "old KV INT8 quantization candidate",
        "FP8 KV cache memory budget",
        "disk KV cache restore path",
        "MLP INT4 gate up fused decode",
        "linear attention projection launch merge",
    ]
    for i in range(1, turns + 1):
        topic = topics[i % len(topics)]
        memory.add_message("user", f"turn {i}: record facts about {topic} for qfast long context.")
        memory.add_message(
            "assistant",
            f"turn {i}: {topic} notes include selected old blocks, recent raw retention, physical KV ranges, and fallback policy.",
        )
    memory.archive_stable_prefix()
    return memory


def build_synthetic_kv_table(total_tokens: int, *, block_tokens: int) -> KVBlockTable:
    table = KVBlockTable(block_tokens=block_tokens)
    layers = full_layers()
    for layer in layers:
        for start in range(0, total_tokens, block_tokens):
            end = min(total_tokens, start + block_tokens)
            table.record_write(
                layer=layer,
                logical_start=start,
                logical_end=end,
                physical_start=start,
                physical_end=end,
                write_path="synthetic_chunk_prefill",
            )
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan text-index + KV-block state decisions without changing attention.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--turns", type=int, default=220)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--chunk-token-target", type=int, default=512)
    parser.add_argument("--kv-block-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--query", default="Should selected old KV blocks use INT8 quantization or disk KV cache?")
    parser.add_argument("--keep-selected-raw", action="store_true")
    parser.add_argument("--out", default="qfast/profiles/text_kv_block_index_plan_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    memory = build_synthetic_memory(
        tokenizer,
        turns=args.turns,
        raw_recent_tokens=args.recent_tokens,
        chunk_token_target=args.chunk_token_target,
    )
    total_tokens = max((chunk.token_end for chunk in memory.archived_chunks), default=0) + args.recent_tokens
    table = build_synthetic_kv_table(total_tokens, block_tokens=args.kv_block_tokens)
    retrieved = memory.retrieve(args.query, top_k=args.top_k)
    plan = plan_text_kv_blocks(
        chunks=memory.archived_chunks,
        retrieved=retrieved,
        table=table,
        total_logical_tokens=total_tokens,
        recent_tokens=args.recent_tokens,
        keep_selected_raw=args.keep_selected_raw,
    )
    result = {
        "mode": "text-kv-block-index-plan",
        "turns": args.turns,
        "recent_tokens": args.recent_tokens,
        "chunk_token_target": args.chunk_token_target,
        "kv_block_tokens": args.kv_block_tokens,
        "top_k": args.top_k,
        "query": args.query,
        "archived_chunk_count": len(memory.archived_chunks),
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
                "token_start": item.chunk.token_start,
                "token_end": item.chunk.token_end,
                "keywords": list(item.chunk.keywords[:12]),
                "summary": item.chunk.summary,
            }
            for item in retrieved
        ],
        "plan": plan.to_dict(),
        "kv_block_table": table.to_dict(),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("archived_chunk_count:", result["archived_chunk_count"])
    print("selected_chunk_ids:", ",".join(plan.selected_chunk_ids) or "none")
    print("decision_counts:", plan.decision_counts())
    for item in plan.decisions[:8]:
        print(
            f"{item.action}\t{item.chunk_id}\tlogical={item.token_start}-{item.token_end}\t"
            f"kv_blocks={len(item.kv_block_ids)}\tscore={item.retrieval_score:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
