#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.tools.profile_prefill_chunks import load_tokenizer


def make_token_counter(model_dir: Path):
    tokenizer = load_tokenizer(model_dir)

    def count(text: str) -> int:
        return len(tokenizer.encode(text).ids)

    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan recent-raw plus old retrieval prompt budgets.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--turns", type=int, default=96)
    parser.add_argument("--raw-recent-tokens", type=int, default=4096)
    parser.add_argument("--chunk-token-target", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=12288)
    parser.add_argument("--out", default="qfast/profiles/long_context_retrieval_plan_latest.json")
    args = parser.parse_args()

    token_counter = make_token_counter(Path(args.model_dir))
    memory = LongConversationMemory(
        token_counter=token_counter,
        raw_recent_tokens=args.raw_recent_tokens,
        chunk_token_target=args.chunk_token_target,
    )
    for i in range(1, args.turns + 1):
        topic = "KV cache FP8 quantization and paged KV" if i % 5 == 0 else "MLP INT4 gate up fused decode"
        memory.add_message("user", f"turn {i}: please analyze {topic} for qfast long decode.")
        memory.add_message(
            "assistant",
            f"turn {i}: notes cover {topic}, full-attention splitseq, linear projection launch cost, and stability.",
        )

    plan = memory.compose_prompt(
        system_prompt="You are a qfast local inference assistant. Use retrieved context when relevant.",
        current_user="For long multi-turn decode, should we prioritize FP8 KV cache, paged KV, or MLP speed?",
        top_k=args.top_k,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    result = {
        "mode": "recent_raw_old_retrieval_plan",
        "turns": args.turns,
        "raw_recent_tokens": args.raw_recent_tokens,
        "chunk_token_target": args.chunk_token_target,
        "top_k": args.top_k,
        "max_prompt_tokens": args.max_prompt_tokens,
        "prompt_tokens_est": plan.prompt_tokens_est,
        "recent_tokens_est": plan.recent_tokens_est,
        "retrieved_tokens_est": plan.retrieved_tokens_est,
        "summary_tokens_est": plan.summary_tokens_est,
        "archived_chunk_count": plan.archived_chunk_count,
        "raw_recent_message_count": len(plan.raw_recent_messages),
        "trimmed_recent_messages": plan.trimmed_recent_messages,
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
                "time_range": item.chunk.time_range,
                "token_start": item.chunk.token_start,
                "token_end": item.chunk.token_end,
                "token_count": item.chunk.token_count,
                "keywords": list(item.chunk.keywords[:10]),
                "entities": list(item.chunk.entities[:10]),
                "key_facts": list(item.chunk.key_facts[:8]),
                "summary": item.chunk.summary,
            }
            for item in plan.retrieved
        ],
        "prompt_preview": plan.prompt[:2400],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("prompt_tokens_est:", result["prompt_tokens_est"])
    print("recent_tokens_est:", result["recent_tokens_est"])
    print("retrieved_tokens_est:", result["retrieved_tokens_est"])
    print("summary_tokens_est:", result["summary_tokens_est"])
    print("archived_chunk_count:", result["archived_chunk_count"])
    print("raw_recent_message_count:", result["raw_recent_message_count"])
    for item in result["retrieved"]:
        print(
            f"retrieved {item['chunk_id']} score={item['score']:.4f} "
            f"turns={item['time_range'][0]}-{item['time_range'][1]} "
            f"tokens={item['token_count']} keywords={','.join(item['keywords'][:5])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
