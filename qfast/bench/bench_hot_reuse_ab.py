#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


def load_tokenizer(model_dir: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def build_turns(count: int) -> list[str]:
    base = [
        "Summarize the cache layers.",
        "Explain how same-session hot reuse works.",
        "List the correctness checks needed.",
        "List benchmark counters to track.",
        "Explain cache invalidation failure modes.",
        "Give the next engineering step.",
        "Explain when full replay is still required.",
        "Describe how prompt cache metadata should be keyed.",
    ]
    return base[: max(0, min(count, len(base)))]


def run_hot_reuse(model_dir: Path, base_ids: list[int], turn_ids: list[list[int]], *, max_seq: int, new_tokens: int):
    rows = []
    start = time.perf_counter()
    turn_seconds_total = 0.0
    with QFastRuntime(model_dir=model_dir, max_seq=max_seq) as runtime:
        session = QFastSession(runtime)
        history_ids = list(base_ids)
        prefill_start = time.perf_counter()
        session.prefill_or_reuse_ids(history_ids)
        base_prefill = time.perf_counter() - prefill_start
        for index, ids in enumerate(turn_ids, start=1):
            turn_start = time.perf_counter()
            target_ids = history_ids + ids
            reuse_start = time.perf_counter()
            session.prefill_or_reuse_ids(target_ids)
            reuse_seconds = time.perf_counter() - reuse_start
            plan = session.last_context_reuse
            gen_start = time.perf_counter()
            new_ids = session.generate(new_tokens)
            gen_seconds = time.perf_counter() - gen_start
            turn_total = time.perf_counter() - turn_start
            turn_seconds_total += turn_total
            history_ids = target_ids + new_ids
            rows.append(
                {
                    "turn": index,
                    "target_tokens": len(target_ids),
                    "reused_tokens": plan.reused_tokens,
                    "replay_tokens": len(plan.replay_token_ids),
                    "prefill_seconds": reuse_seconds,
                    "new_tokens": len(new_ids),
                    "generate_seconds": gen_seconds,
                    "turn_seconds": turn_total,
                }
            )
    return base_prefill, time.perf_counter() - start, turn_seconds_total, rows


def run_full_replay(model_dir: Path, base_ids: list[int], turn_ids: list[list[int]], *, max_seq: int, new_tokens: int):
    rows = []
    start = time.perf_counter()
    turn_seconds_total = 0.0
    history_ids = list(base_ids)
    with QFastRuntime(model_dir=model_dir, max_seq=max_seq) as runtime:
        for index, ids in enumerate(turn_ids, start=1):
            turn_start = time.perf_counter()
            runtime.reset_sequence_state()
            runtime.cpp_state.reset_session(f"full-turn-{index}")
            target_ids = history_ids + ids
            session = QFastSession(runtime)
            prefill_start = time.perf_counter()
            session.prefill_ids(target_ids)
            prefill_seconds = time.perf_counter() - prefill_start
            gen_start = time.perf_counter()
            new_ids = session.generate(new_tokens)
            gen_seconds = time.perf_counter() - gen_start
            turn_total = time.perf_counter() - turn_start
            turn_seconds_total += turn_total
            history_ids = target_ids + new_ids
            rows.append(
                {
                    "turn": index,
                    "target_tokens": len(target_ids),
                    "reused_tokens": 0,
                    "replay_tokens": len(target_ids),
                    "prefill_seconds": prefill_seconds,
                    "new_tokens": len(new_ids),
                    "generate_seconds": gen_seconds,
                    "turn_seconds": turn_total,
                }
            )
    return 0.0, time.perf_counter() - start, turn_seconds_total, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-seq", type=int, default=512)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    base_prompt = (
        "You are a local desktop agent runtime. Keep answers concise and technical.\n"
        "We are discussing long sessions, KV cache, prompt cache, and context reuse.\n"
    )
    base_ids = list(tokenizer.encode(base_prompt).ids)
    turn_ids = [
        list(tokenizer.encode(f"\nUser: {text}\nAssistant:").ids)
        for text in build_turns(args.turns)
    ]

    hot_base_prefill, hot_total, hot_turn_total, hot_rows = run_hot_reuse(
        model_dir,
        base_ids,
        turn_ids,
        max_seq=args.max_seq,
        new_tokens=args.new_tokens,
    )
    full_base_prefill, full_total, full_turn_total, full_rows = run_full_replay(
        model_dir,
        base_ids,
        turn_ids,
        max_seq=args.max_seq,
        new_tokens=args.new_tokens,
    )

    print("mode: qfast-hot-reuse-ab-bench")
    print("base_tokens:", len(base_ids))
    print("turns:", len(turn_ids))
    print("new_tokens_per_turn:", args.new_tokens)
    print("hot_base_prefill_seconds:", round(hot_base_prefill, 6))
    print("hot_total_seconds:", round(hot_total, 6))
    print("full_total_seconds:", round(full_total, 6))
    print("hot_turn_seconds_total:", round(hot_turn_total, 6))
    print("full_turn_seconds_total:", round(full_turn_total, 6))
    if hot_total > 0:
        print("ab_total_speedup:", round(full_total / hot_total, 6))
    if hot_turn_total > 0:
        print("ab_turn_speedup:", round(full_turn_total / hot_turn_total, 6))

    for hot, full in zip(hot_rows, full_rows):
        full_prefill = full["prefill_seconds"]
        hot_prefill = hot["prefill_seconds"]
        speedup = full_prefill / hot_prefill if hot_prefill > 0 else 0.0
        print(
            "turn:",
            hot["turn"],
            "target_tokens:",
            hot["target_tokens"],
            "full_replay_tokens:",
            full["replay_tokens"],
            "hot_reused_tokens:",
            hot["reused_tokens"],
            "hot_replay_tokens:",
            hot["replay_tokens"],
            "full_prefill_seconds:",
            round(full_prefill, 6),
            "hot_prefill_seconds:",
            round(hot_prefill, 6),
            "prefill_speedup:",
            round(speedup, 6),
            "full_turn_seconds:",
            round(full["turn_seconds"], 6),
            "hot_turn_seconds:",
            round(hot["turn_seconds"], 6),
            "turn_speedup:",
            round(full["turn_seconds"] / hot["turn_seconds"], 6) if hot["turn_seconds"] > 0 else 0.0,
            "hot_generate_tps:",
            round(hot["new_tokens"] / hot["generate_seconds"], 6) if hot["generate_seconds"] > 0 else 0.0,
            "full_generate_tps:",
            round(full["new_tokens"] / full["generate_seconds"], 6) if full["generate_seconds"] > 0 else 0.0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
