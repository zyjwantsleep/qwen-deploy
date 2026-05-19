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
    user_turns = [
        "Summarize the cache layers.",
        "Now explain how same-session hot reuse should work.",
        "Add the correctness checks needed.",
        "Add the benchmark counters I should track.",
        "Explain the failure modes.",
        "Give the next engineering step.",
    ][: max(0, int(args.turns))]

    with QFastRuntime(model_dir=model_dir, max_seq=args.max_seq) as runtime:
        session = QFastSession(runtime)
        history_ids = list(tokenizer.encode(base_prompt).ids)
        prefill_start = time.perf_counter()
        session.prefill_or_reuse_ids(history_ids)
        prefill_seconds = time.perf_counter() - prefill_start

        rows = []
        for index, user_text in enumerate(user_turns, start=1):
            turn_ids = list(tokenizer.encode(f"\nUser: {user_text}\nAssistant:").ids)
            target_ids = history_ids + turn_ids
            reuse_start = time.perf_counter()
            session.prefill_or_reuse_ids(target_ids)
            reuse_seconds = time.perf_counter() - reuse_start
            plan = session.last_context_reuse

            gen_start = time.perf_counter()
            new_ids = session.generate(args.new_tokens)
            gen_seconds = time.perf_counter() - gen_start
            history_ids = target_ids + new_ids
            rows.append(
                {
                    "turn": index,
                    "target_tokens": len(target_ids),
                    "reused_tokens": plan.reused_tokens,
                    "replay_tokens": len(plan.replay_token_ids),
                    "reuse_seconds": reuse_seconds,
                    "new_tokens": len(new_ids),
                    "generate_seconds": gen_seconds,
                }
            )

    print("mode: qfast-hot-reuse-multiturn-bench")
    print("base_tokens:", len(list(tokenizer.encode(base_prompt).ids)))
    print("base_prefill_seconds:", round(prefill_seconds, 6))
    print("turns:", len(rows))
    for row in rows:
        gen_tps = row["new_tokens"] / row["generate_seconds"] if row["generate_seconds"] > 0 else 0.0
        print(
            "turn:",
            row["turn"],
            "target_tokens:",
            row["target_tokens"],
            "reused_tokens:",
            row["reused_tokens"],
            "replay_tokens:",
            row["replay_tokens"],
            "reuse_seconds:",
            round(row["reuse_seconds"], 6),
            "new_tokens:",
            row["new_tokens"],
            "generate_seconds:",
            round(row["generate_seconds"], 6),
            "generate_tps:",
            round(gen_tps, 6),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
