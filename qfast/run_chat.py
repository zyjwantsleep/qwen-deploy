#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qfast.runtime.qfast_runtime import QFastChatSession, QFastRuntime, QFastSamplerConfig, QFastSession


def load_tokenizer(qfast_path: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    tokenizer_json = QFastFile(qfast_path).header.get("tokenizer_json")
    if tokenizer_json:
        return Tokenizer.from_str(tokenizer_json)
    raise SystemExit("qfast file has no embedded tokenizer_json; repack with --tokenizer-json")


def eos_ids_from_tokenizer(tokenizer) -> set[int]:
    eos_ids = set()
    for token in ["<|im_end|>", "<|endoftext|>"]:
        item = tokenizer.token_to_id(token)
        if item is not None:
            eos_ids.add(int(item))
    return eos_ids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--user", action="append", default=None)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=256)
    parser.add_argument("--show-state", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    user_turns = args.user or ["你好，简单介绍一下你自己。", "继续用一句话说明你能做什么。"]
    qfast_path = Path(args.qfast_path)
    tokenizer = load_tokenizer(qfast_path)
    start = time.perf_counter()
    load_start = time.perf_counter()
    with QFastRuntime(qfast_path=qfast_path, max_seq=args.max_seq) as runtime:
        chat = QFastChatSession(QFastSession(runtime, eos_ids=eos_ids_from_tokenizer(tokenizer)), tokenizer)
        sampler = None
        if args.sample:
            sampler = QFastSamplerConfig(
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
            )
        load_seconds = time.perf_counter() - load_start
        turn_times: list[float] = []
        for index, user_text in enumerate(user_turns, start=1):
            turn_start = time.perf_counter()
            answer = chat.ask(user_text, args.new_tokens, sampler=sampler)
            turn_seconds = time.perf_counter() - turn_start
            turn_times.append(turn_seconds)
            print(f"user[{index}]: {user_text}")
            print(f"assistant[{index}]: {answer}")
            if args.show_state:
                print(f"seq_len[{index}]: {chat.session.seq_len}")
                print(f"remaining_tokens[{index}]: {chat.remaining_tokens}")
                print(f"turn_seconds[{index}]: {round(turn_seconds, 6)}")
    total_seconds = time.perf_counter() - start

    print("load_seconds:", round(load_seconds, 6))
    print("sampler:", "top-k/top-p" if args.sample else "argmax")
    print("turn_seconds:", [round(x, 6) for x in turn_times])
    print("total_seconds:", round(total_seconds, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
