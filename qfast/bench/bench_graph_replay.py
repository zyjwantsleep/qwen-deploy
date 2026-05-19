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
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt", default="三句话总结大语言模型是什么。")
    parser.add_argument("--chunk-tokens", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=256)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    prompt_ids = list(tokenizer.encode(args.prompt).ids)
    with QFastRuntime(model_dir=model_dir, qfast_path=args.qfast_path, max_seq=args.max_seq) as runtime:
        session = QFastSession(runtime)
        session.prefill_ids(prompt_ids)

        first_start = time.perf_counter()
        first_ids = session.generate_argmax_fast(args.chunk_tokens, use_graph=True)
        first_seconds = time.perf_counter() - first_start

        second_start = time.perf_counter()
        second_ids = session.generate_argmax_fast(args.chunk_tokens, use_graph=True)
        second_seconds = time.perf_counter() - second_start

        print("mode: qfast-graph-replay-bench")
        print("chunk_tokens:", args.chunk_tokens)
        print("first_seconds:", round(first_seconds, 6))
        print("first_tokens_per_second:", round(len(first_ids) / first_seconds, 6))
        print("second_seconds:", round(second_seconds, 6))
        print("second_tokens_per_second:", round(len(second_ids) / second_seconds, 6))
        print("text:", repr(tokenizer.decode(session.generated_ids)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
