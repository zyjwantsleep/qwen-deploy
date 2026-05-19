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
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--max-seq", type=int, default=1024)
    parser.add_argument("--slow", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    prompt_ids = list(tokenizer.encode(prompt).ids)
    if not prompt_ids:
        raise SystemExit("empty prompt")

    with QFastRuntime(model_dir=model_dir, qfast_path=args.qfast_path, max_seq=args.max_seq) as runtime:
        session = QFastSession(runtime)
        start = time.perf_counter()
        if args.slow:
            session.append_tokens(prompt_ids)
        else:
            session.prefill_ids(prompt_ids)
        seconds = time.perf_counter() - start

    print("mode: qfast-prefill-bench")
    print("prompt_len:", len(prompt_ids))
    print("qfast_path:", args.qfast_path)
    print("slow:", bool(args.slow))
    print("seconds:", round(seconds, 6))
    if seconds > 0:
        print("tokens_per_second:", round(len(prompt_ids) / seconds, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
