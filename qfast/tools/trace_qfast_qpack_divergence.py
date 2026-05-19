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
from qfast.tools.compare_transformers_qfast_text import DEFAULT_PROMPT, build_chat_prompt
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


def load_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def run_qfast_ids(model_dir: Path, prompt_ids: list[int], new_tokens: int, max_seq: int) -> tuple[list[int], float, float]:
    with QFastRuntime(model_dir=model_dir, max_seq=max_seq) as runtime:
        session = QFastSession(runtime)
        prefill_start = time.perf_counter()
        session.prefill_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start
        generate_start = time.perf_counter()
        session.generate(new_tokens)
        generate_seconds = time.perf_counter() - generate_start
        return list(session.generated_ids), prefill_seconds, generate_seconds


def token_piece(tokenizer, token_id: int) -> str:
    return tokenizer.decode([int(token_id)])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qpack-path", default="qwen35/qpack.int4.qpack")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    qpack_path = Path(args.qpack_path)
    tokenizer = load_tokenizer(model_dir)
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    prompt_text = build_chat_prompt(prompt) if args.chat else prompt
    prompt_ids = list(tokenizer.encode(prompt_text).ids)

    qpack_start = time.perf_counter()
    with QPackInt4Runtime(model_dir, qpack_path) as qpack:
        qpack_ids = qpack.run_prompt_ids(prompt_ids, new_tokens=args.new_tokens)
    qpack_seconds = time.perf_counter() - qpack_start

    qfast_ids, qfast_prefill, qfast_generate = run_qfast_ids(model_dir, prompt_ids, args.new_tokens, args.max_seq)

    qpack_new = qpack_ids[len(prompt_ids):]
    qfast_new = qfast_ids[len(prompt_ids):]
    first_mismatch = None
    for i, (qpack_id, qfast_id) in enumerate(zip(qpack_new, qfast_new)):
        if qpack_id != qfast_id:
            first_mismatch = i
            break

    print("mode: qfast-qpack-divergence-trace")
    print("prompt_token_len:", len(prompt_ids))
    print("new_tokens:", args.new_tokens)
    print("qpack_seconds:", round(qpack_seconds, 6))
    print("qfast_prefill_seconds:", round(qfast_prefill, 6))
    print("qfast_generate_seconds:", round(qfast_generate, 6))
    print("first_mismatch_new_token_index:", first_mismatch)
    print("step\tmatch\tqpack_id\tqfast_id\tqpack_piece\tqfast_piece")
    rows = min(args.limit, len(qpack_new), len(qfast_new))
    for i in range(rows):
        qpack_id = qpack_new[i]
        qfast_id = qfast_new[i]
        print(
            f"{i}\t{qpack_id == qfast_id}\t{qpack_id}\t{qfast_id}\t"
            f"{token_piece(tokenizer, qpack_id)!r}\t{token_piece(tokenizer, qfast_id)!r}"
        )
    print("qpack_text:")
    print(tokenizer.decode(qpack_ids))
    print("qfast_text:")
    print(tokenizer.decode(qfast_ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
