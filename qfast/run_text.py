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
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSamplerConfig, QFastSession


def load_tokenizer(qfast_path: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    tokenizer_json = QFastFile(qfast_path).header.get("tokenizer_json")
    if tokenizer_json:
        return Tokenizer.from_str(tokenizer_json)
    raise SystemExit("qfast file has no embedded tokenizer_json; repack with --tokenizer-json")


def build_chat_prompt(user_text: str) -> str:
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--new-tokens", type=int, default=None)
    parser.add_argument("--max-seq", type=int, default=128)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--show-ids", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    qfast_path = Path(args.qfast_path)
    tokenizer = load_tokenizer(qfast_path)
    prompt = build_chat_prompt(args.prompt) if args.chat else args.prompt
    prompt_ids = list(tokenizer.encode(prompt).ids)
    if not prompt_ids:
        raise SystemExit("empty prompt")
    max_new_tokens = args.max_seq - len(prompt_ids)
    if args.new_tokens is not None:
        max_new_tokens = min(max_new_tokens, args.new_tokens)
    if max_new_tokens <= 0:
        raise SystemExit("max_seq is not larger than prompt length")
    eos_ids = set()
    for token in ["<|im_end|>", "<|endoftext|>"]:
        item = tokenizer.token_to_id(token)
        if item is not None:
            eos_ids.add(int(item))

    start = time.perf_counter()
    load_start = time.perf_counter()
    with QFastRuntime(qfast_path=qfast_path, max_seq=args.max_seq, kv_cache_dtype=args.kv_cache_dtype) as runtime:
        session = QFastSession(runtime, eos_ids=eos_ids)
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
        prefill_start = time.perf_counter()
        session.prefill_or_reuse_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start
        generate_start = time.perf_counter()
        new_ids = session.generate(max_new_tokens, sampler=sampler)
        generate_seconds = time.perf_counter() - generate_start
        generated = list(session.generated_ids)
        generated_new = len(new_ids)
    total_seconds = time.perf_counter() - start

    if args.show_ids:
        print("prompt_ids:", prompt_ids)
        print("generated_ids:", generated)
        print("new_ids:", generated[len(prompt_ids):])
    print("load_seconds:", round(load_seconds, 6))
    print("prefill_seconds:", round(prefill_seconds, 6))
    print("generate_seconds:", round(generate_seconds, 6))
    print("total_seconds:", round(total_seconds, 6))
    print("generated_new_tokens:", generated_new)
    print("sampler:", "top-k/top-p" if args.sample else "argmax")
    print("kv_cache_dtype:", args.kv_cache_dtype)
    if generate_seconds > 0:
        print("generate_tokens_per_second:", round(generated_new / generate_seconds, 6))
    print("text:")
    print(tokenizer.decode(generated))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
