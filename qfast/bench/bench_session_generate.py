#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSamplerConfig, QFastSession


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
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=128)
    parser.add_argument("--logits-blocks", type=int, default=None)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fast-argmax", action="store_true")
    parser.add_argument("--graph-argmax", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    prompt_ids = list(tokenizer.encode(prompt).ids)
    if not prompt_ids:
        raise SystemExit("empty prompt")

    with QFastRuntime(
        model_dir=model_dir,
        qfast_path=args.qfast_path,
        max_seq=args.max_seq,
        logits_blocks=args.logits_blocks,
        kv_cache_dtype=args.kv_cache_dtype,
    ) as runtime:
        session = QFastSession(runtime)
        prefill_start = time.perf_counter()
        session.prefill_or_reuse_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start

        sampler = None
        if args.sample:
            sampler = QFastSamplerConfig(
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
            )
        if args.graph_argmax:
            args.fast_argmax = True
        if args.fast_argmax and sampler is not None:
            raise SystemExit("--fast-argmax/--graph-argmax only supports argmax mode")
        generate_start = time.perf_counter()
        if args.fast_argmax:
            new_ids = session.generate_argmax_fast(args.new_tokens, use_graph=args.graph_argmax)
        else:
            new_ids = session.generate(args.new_tokens, sampler=sampler)
        generate_seconds = time.perf_counter() - generate_start

    print("mode: qfast-session-generate-bench")
    print("prompt:", repr(prompt))
    print("prompt_len:", len(prompt_ids))
    print("new_tokens:", len(new_ids))
    print("qfast_path:", args.qfast_path)
    print("embed_weight_dtype:", runtime._embed_weight_dtype)
    print("kv_cache_dtype:", args.kv_cache_dtype)
    print("sample:", bool(args.sample))
    print("fast_argmax:", bool(args.fast_argmax))
    print("graph_argmax:", bool(args.graph_argmax))
    print("prefill_seconds:", round(prefill_seconds, 6))
    print("generate_seconds:", round(generate_seconds, 6))
    if generate_seconds > 0:
        print("generate_tokens_per_second:", round(len(new_ids) / generate_seconds, 6))
    print("text:", repr(tokenizer.decode(session.generated_ids)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
