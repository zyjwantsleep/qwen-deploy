#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", default="qfast/bench/long_agent_prompt.txt")
    parser.add_argument("--new-tokens", type=int, default=512)
    args = parser.parse_args()

    model_dir = ROOT / "models" / "Qwen3.5-4B"
    prompt = (ROOT / args.prompt_file).read_text(encoding="utf-8")
    print("mode: transformers-long-agent-bench", flush=True)
    if not torch.cuda.is_available():
        print("cuda_available: False", flush=True)
        return 2

    torch.cuda.empty_cache()
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_tokens = int(inputs["input_ids"].shape[1])
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.new_tokens, do_sample=False)
    torch.cuda.synchronize()
    generate_seconds = time.perf_counter() - start
    new_tokens = int(out.shape[1] - prompt_tokens)

    print("prompt_tokens:", prompt_tokens, flush=True)
    print("new_tokens:", new_tokens, flush=True)
    print("load_seconds:", round(load_seconds, 6), flush=True)
    print("generate_seconds:", round(generate_seconds, 6), flush=True)
    print("tokens_per_second:", round(new_tokens / generate_seconds, 6), flush=True)
    print("decoded_prefix:", repr(tokenizer.decode(out[0])[:1000]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
