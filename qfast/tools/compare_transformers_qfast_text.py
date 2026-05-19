#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


DEFAULT_PROMPT = (
    "Please answer in detail: I want to connect a local large language model to a desktop agent "
    "that works for long sessions. It must handle long conversations, tool calls, limited GPU "
    "memory, and fast inference. Explain which parts I should optimize first, in priority order, "
    "and give a short reason for each item. Keep the final answer to exactly five numbered items, "
    "with one concise sentence per item."
)


def build_chat_prompt(user_text: str) -> str:
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"


def eos_ids_from_tokenizer(tokenizer) -> set[int]:
    eos_ids = set()
    for token in ["<|im_end|>", "<|endoftext|>"]:
        item = tokenizer.token_to_id(token)
        if item is not None:
            eos_ids.add(int(item))
    return eos_ids


def run_qfast(model_dir: Path, prompt: str, new_tokens: int, max_seq: int) -> tuple[str, dict[str, float]]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    prompt_ids = list(tokenizer.encode(build_chat_prompt(prompt)).ids)
    load_start = time.perf_counter()
    with QFastRuntime(model_dir=model_dir, max_seq=max_seq) as runtime:
        session = QFastSession(runtime, eos_ids=eos_ids_from_tokenizer(tokenizer))
        load_seconds = time.perf_counter() - load_start
        prefill_start = time.perf_counter()
        session.prefill_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start
        generate_start = time.perf_counter()
        new_ids = session.generate(new_tokens)
        generate_seconds = time.perf_counter() - generate_start
        text = tokenizer.decode(session.generated_ids)
    return text, {
        "load_seconds": load_seconds,
        "prefill_seconds": prefill_seconds,
        "generate_seconds": generate_seconds,
        "new_tokens": float(len(new_ids)),
    }


def run_transformers(model_dir: Path, prompt: str, new_tokens: int) -> tuple[str, dict[str, float]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("cuda is not available")
    torch.cuda.empty_cache()
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    inputs = tokenizer(build_chat_prompt(prompt), return_tensors="pt").to("cuda")
    generate_start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
    torch.cuda.synchronize()
    generate_seconds = time.perf_counter() - generate_start
    text = tokenizer.decode(out[0], skip_special_tokens=False)
    del out
    del inputs
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return text, {
        "load_seconds": load_seconds,
        "prefill_seconds": 0.0,
        "generate_seconds": generate_seconds,
        "new_tokens": float(new_tokens),
    }


def print_result(name: str, text: str, stats: dict[str, float]) -> None:
    print(f"===== {name} =====")
    print("load_seconds:", round(stats["load_seconds"], 6))
    print("prefill_seconds:", round(stats["prefill_seconds"], 6))
    print("generate_seconds:", round(stats["generate_seconds"], 6))
    new_tokens = int(stats["new_tokens"])
    print("generated_new_tokens:", new_tokens)
    if stats["generate_seconds"] > 0:
        print("generate_tokens_per_second:", round(new_tokens / stats["generate_seconds"], 6))
    print("text_begin")
    print(text)
    print("text_end")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=512)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    print("===== PROMPT =====")
    print(args.prompt)
    print("new_tokens:", args.new_tokens)
    print("max_seq:", args.max_seq)

    transformers_text, transformers_stats = run_transformers(model_dir, args.prompt, args.new_tokens)
    print_result("transformers_bf16", transformers_text, transformers_stats)

    qfast_text, qfast_stats = run_qfast(model_dir, args.prompt, args.new_tokens, args.max_seq)
    print_result("qfast_int4", qfast_text, qfast_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
