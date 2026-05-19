#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSamplerConfig, QFastSession
from qfast.tools.compare_transformers_qfast_text import build_chat_prompt


@dataclass(frozen=True)
class EvalCase:
    name: str
    prompt: str
    new_tokens: int
    checks: tuple[str, ...]
    force_no_think: bool = False


CASES = [
    EvalCase(
        "five_items",
        "Explain how to optimize a local LLM desktop agent. Output exactly five numbered items, one sentence each.",
        160,
        ("numbered_5", "no_obvious_repeat"),
    ),
    EvalCase(
        "json_tool",
        (
            "Return only one JSON object for a tool call. The user wants to open calculator with expression 17*23. "
            "Use keys tool and arguments, where arguments is an object."
        ),
        96,
        ("json_object", "contains_tool_arguments"),
    ),
    EvalCase(
        "memory_follow",
        (
            "Remember these facts: project_name is OpenClaw, target_device is RTX 5070 Laptop, and priority is long sessions. "
            "Now answer in one sentence: what is the project_name and target_device?"
        ),
        96,
        ("contains_openclaw", "contains_5070", "no_obvious_repeat"),
    ),
    EvalCase(
        "calculator_tool_math",
        (
            "Return only one JSON object for a calculator tool call to compute 37*24. "
            "Use keys tool and arguments, with arguments.expression set to the arithmetic expression."
        ),
        96,
        ("json_object", "contains_tool_arguments", "contains_expression_37_24"),
        True,
    ),
    EvalCase(
        "long_thinking",
        (
            "Think through a plan for a local LLM runtime that needs long conversations, low VRAM use, and fast inference. "
            "Then provide a concise final plan."
        ),
        256,
        ("has_think", "no_obvious_repeat"),
    ),
]


def load_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def eos_ids_from_tokenizer(tokenizer) -> set[int]:
    eos_ids = set()
    for token in ["<|im_end|>", "<|endoftext|>"]:
        item = tokenizer.token_to_id(token)
        if item is not None:
            eos_ids.add(int(item))
    return eos_ids


def run_qfast_case(
    runtime: QFastRuntime,
    tokenizer,
    case: EvalCase,
    *,
    sampler: QFastSamplerConfig | None,
) -> tuple[str, dict[str, float]]:
    session = QFastSession(runtime, eos_ids=eos_ids_from_tokenizer(tokenizer))
    prompt_text = build_chat_prompt(case.prompt)
    if case.force_no_think:
        prompt_text += "<think>\n\n</think>\n\n"
    prompt_ids = list(tokenizer.encode(prompt_text).ids)
    prefill_start = time.perf_counter()
    session.prefill_ids(prompt_ids)
    prefill_seconds = time.perf_counter() - prefill_start
    generate_start = time.perf_counter()
    new_ids = session.generate(case.new_tokens, sampler=sampler)
    generate_seconds = time.perf_counter() - generate_start
    return tokenizer.decode(session.generated_ids), {
        "prefill_seconds": prefill_seconds,
        "generate_seconds": generate_seconds,
        "new_tokens": float(len(new_ids)),
    }


def run_transformers_case(model_dir: Path, case: EvalCase) -> tuple[str, dict[str, float]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cuda")
    model.eval()
    prompt_text = build_chat_prompt(case.prompt)
    if case.force_no_think:
        prompt_text += "<think>\n\n</think>\n\n"
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=case.new_tokens, do_sample=False)
    torch.cuda.synchronize()
    generate_seconds = time.perf_counter() - start
    text = tokenizer.decode(out[0], skip_special_tokens=False)
    del out, inputs, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return text, {"prefill_seconds": 0.0, "generate_seconds": generate_seconds, "new_tokens": float(case.new_tokens)}


def answer_part(text: str) -> str:
    if "assistant\n" in text:
        return text.split("assistant\n", 1)[1]
    if "<|im_start|>assistant" in text:
        return text.split("<|im_start|>assistant", 1)[1]
    return text


def no_obvious_repeat(text: str) -> bool:
    ans = answer_part(text)
    phrases = re.findall(r"[A-Za-z][A-Za-z ]{8,60}", ans)
    seen: dict[str, int] = {}
    for phrase in phrases:
        key = " ".join(phrase.lower().split())
        if len(key) < 12:
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 4:
            return False
    return True


def run_checks(case: EvalCase, text: str) -> dict[str, bool]:
    ans = answer_part(text)
    results: dict[str, bool] = {}
    for check in case.checks:
        if check == "numbered_5":
            results[check] = len(re.findall(r"(?m)^\s*[1-5][.)]\s+", ans)) >= 5
        elif check == "json_object":
            stripped = ans.strip()
            start = stripped.find("{")
            end = stripped.rfind("}")
            ok = False
            if start >= 0 and end > start:
                try:
                    json.loads(stripped[start : end + 1])
                    ok = True
                except json.JSONDecodeError:
                    ok = False
            results[check] = ok
        elif check == "contains_tool_arguments":
            low = ans.lower()
            results[check] = "tool" in low and "arguments" in low
        elif check == "contains_openclaw":
            results[check] = "openclaw" in ans.lower()
        elif check == "contains_5070":
            results[check] = "5070" in ans
        elif check == "contains_888":
            results[check] = "888" in ans
        elif check == "contains_expression_37_24":
            compact = ans.replace(" ", "")
            results[check] = "37*24" in compact
        elif check == "has_think":
            results[check] = "<think>" in ans
        elif check == "no_obvious_repeat":
            results[check] = no_obvious_repeat(text)
        else:
            results[check] = False
    return results


def print_result(case: EvalCase, mode: str, text: str, stats: dict[str, float]) -> None:
    checks = run_checks(case, text)
    passed = all(checks.values())
    print(f"===== {case.name} / {mode} =====")
    print("passed:", passed)
    print("checks:", checks)
    print("prefill_seconds:", round(stats["prefill_seconds"], 6))
    print("generate_seconds:", round(stats["generate_seconds"], 6))
    new_tokens = int(stats["new_tokens"])
    print("new_tokens:", new_tokens)
    if stats["generate_seconds"] > 0:
        print("tokens_per_second:", round(new_tokens / stats["generate_seconds"], 6))
    print("text_begin")
    print(text)
    print("text_end")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--max-seq", type=int, default=768)
    parser.add_argument("--case", default="all")
    parser.add_argument("--include-transformers", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--save-json", default=None)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    selected = CASES if args.case == "all" else [case for case in CASES if case.name == args.case]
    if not selected:
        raise SystemExit(f"unknown case: {args.case}")

    records = []

    if args.include_transformers:
        for case in selected:
            text, stats = run_transformers_case(model_dir, case)
            print_result(case, "transformers_bf16", text, stats)
            checks = run_checks(case, text)
            records.append({"case": case.name, "mode": "transformers_bf16", "passed": all(checks.values()), "checks": checks, "stats": stats, "text": text})

    tokenizer = load_tokenizer(model_dir)
    sampler = None
    mode = "qfast_argmax"
    if args.sample:
        sampler = QFastSamplerConfig(temperature=0.7, top_k=40, top_p=0.9, repetition_penalty=1.08, seed=args.seed)
        mode = "qfast_sampler"
    with QFastRuntime(model_dir=model_dir, max_seq=args.max_seq) as runtime:
        for case in selected:
            runtime.reset_sequence_state()
            text, stats = run_qfast_case(runtime, tokenizer, case, sampler=sampler)
            print_result(case, mode, text, stats)
            checks = run_checks(case, text)
            records.append({"case": case.name, "mode": mode, "passed": all(checks.values()), "checks": checks, "stats": stats, "text": text})
    if args.save_json is not None:
        Path(args.save_json).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
