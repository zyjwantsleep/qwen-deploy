#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSamplerConfig, QFastSession
from qfast.tools.eval_quality import eos_ids_from_tokenizer
from qfast.tools.manual_long_context_quality_probe import QUESTIONS, build_transcript, evidence_hits, repair_mojibake
from qfast.tools.profile_prefill_chunks import load_tokenizer


def parse_names(text: str) -> list[str]:
    items = [item.strip() for item in text.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected comma-separated names")
    return items


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text).ids)


def make_memory(tokenizer, transcript, *, recent_tokens: int, chunk_tokens: int) -> LongConversationMemory:
    memory = LongConversationMemory(
        token_counter=lambda text: token_count(tokenizer, text),
        raw_recent_tokens=recent_tokens,
        chunk_token_target=chunk_tokens,
    )
    for role, text in transcript:
        memory.add_message(role, text)
    memory.archive_stable_prefix()
    return memory


def mode_prompt(
    memory: LongConversationMemory,
    *,
    system_prompt: str,
    current_user: str,
    mode: str,
    top_k: int,
    max_prompt_tokens: int,
) -> tuple[str, dict[str, Any]]:
    memory.archive_stable_prefix()
    retrieved = memory.retrieve(current_user, top_k=top_k)
    recent = memory._recent_messages()
    recent_parts = [memory._format_message(msg) for msg in recent]
    summary_enabled = bool(memory.archived_chunks)

    base_parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
    if mode in {"retrieved_text", "retrieved_plus_selected_scratch"}:
        if summary_enabled:
            base_parts.append(f"<|im_start|>system\nOlder conversation summary:\n{memory._global_summary()}<|im_end|>")
        retrieved_text = memory._format_retrieved(retrieved)
        if retrieved_text:
            base_parts.append(f"<|im_start|>system\nRetrieved older context:\n{retrieved_text}<|im_end|>")
    else:
        retrieved_text = ""

    selected_text = ""
    if mode in {"selected_scratch", "retrieved_plus_selected_scratch"} and retrieved:
        rows = []
        for item in retrieved:
            chunk = item.chunk
            rows.append(
                f"[{chunk.chunk_id} turns {chunk.time_range[0]}-{chunk.time_range[1]} score={item.score:.3f}]\n"
                f"selected-old-kv-scratch:\n{chunk.text}\n"
                + (f"structured_facts:\n{memory._format_structured_facts(chunk)}" if chunk.structured_facts else "")
            )
        selected_text = "\n\n".join(rows)
        base_parts.append(f"<|im_start|>system\nSelected old KV scratch context:\n{selected_text}<|im_end|>")

    candidate = "\n".join(base_parts + recent_parts + [memory._format_user_open(current_user)])
    if memory.token_counter(candidate) > max_prompt_tokens:
        while recent_parts and memory.token_counter(candidate) > max_prompt_tokens:
            recent_parts.pop(0)
            candidate = "\n".join(base_parts + recent_parts + [memory._format_user_open(current_user)])
    info = {
        "prompt_tokens_est": memory.token_counter(candidate),
        "recent_tokens_est": sum(memory._count_message(msg) for msg in recent),
        "retrieved_tokens_est": memory.token_counter(retrieved_text) if retrieved_text else 0,
        "selected_scratch_tokens_est": memory.token_counter(selected_text) if selected_text else 0,
        "archived_chunk_count": len(memory.archived_chunks),
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
                "token_start": item.chunk.token_start,
                "token_end": item.chunk.token_end,
                "structured_facts": {key: list(value) for key, value in item.chunk.structured_facts.items()},
            }
            for item in retrieved
        ],
    }
    return candidate, info


def run_question(tokenizer, transcript, question, args, *, mode: str) -> dict[str, Any]:
    memory = make_memory(tokenizer, transcript, recent_tokens=args.recent_tokens, chunk_tokens=args.chunk_tokens)
    prompt, plan_info = mode_prompt(
        memory,
        system_prompt=(
            "你是 qfast 长上下文质量测试助手。回答时只依赖当前模式给到的上下文，不要编造；"
            "如果证据不够就直接说证据不足。"
        ),
        current_user=question.text,
        mode=mode,
        top_k=args.top_k,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    prompt_ids = list(tokenizer.encode(prompt).ids)
    runtime = QFastRuntime(
        model_dir=Path(args.model_dir),
        qfast_path=args.qfast_path,
        max_seq=max(args.max_seq, len(prompt_ids) + args.reserve_tokens),
    )
    session = QFastSession(runtime, eos_ids=eos_ids_from_tokenizer(tokenizer))
    try:
        t0 = time.perf_counter()
        session.prefill_or_reuse_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - t0
        cap = min(args.max_new_tokens, session.remaining_tokens)
        sampler = QFastSamplerConfig(
            temperature=args.temperature,
            top_k=args.top_k_sample,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )
        t1 = time.perf_counter()
        new_ids = session.generate(cap, sampler=sampler)
        decode_seconds = time.perf_counter() - t1
        raw_answer = tokenizer.decode(new_ids)
        answer = repair_mojibake(raw_answer)
        ended = bool(new_ids and new_ids[-1] in session.eos_ids)
        return {
            "name": question.name,
            "kind": question.kind,
            "mode": mode,
            "question": question.text,
            "expected_terms": list(question.expected_terms),
            "prompt_tokens": len(prompt_ids),
            "generation_cap_remaining_tokens": cap,
            "generated_tokens": len(new_ids),
            "ended_by_eos": ended,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "decode_ms_per_token": decode_seconds * 1000 / len(new_ids) if new_ids else None,
            "prompt_evidence": evidence_hits(prompt, question.expected_terms),
            "answer_quality": evidence_hits(answer, question.expected_terms),
            "answer_raw": raw_answer,
            "answer": answer,
            "plan": plan_info,
            "failed": False,
            "note": (
                "modes selected_scratch / retrieved_plus_selected_scratch are prompt-proxy upper bounds; "
                "the production runtime does not yet inject selected-old KV blocks into attention."
            ),
        }
    except Exception as exc:
        return {
            "name": question.name,
            "kind": question.kind,
            "mode": mode,
            "question": question.text,
            "expected_terms": list(question.expected_terms),
            "prompt_tokens": len(prompt_ids),
            "plan": plan_info,
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end long-context generation A/B harness.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--turns", type=int, default=180)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-prompt-tokens", type=int, default=6144)
    parser.add_argument("--max-seq", type=int, default=8192)
    parser.add_argument("--reserve-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--modes", type=parse_names, default=parse_names("recent_only,retrieved_text,selected_scratch,retrieved_plus_selected_scratch"))
    parser.add_argument("--questions", type=parse_names, default=parse_names("old_fact,middle_state"))
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-k-sample", type=int, default=30)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=20260519)
    parser.add_argument("--out", default="qfast/profiles/long_context_generation_ab_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    transcript = build_transcript(args.turns)
    rows = []
    for question in QUESTIONS:
        if question.name not in set(args.questions):
            continue
        for mode in args.modes:
            print(f"question={question.name} mode={mode}", flush=True)
            row = run_question(tokenizer, transcript, question, args, mode=mode)
            rows.append(row)
            if row.get("failed"):
                print("  failed:", row.get("error"), flush=True)
            else:
                print(
                    f"  prompt_tokens={row['prompt_tokens']} generated={row['generated_tokens']} eos={row['ended_by_eos']} "
                    f"prompt_hits={row['prompt_evidence']['hit_count']}/{row['prompt_evidence']['total']} "
                    f"answer_hits={row['answer_quality']['hit_count']}/{row['answer_quality']['total']}",
                    flush=True,
                )
                print("  answer:", row["answer"].replace("\n", " ")[:220], flush=True)

    result = {
        "mode": "long-context-generation-ab",
        "turns": args.turns,
        "recent_tokens": args.recent_tokens,
        "chunk_tokens": args.chunk_tokens,
        "top_k": args.top_k,
        "max_prompt_tokens": args.max_prompt_tokens,
        "modes": args.modes,
        "questions": args.questions,
        "rows": rows,
        "notes": [
            "recent_only and retrieved_text are true end-to-end generation modes.",
            "selected_scratch and retrieved_plus_selected_scratch are prompt-proxy upper bounds for the selected-old-KV idea.",
            "The production runtime still does not directly inject selected old KV blocks into attention.",
        ],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("profile_path:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
