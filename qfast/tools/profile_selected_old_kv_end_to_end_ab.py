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

from qfast.runtime.long_context_block_index import plan_text_kv_blocks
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


def build_chat_prompt(transcript, question_text: str) -> str:
    parts = ["<|im_start|>system\nYou are a long-context evaluation assistant.<|im_end|>"]
    for role, text in transcript:
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>")
    parts.append(f"<|im_start|>user\n{question_text}<|im_end|>\n<|im_start|>assistant\n")
    return "\n".join(parts)


def build_transcript_prompt(transcript) -> str:
    parts = ["<|im_start|>system\nYou are a long-context evaluation assistant.<|im_end|>"]
    for role, text in transcript:
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>")
    return "\n".join(parts) + "\n"


def build_retrieval_text(memory: LongConversationMemory, query: str, *, top_k: int) -> str:
    retrieved = memory.retrieve(query, top_k=top_k)
    text = memory._format_retrieved(retrieved)
    if not text:
        return ""
    return (
        "<|im_start|>system\nOlder conversation summary:\n"
        + memory._global_summary()
        + "<|im_end|>\n<|im_start|>system\nRetrieved older context:\n"
        + text
        + "<|im_end|>"
    )


def run_baseline_mode(tokenizer, transcript, question, args, *, mode: str) -> dict[str, Any]:
    memory = make_memory(tokenizer, transcript, recent_tokens=args.recent_tokens, chunk_tokens=args.chunk_tokens)
    if mode == "recent_only":
        prompt = build_chat_prompt(
            transcript[-max(2, len(transcript) // 4) :],
            question.text,
        )
    elif mode == "retrieved_text":
        prompt = build_chat_prompt(transcript[-max(2, len(transcript) // 4) :], question.text)
        retrieved = build_retrieval_text(memory, question.text, top_k=args.top_k)
        prompt = prompt.replace("<|im_start|>user\n", retrieved + "\n<|im_start|>user\n", 1) if retrieved else prompt
    else:
        raise ValueError(mode)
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
        sampler = QFastSamplerConfig(
            temperature=args.temperature,
            top_k=args.top_k_sample,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )
        cap = min(args.max_new_tokens, session.remaining_tokens)
        t1 = time.perf_counter()
        new_ids = session.generate(cap, sampler=sampler)
        decode_seconds = time.perf_counter() - t1
        raw_answer = tokenizer.decode(new_ids)
        answer = repair_mojibake(raw_answer)
        return {
            "name": question.name,
            "mode": mode,
            "question": question.text,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(new_ids),
            "ended_by_eos": bool(new_ids and new_ids[-1] in session.eos_ids),
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "decode_ms_per_token": decode_seconds * 1000 / len(new_ids) if new_ids else None,
            "prompt_evidence": evidence_hits(prompt, question.expected_terms),
            "answer_quality": evidence_hits(answer, question.expected_terms),
            "answer": answer,
            "failed": False,
            "note": "baseline path; no selected-old KV scratch injection",
        }
    except Exception as exc:
        return {
            "name": question.name,
            "mode": mode,
            "question": question.text,
            "prompt_tokens": len(prompt_ids),
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        runtime.close()


def run_scratch_mode(tokenizer, transcript, question, args, *, mode: str) -> dict[str, Any]:
    memory = make_memory(tokenizer, transcript, recent_tokens=args.recent_tokens, chunk_tokens=args.chunk_tokens)
    raw_prompt = build_chat_prompt(transcript, question.text)
    prompt_ids = list(tokenizer.encode(raw_prompt).ids)
    runtime = QFastRuntime(
        model_dir=Path(args.model_dir),
        qfast_path=args.qfast_path,
        max_seq=max(args.max_seq, len(prompt_ids) + args.reserve_tokens),
    )
    session = QFastSession(runtime, eos_ids=eos_ids_from_tokenizer(tokenizer))
    try:
        t0 = time.perf_counter()
        prefix_ids = list(tokenizer.encode(build_transcript_prompt(transcript)).ids)
        session.prefill_or_reuse_ids(prefix_ids)
        prefill_seconds = time.perf_counter() - t0
        table = runtime.kv_block_table
        retrieved = memory.retrieve(question.text, top_k=args.top_k)
        plan = plan_text_kv_blocks(
            chunks=memory.archived_chunks,
            retrieved=retrieved,
            table=table,
            total_logical_tokens=session.seq_len,
            recent_tokens=args.recent_tokens,
        )
        entries_by_layer: dict[int, list[Any]] = {}
        for entry in table.entries:
            if entry.status in {"selected_old", "quantized_candidate"} and entry.valid:
                entries_by_layer.setdefault(entry.layer, []).append(entry)
        runtime.configure_selected_old_kv_scratch(
            entries_by_layer,
            recent_tokens=args.recent_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        if mode == "selected_scratch":
            suffix = f"<|im_start|>user\n{question.text}<|im_end|>\n<|im_start|>assistant\n"
        elif mode == "retrieved_plus_selected_scratch":
            retrieved_text = build_retrieval_text(memory, question.text, top_k=args.top_k)
            suffix = (
                (retrieved_text + "\n") if retrieved_text else ""
            ) + f"<|im_start|>user\n{question.text}<|im_end|>\n<|im_start|>assistant\n"
        else:
            raise ValueError(mode)
        suffix_ids = list(tokenizer.encode(suffix).ids)
        t1 = time.perf_counter()
        session.append_tokens(suffix_ids, sync_cpp=False)
        prefill_seconds += time.perf_counter() - t1
        sampler = QFastSamplerConfig(
            temperature=args.temperature,
            top_k=args.top_k_sample,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )
        cap = min(args.max_new_tokens, session.remaining_tokens)
        t2 = time.perf_counter()
        new_ids = session.generate(cap, sampler=sampler)
        decode_seconds = time.perf_counter() - t2
        raw_answer = tokenizer.decode(new_ids)
        answer = repair_mojibake(raw_answer)
        return {
            "name": question.name,
            "mode": mode,
            "question": question.text,
            "prompt_tokens": len(prefix_ids) + len(suffix_ids),
            "generated_tokens": len(new_ids),
            "ended_by_eos": bool(new_ids and new_ids[-1] in session.eos_ids),
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "decode_ms_per_token": decode_seconds * 1000 / len(new_ids) if new_ids else None,
            "prompt_evidence": evidence_hits(raw_prompt + suffix, question.expected_terms),
            "answer_quality": evidence_hits(answer, question.expected_terms),
            "answer": answer,
            "kv_scratch_snapshot": runtime.selected_old_kv_scratch_snapshot(),
            "kv_plan": plan.to_dict(),
            "failed": False,
            "note": (
                "selected-old KV scratch is an env-gated runtime candidate; it injects scratch KV during decode "
                "but still uses the existing full-attention kernel."
            ),
        }
    except Exception as exc:
        return {
            "name": question.name,
            "mode": mode,
            "question": question.text,
            "prompt_tokens": len(prompt_ids),
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end A/B with selected-old KV scratch candidate.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--turns", type=int, default=180)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-seq", type=int, default=8192)
    parser.add_argument("--reserve-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--modes", type=parse_names, default=parse_names("recent_only,retrieved_text,selected_scratch,retrieved_plus_selected_scratch"))
    parser.add_argument("--questions", type=parse_names, default=parse_names("old_fact"))
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-k-sample", type=int, default=30)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=20260519)
    parser.add_argument("--out", default="qfast/profiles/selected_old_kv_end_to_end_ab_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    transcript = build_transcript(args.turns)
    rows = []
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    def write_partial(partial: bool) -> None:
        result = {
            "mode": "selected-old-kv-end-to-end-ab",
            "turns": args.turns,
            "recent_tokens": args.recent_tokens,
            "chunk_tokens": args.chunk_tokens,
            "top_k": args.top_k,
            "max_new_tokens": args.max_new_tokens,
            "modes": args.modes,
            "questions": args.questions,
            "rows": rows,
            "partial": bool(partial),
            "notes": [
                "recent_only and retrieved_text are normal generation baselines.",
                "selected_scratch and retrieved_plus_selected_scratch are env-gated decode candidates that prefill the full raw transcript, then inject selected-old KV scratch at decode time.",
                "This is a true decode-time old-KV read path, but it still uses scratch-gather; direct-read remains profile-only until the full-layer path is split safely.",
            ],
        }
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    question_set = set(args.questions)
    for question in QUESTIONS:
        if question.name not in question_set:
            continue
        for mode in args.modes:
            print(f"question={question.name} mode={mode}", flush=True)
            if mode in {"recent_only", "retrieved_text"}:
                row = run_baseline_mode(tokenizer, transcript, question, args, mode=mode)
            else:
                row = run_scratch_mode(tokenizer, transcript, question, args, mode=mode)
            rows.append(row)
            if row.get("failed"):
                print("  failed:", row.get("error"), flush=True)
            else:
                print(
                    f"  prompt_tokens={row['prompt_tokens']} generated={row['generated_tokens']} eos={row['ended_by_eos']} "
                    f"answer_hits={row['answer_quality']['hit_count']}/{row['answer_quality']['total']}",
                    flush=True,
                )
                print("  answer:", row["answer"].replace("\n", " ")[:220], flush=True)
            write_partial(partial=True)

    write_partial(partial=False)
    print("profile_path:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
