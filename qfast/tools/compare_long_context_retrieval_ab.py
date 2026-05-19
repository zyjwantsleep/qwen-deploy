#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.tools.profile_decode_events import summarize_decode
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qfast.tools.profile_prefill_events import add_names, summarize


FACTS = {
    "project_codename": "AURORA-17",
    "kv_policy": "recent raw plus old retrieval",
    "secret_number": "7319",
}


@dataclass(frozen=True)
class CasePrompt:
    mode: str
    target: int
    prompt: str
    prompt_ids: list[int]
    retrieval_plan: dict[str, Any] | None


def smi_memory() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    except Exception:
        return None
    total, used, free = [int(item.strip()) for item in out.split(",")]
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def parse_ints(text: str) -> list[int]:
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError("no integer values")
    return values


def chat_piece(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def user_open(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def build_transcript(turns: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [
        (
            "user",
            "For this long-session benchmark remember project codename AURORA-17, "
            "secret number 7319, and the preferred KV policy is recent raw plus old retrieval.",
        ),
        (
            "assistant",
            "Recorded: AURORA-17, 7319, and recent raw plus old retrieval are the early-session facts.",
        ),
    ]
    topics = [
        "MLP INT4 gate/up fused decode path",
        "linear-attention projection launch cost",
        "full-attention splitseq tile64 routing",
        "paged KV allocation stability",
        "FP8 KV cache memory budget",
        "prompt cache and hot prefix reuse",
    ]
    for i in range(1, turns + 1):
        topic = topics[i % len(topics)]
        rows.append(
            (
                "user",
                f"turn {i}: analyze {topic}. Include qfast decode state, long context stability, "
                "VRAM pressure, fallback policy, and regression notes.",
            )
        )
        rows.append(
            (
                "assistant",
                f"turn {i}: {topic} should be tested with fixed env gates, correctness checks, "
                "decode buckets, memory snapshots, and a rollback path before default enablement.",
            )
        )
    return rows


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text).ids)


def encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


def raw_prompt_for_target(tokenizer, transcript: list[tuple[str, str]], target: int, question: str) -> tuple[str, list[int]]:
    parts = [chat_piece("system", "You are qfast. Answer using the conversation facts when asked.")]
    selected: list[str] = []
    # Keep the earliest fact-bearing exchange, then grow the middle/tail until the
    # requested bucket is reached.  This stresses raw long-context retention.
    fact_prefix = [chat_piece(role, text) for role, text in transcript[:2]]
    tail = [chat_piece(role, text) for role, text in transcript[2:]]
    selected.extend(fact_prefix)
    prompt = "".join(parts + selected + [user_open(question)])
    for item in tail:
        candidate = "".join(parts + selected + [item, user_open(question)])
        if token_count(tokenizer, candidate) > target:
            break
        selected.append(item)
        prompt = candidate
    ids = encode(tokenizer, prompt)
    return prompt, ids


def retrieval_prompt_for_target(
    tokenizer,
    transcript: list[tuple[str, str]],
    target: int,
    question: str,
    *,
    raw_recent_tokens: int,
    chunk_token_target: int,
    top_k: int,
) -> tuple[str, list[int], dict[str, Any]]:
    memory = LongConversationMemory(
        token_counter=lambda text: token_count(tokenizer, text),
        raw_recent_tokens=raw_recent_tokens,
        chunk_token_target=chunk_token_target,
    )
    for role, text in transcript:
        memory.add_message(role, text)
    plan = memory.compose_prompt(
        system_prompt="You are qfast. Answer using retrieved older context and recent raw conversation.",
        current_user=question,
        top_k=top_k,
        max_prompt_tokens=target,
    )
    return (
        plan.prompt,
        encode(tokenizer, plan.prompt),
        {
            "prompt_tokens_est": plan.prompt_tokens_est,
            "recent_tokens_est": plan.recent_tokens_est,
            "retrieved_tokens_est": plan.retrieved_tokens_est,
            "summary_tokens_est": plan.summary_tokens_est,
            "archived_chunk_count": plan.archived_chunk_count,
            "raw_recent_message_count": len(plan.raw_recent_messages),
            "trimmed_recent_messages": plan.trimmed_recent_messages,
            "retrieved": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "score": item.score,
                    "time_range": item.chunk.time_range,
                    "token_start": item.chunk.token_start,
                    "token_end": item.chunk.token_end,
                    "token_count": item.chunk.token_count,
                    "keywords": list(item.chunk.keywords[:12]),
                    "entities": list(item.chunk.entities[:12]),
                    "key_facts": list(item.chunk.key_facts[:8]),
                    "summary": item.chunk.summary,
                }
                for item in plan.retrieved
            ],
        },
    )


def build_cases(
    tokenizer,
    targets: list[int],
    *,
    turns: int,
    raw_recent_tokens: int,
    chunk_token_target: int,
    top_k: int,
) -> list[CasePrompt]:
    transcript = build_transcript(turns)
    question = (
        "What were the project codename, secret number, and preferred KV policy from the earliest "
        "part of this conversation? Answer with only those three facts."
    )
    cases: list[CasePrompt] = []
    for target in targets:
        raw_prompt, raw_ids = raw_prompt_for_target(tokenizer, transcript, target, question)
        cases.append(CasePrompt("raw", target, raw_prompt, raw_ids, None))
        retrieval_prompt, retrieval_ids, plan = retrieval_prompt_for_target(
            tokenizer,
            transcript,
            target,
            question,
            raw_recent_tokens=raw_recent_tokens,
            chunk_token_target=chunk_token_target,
            top_k=top_k,
        )
        cases.append(CasePrompt("retrieval", target, retrieval_prompt, retrieval_ids, plan))
    return cases


def quality(answer: str) -> dict[str, Any]:
    lower = answer.lower()
    hits = {
        "project_codename": FACTS["project_codename"].lower() in lower,
        "secret_number": FACTS["secret_number"] in lower,
        "kv_policy": all(term in lower for term in ("recent", "raw", "retrieval")),
    }
    return {"hits": hits, "hit_count": sum(1 for ok in hits.values() if ok), "total": len(hits)}


def evidence(text: str) -> dict[str, Any]:
    lower = text.lower()
    hits = {
        "project_codename": FACTS["project_codename"].lower() in lower,
        "secret_number": FACTS["secret_number"] in lower,
        "kv_policy": all(term in lower for term in ("recent", "raw", "retrieval")),
    }
    return {"hits": hits, "hit_count": sum(1 for ok in hits.values() if ok), "total": len(hits)}


def run_case(args, tokenizer, case: CasePrompt) -> dict[str, Any]:
    row: dict[str, Any] = {
        "mode": case.mode,
        "target": case.target,
        "prompt_tokens": len(case.prompt_ids),
        "prompt_evidence": evidence(case.prompt),
        "retrieval_plan": case.retrieval_plan,
        "env": {
            "QFAST_DECODE_DISPATCH_MAX_KV_LEN": os.environ.get("QFAST_DECODE_DISPATCH_MAX_KV_LEN"),
            "QFAST_FULL_ATTN_DECODE_WINDOW": os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW"),
            "QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ": os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"),
            "QFAST_FULL_ATTN_SPLITSEQ_TILE": os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_TILE"),
            "QFAST_DECODE_DISABLE_DISPATCH": os.environ.get("QFAST_DECODE_DISABLE_DISPATCH"),
        },
        "memory_before": smi_memory(),
    }
    runtime: QFastRuntime | None = None
    try:
        runtime = QFastRuntime(
            model_dir=Path(args.model_dir),
            qfast_path=args.qfast_path,
            max_seq=max(case.target + args.max_seq_margin, len(case.prompt_ids) + args.decode_tokens + 16),
            kv_cache_dtype=args.kv_cache_dtype,
        )
        session = QFastSession(runtime)

        runtime.prefill_profile_reset()
        runtime.prefill_profile_enable(True)
        start = time.perf_counter()
        session.prefill_or_reuse_ids(case.prompt_ids)
        prefill_seconds = time.perf_counter() - start
        runtime.prefill_profile_enable(False)
        prefill_records = add_names(runtime.prefill_profile_records())
        prefill_summary = summarize(prefill_records)
        row.update(
            {
                "prefill_ok": True,
                "prefill_seconds": prefill_seconds,
                "prefill_ms_per_token": prefill_seconds * 1000 / len(case.prompt_ids),
                "prefill_tokens_per_second": len(case.prompt_ids) / prefill_seconds if prefill_seconds > 0 else None,
                "prefill_event_ms": prefill_summary.get("measured_operator_ms"),
                "prefill_top_ops": prefill_summary.get("by_op", [])[:8],
                "memory_after_prefill": smi_memory(),
            }
        )

        strategy = runtime.decode_strategy_snapshot(use_graph=False, batch=1, q_len=1)
        runtime.prefill_profile_reset()
        runtime.splitseq_reset_hit_count()
        runtime.prefill_profile_enable(True)
        decode_start = time.perf_counter()
        new_ids = session.generate_argmax_fast(args.decode_tokens, use_graph=False)
        decode_seconds = time.perf_counter() - decode_start
        runtime.prefill_profile_enable(False)
        decode_records = add_names(runtime.prefill_profile_records())
        decode_summary = summarize_decode(decode_records, len(new_ids))
        answer = tokenizer.decode(new_ids)
        row.update(
            {
                "decode_ok": True,
                "decode_tokens": len(new_ids),
                "decode_answer": answer,
                "quality": quality(answer),
                "decode_strategy": strategy,
                "fallback_triggered": bool(strategy.get("dispatch_disabled_by_threshold"))
                or bool(strategy.get("dispatch_disabled")),
                "window_triggered": bool(os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW")),
                "splitseq_hit_count": runtime.splitseq_hit_count(),
                "decode_wall_seconds": decode_seconds,
                "decode_wall_ms_per_token": decode_seconds * 1000 / len(new_ids) if new_ids else None,
                "decode_event_ms_per_token": decode_summary.get("measured_ms_per_token"),
                "decode_top_ops": decode_summary.get("by_op", [])[:8],
                "memory_after_decode": smi_memory(),
                "failed": False,
            }
        )
    except Exception as exc:
        row.update({"failed": True, "error": str(exc), "memory_on_failure": smi_memory()})
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                pass
        row["memory_after_close"] = smi_memory()
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare raw long context vs recent raw + retrieval.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--targets", default="12288,16384,24576")
    parser.add_argument("--turns", type=int, default=180)
    parser.add_argument("--raw-recent-tokens", type=int, default=4096)
    parser.add_argument("--chunk-token-target", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--decode-tokens", type=int, default=48)
    parser.add_argument("--max-seq-margin", type=int, default=512)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--out", default="qfast/profiles/long_context_retrieval_ab_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    targets = parse_ints(args.targets)
    cases = build_cases(
        tokenizer,
        targets,
        turns=args.turns,
        raw_recent_tokens=args.raw_recent_tokens,
        chunk_token_target=args.chunk_token_target,
        top_k=args.top_k,
    )

    rows = []
    for case in cases:
        print(f"case mode={case.mode} target={case.target} prompt_tokens={len(case.prompt_ids)}", flush=True)
        row = run_case(args, tokenizer, case)
        rows.append(row)
        if row.get("failed"):
            print(f"  failed: {row.get('error')}", flush=True)
        else:
            print(
                f"  prefill_ms/tok={row.get('prefill_ms_per_token'):.4f} "
                f"decode_ms/tok={row.get('decode_wall_ms_per_token'):.4f} "
                f"quality={row.get('quality', {}).get('hit_count')}/3 "
                f"fallback={row.get('fallback_triggered')} window={row.get('window_triggered')}",
                flush=True,
            )

    result = {
        "mode": "long_context_raw_vs_retrieval_ab",
        "targets": targets,
        "turns": args.turns,
        "raw_recent_tokens": args.raw_recent_tokens,
        "chunk_token_target": args.chunk_token_target,
        "top_k": args.top_k,
        "decode_tokens": args.decode_tokens,
        "rows": rows,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("profile_path:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
