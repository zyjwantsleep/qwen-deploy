#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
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


OLD_FACTS = {
    "codename": "AURORA-17",
    "secret": "7319",
    "policy": "recent raw plus old retrieval",
}
RECENT_FACTS = {
    "ticket": "RX-4096",
    "owner": "Mira",
    "deadline": "Friday",
}


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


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


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text).ids)


def encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


def build_transcript(turns: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [
        (
            "user",
            "Remember these early-session key facts: project codename AURORA-17, "
            "secret number 7319, and preferred policy recent raw plus old retrieval.",
        ),
        (
            "assistant",
            "Recorded early facts: AURORA-17, 7319, and recent raw plus old retrieval.",
        ),
    ]
    topics = [
        "MLP INT4 gate/up fused decode",
        "linear-attention projection launch merge",
        "full-attention splitseq tile64",
        "KV block budget and crop policy",
        "FP8 KV cache candidate",
        "disk KV cache restore path",
    ]
    for i in range(1, turns + 1):
        topic = topics[i % len(topics)]
        rows.append(
            (
                "user",
                f"turn {i}: analyze {topic}. Track prompt tokens, prefill time, decode time, VRAM, "
                "fallback, windowing, correctness, and rollback notes.",
            )
        )
        rows.append(
            (
                "assistant",
                f"turn {i}: {topic} should stay env-gated until qfast long-context regression passes. "
                "Record component timing, memory pressure, and quality risks.",
            )
        )
    rows.append(
        (
            "user",
            "Recent-context key facts: active ticket RX-4096, owner Mira, and deadline Friday.",
        )
    )
    rows.append(
        (
            "assistant",
            "Recorded recent facts: ticket RX-4096, owner Mira, deadline Friday.",
        )
    )
    return rows


def evidence(text: str) -> dict[str, Any]:
    lower = text.lower()
    old_hits = {
        "codename": OLD_FACTS["codename"].lower() in lower,
        "secret": OLD_FACTS["secret"] in lower,
        "policy": all(term in lower for term in ("recent", "raw", "retrieval")),
    }
    recent_hits = {
        "ticket": RECENT_FACTS["ticket"].lower() in lower,
        "owner": RECENT_FACTS["owner"].lower() in lower,
        "deadline": RECENT_FACTS["deadline"].lower() in lower,
    }
    return {
        "old": {"hits": old_hits, "hit_count": sum(old_hits.values()), "total": len(old_hits)},
        "recent": {"hits": recent_hits, "hit_count": sum(recent_hits.values()), "total": len(recent_hits)},
    }


def build_prompt(tokenizer, *, turns: int, budget: int, recent_window: int, chunk_tokens: int, top_k: int) -> tuple[str, dict[str, Any]]:
    memory = LongConversationMemory(
        token_counter=lambda text: token_count(tokenizer, text),
        raw_recent_tokens=recent_window,
        chunk_token_target=chunk_tokens,
    )
    for role, text in build_transcript(turns):
        memory.add_message(role, text)
    question = (
        "Answer both checks concisely. Old-history check: what are the project codename, secret number, "
        "and preferred policy? Recent-context check: what are the active ticket, owner, and deadline?"
    )
    plan = memory.compose_prompt(
        system_prompt=(
            "You are qfast. Use recent raw conversation and retrieved older chunks. "
            "Answer only with facts present in context."
        ),
        current_user=question,
        top_k=top_k,
        max_prompt_tokens=budget,
    )
    meta = {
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
            }
            for item in plan.retrieved
        ],
    }
    return plan.prompt, meta


def run_qfast(args, tokenizer, prompt_ids: list[int], prompt_text: str) -> dict[str, Any]:
    row: dict[str, Any] = {"memory_before": smi_memory()}
    runtime: QFastRuntime | None = None
    try:
        runtime = QFastRuntime(
            model_dir=Path(args.model_dir),
            qfast_path=args.qfast_path,
            max_seq=max(len(prompt_ids) + args.decode_tokens + args.max_seq_margin, args.max_seq_min),
            kv_cache_dtype=args.kv_cache_dtype,
        )
        session = QFastSession(runtime)

        runtime.prefill_profile_reset()
        runtime.prefill_profile_enable(True)
        start = time.perf_counter()
        session.prefill_or_reuse_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - start
        runtime.prefill_profile_enable(False)
        prefill_summary = summarize(add_names(runtime.prefill_profile_records()))
        row.update(
            {
                "prefill_ok": True,
                "prefill_seconds": prefill_seconds,
                "prefill_ms_per_token": prefill_seconds * 1000 / len(prompt_ids),
                "prefill_tokens_per_second": len(prompt_ids) / prefill_seconds if prefill_seconds > 0 else None,
                "prefill_event_ms": prefill_summary.get("measured_operator_ms"),
                "prefill_top_ops": prefill_summary.get("by_op", [])[:6],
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
        decode_summary = summarize_decode(add_names(runtime.prefill_profile_records()), len(new_ids))
        answer = tokenizer.decode(new_ids)
        row.update(
            {
                "decode_ok": True,
                "decode_tokens": len(new_ids),
                "decode_answer": answer,
                "decode_quality": evidence(answer),
                "decode_strategy": strategy,
                "fallback_triggered": bool(strategy.get("dispatch_disabled_by_threshold"))
                or bool(strategy.get("dispatch_disabled")),
                "window_triggered": bool(os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW")),
                "splitseq_hit_count": runtime.splitseq_hit_count(),
                "decode_wall_seconds": decode_seconds,
                "decode_wall_ms_per_token": decode_seconds * 1000 / len(new_ids) if new_ids else None,
                "decode_event_ms_per_token": decode_summary.get("measured_ms_per_token"),
                "decode_top_ops": decode_summary.get("by_op", [])[:6],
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
    parser = argparse.ArgumentParser(description="Sweep recent raw window for retrieval-based long context.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--budgets", type=parse_ints, default=parse_ints("6144,8192"))
    parser.add_argument("--recent-windows", type=parse_ints, default=parse_ints("1024,2048,4096,8192"))
    parser.add_argument("--turns", type=int, default=220)
    parser.add_argument("--chunk-token-target", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--max-seq-min", type=int, default=8192)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--skip-qfast", action="store_true")
    parser.add_argument("--out", default="qfast/profiles/recent_window_sweep_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    rows = []
    for budget in args.budgets:
        for window in args.recent_windows:
            prompt, plan = build_prompt(
                tokenizer,
                turns=args.turns,
                budget=budget,
                recent_window=window,
                chunk_tokens=args.chunk_token_target,
                top_k=args.top_k,
            )
            prompt_ids = encode(tokenizer, prompt)
            row: dict[str, Any] = {
                "budget": budget,
                "recent_window": window,
                "prompt_tokens": len(prompt_ids),
                "prompt_evidence": evidence(prompt),
                "retrieval_plan": plan,
                "env": {
                    "QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ": os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"),
                    "QFAST_FULL_ATTN_SPLITSEQ_TILE": os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_TILE"),
                    "QFAST_DECODE_DISPATCH_MAX_KV_LEN": os.environ.get("QFAST_DECODE_DISPATCH_MAX_KV_LEN"),
                    "QFAST_FULL_ATTN_DECODE_WINDOW": os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW"),
                },
            }
            print(f"case budget={budget} recent={window} prompt_tokens={len(prompt_ids)}", flush=True)
            if args.skip_qfast:
                row["failed"] = False
                row["qfast_skipped"] = True
            else:
                row.update(run_qfast(args, tokenizer, prompt_ids, prompt))
                if row.get("failed"):
                    print(f"  failed: {row.get('error')}", flush=True)
                else:
                    print(
                        f"  prefill_ms/tok={row.get('prefill_ms_per_token'):.3f} "
                        f"decode_ms/tok={row.get('decode_wall_ms_per_token'):.3f} "
                        f"old_prompt={row['prompt_evidence']['old']['hit_count']}/3 "
                        f"recent_prompt={row['prompt_evidence']['recent']['hit_count']}/3",
                        flush=True,
                    )
            rows.append(row)

    result = {
        "mode": "recent_window_retrieval_sweep",
        "budgets": args.budgets,
        "recent_windows": args.recent_windows,
        "turns": args.turns,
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
