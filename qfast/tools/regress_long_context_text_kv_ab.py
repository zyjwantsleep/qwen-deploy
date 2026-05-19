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

from qfast.runtime.kv_block_table import KVBlockTable
from qfast.runtime.long_context_block_index import plan_text_kv_blocks
from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.tools.profile_decode_events import summarize_decode
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qfast.tools.profile_prefill_events import add_names, summarize
from qwen35.pure.cuda_fixed_plan import LAYER_TYPES


FACTS = {
    "old_codename": "AURORA-17",
    "old_secret": "7319",
    "old_policy": "recent raw plus old retrieval",
    "recent_focus": "linear projection launch merge",
}


@dataclass(frozen=True)
class ABPrompt:
    mode: str
    target: int
    prompt: str
    prompt_ids: list[int]
    retrieval_plan: dict[str, Any] | None
    kv_state_plan: dict[str, Any] | None


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def smi_memory() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except Exception:
        return None
    total, used, free = [int(item.strip()) for item in out.split(",")]
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def memory_delta(before: dict[str, int] | None, after: dict[str, int] | None) -> dict[str, int] | None:
    if not before or not after:
        return None
    return {
        "used_mib_delta": int(after["used_mib"]) - int(before["used_mib"]),
        "free_mib_delta": int(after["free_mib"]) - int(before["free_mib"]),
    }


def chat_piece(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def user_open(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text).ids)


def full_layers() -> list[int]:
    return [i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"]


def build_transcript(turns: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [
        (
            "user",
            f"Remember old project codename {FACTS['old_codename']}, secret number {FACTS['old_secret']}, "
            f"and the preferred KV policy is {FACTS['old_policy']}.",
        ),
        (
            "assistant",
            f"Recorded old facts: {FACTS['old_codename']}, {FACTS['old_secret']}, and {FACTS['old_policy']}.",
        ),
    ]
    topics = [
        "old KV INT8 quantization candidate",
        "FP8 KV cache memory budget",
        "disk KV cache restore path",
        "MLP INT4 gate up fused decode",
        "linear attention projection launch merge",
        "full-attention splitseq tile64 routing",
    ]
    for i in range(1, turns + 1):
        topic = topics[i % len(topics)]
        rows.append(("user", f"turn {i}: analyze {topic} for qfast long-context decode stability."))
        rows.append(
            (
                "assistant",
                f"turn {i}: {topic} needs correctness checks, bucket timing, physical KV block mapping, "
                "fallback policy, and a rollback path before default enablement.",
            )
        )
    rows.append(("user", f"Recent context fact: the current optimization focus is {FACTS['recent_focus']}."))
    rows.append(("assistant", f"Confirmed recent focus is {FACTS['recent_focus']}."))
    return rows


def evidence(text: str) -> dict[str, Any]:
    lower = text.lower()
    hits = {
        "old_codename": FACTS["old_codename"].lower() in lower,
        "old_secret": FACTS["old_secret"] in lower,
        "old_policy": all(term in lower for term in ("recent", "raw", "retrieval")),
        "recent_focus": FACTS["recent_focus"] in lower,
    }
    return {"hits": hits, "hit_count": sum(1 for ok in hits.values() if ok), "total": len(hits)}


def answer_quality(answer: str) -> dict[str, Any]:
    return evidence(answer)


def raw_prompt_for_target(tokenizer, transcript: list[tuple[str, str]], target: int, question: str) -> tuple[str, list[int]]:
    head = [chat_piece("system", "You are qfast. Answer using old facts and recent context facts.")]
    fact_prefix = [chat_piece(role, text) for role, text in transcript[:2]]
    tail = [chat_piece(role, text) for role, text in transcript[2:]]
    selected = list(fact_prefix)
    prompt = "".join(head + selected + [user_open(question)])
    for item in tail:
        candidate = "".join(head + selected + [item, user_open(question)])
        if token_count(tokenizer, candidate) > target:
            break
        selected.append(item)
        prompt = candidate
    return prompt, encode(tokenizer, prompt)


def make_memory(tokenizer, transcript: list[tuple[str, str]], *, raw_recent_tokens: int, chunk_token_target: int) -> LongConversationMemory:
    memory = LongConversationMemory(
        token_counter=lambda text: token_count(tokenizer, text),
        raw_recent_tokens=raw_recent_tokens,
        chunk_token_target=chunk_token_target,
    )
    for role, text in transcript:
        memory.add_message(role, text)
    memory.archive_stable_prefix()
    return memory


def build_synthetic_kv_table(total_tokens: int, *, block_tokens: int) -> KVBlockTable:
    table = KVBlockTable(block_tokens=block_tokens)
    for layer in full_layers():
        for start in range(0, total_tokens, block_tokens):
            end = min(total_tokens, start + block_tokens)
            table.record_write(
                layer=layer,
                logical_start=start,
                logical_end=end,
                physical_start=start,
                physical_end=end,
                write_path="ab_original_session_plan",
            )
    return table


def kv_status_counts(table: KVBlockTable) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in table.entries:
        counts[entry.status] = counts.get(entry.status, 0) + 1
    return counts


def retrieval_prompt_for_target(
    tokenizer,
    transcript: list[tuple[str, str]],
    target: int,
    question: str,
    *,
    raw_recent_tokens: int,
    chunk_token_target: int,
    top_k: int,
    kv_block_tokens: int,
) -> tuple[str, list[int], dict[str, Any], dict[str, Any]]:
    memory = make_memory(
        tokenizer,
        transcript,
        raw_recent_tokens=raw_recent_tokens,
        chunk_token_target=chunk_token_target,
    )
    plan = memory.compose_prompt(
        system_prompt="You are qfast. Answer using retrieved older context and recent raw conversation.",
        current_user=question,
        top_k=top_k,
        max_prompt_tokens=target,
    )
    total_tokens = max((chunk.token_end for chunk in memory.archived_chunks), default=0) + plan.recent_tokens_est
    table = build_synthetic_kv_table(total_tokens, block_tokens=kv_block_tokens)
    kv_plan = plan_text_kv_blocks(
        chunks=memory.archived_chunks,
        retrieved=plan.retrieved,
        table=table,
        total_logical_tokens=total_tokens,
        recent_tokens=raw_recent_tokens,
    )
    retrieval_info = {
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
                "keywords": list(item.chunk.keywords[:12]),
                "key_facts": list(item.chunk.key_facts[:8]),
                "summary": item.chunk.summary,
            }
            for item in plan.retrieved
        ],
    }
    kv_info = {
        "status_counts": kv_status_counts(table),
        "decision_counts": kv_plan.decision_counts(),
        "selected_chunk_ids": list(kv_plan.selected_chunk_ids),
        "selected_decisions": [
            item.to_dict()
            for item in kv_plan.decisions
            if item.action in {"quantize_candidate", "keep_selected_raw"}
        ],
        "total_logical_tokens": total_tokens,
    }
    return plan.prompt, encode(tokenizer, plan.prompt), retrieval_info, kv_info


def build_cases(
    tokenizer,
    targets: list[int],
    *,
    turns: int,
    raw_recent_tokens: int,
    chunk_token_target: int,
    top_k: int,
    kv_block_tokens: int,
) -> list[ABPrompt]:
    transcript = build_transcript(turns)
    question = (
        "State the old project codename, old secret number, preferred KV policy, and the recent optimization focus. "
        "Answer in one concise sentence."
    )
    cases: list[ABPrompt] = []
    for target in targets:
        raw_prompt, raw_ids = raw_prompt_for_target(tokenizer, transcript, target, question)
        cases.append(ABPrompt("raw", target, raw_prompt, raw_ids, None, None))
        prompt, ids, retrieval_plan, kv_plan = retrieval_prompt_for_target(
            tokenizer,
            transcript,
            target,
            question,
            raw_recent_tokens=raw_recent_tokens,
            chunk_token_target=chunk_token_target,
            top_k=top_k,
            kv_block_tokens=kv_block_tokens,
        )
        cases.append(ABPrompt("retrieval_kv_plan", target, prompt, ids, retrieval_plan, kv_plan))
    return cases


def run_case(args, tokenizer, case: ABPrompt) -> dict[str, Any]:
    row: dict[str, Any] = {
        "mode": case.mode,
        "target": case.target,
        "prompt_tokens": len(case.prompt_ids),
        "prompt_evidence": evidence(case.prompt),
        "retrieval_plan": case.retrieval_plan,
        "kv_state_plan": case.kv_state_plan,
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
        row["memory_after_runtime_load"] = smi_memory()
        session = QFastSession(runtime)

        runtime.prefill_profile_reset()
        runtime.prefill_profile_enable(True)
        prefill_start = time.perf_counter()
        session.prefill_or_reuse_ids(case.prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start
        runtime.prefill_profile_enable(False)
        prefill_records = add_names(runtime.prefill_profile_records())
        prefill_summary = summarize(prefill_records)
        row["memory_after_prefill"] = smi_memory()
        row["runtime_kv_status_counts_after_prefill"] = kv_status_counts(runtime.kv_block_table)
        row.update(
            {
                "prefill_ok": True,
                "prefill_seconds": prefill_seconds,
                "prefill_ms_per_token": prefill_seconds * 1000 / len(case.prompt_ids),
                "prefill_event_ms": prefill_summary.get("measured_operator_ms"),
                "prefill_top_ops": prefill_summary.get("by_op", [])[:8],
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
                "quality": answer_quality(answer),
                "decode_strategy": strategy,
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
        row.update({"failed": True, "error": f"{type(exc).__name__}: {exc}", "memory_on_failure": smi_memory()})
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                pass
        row["memory_after_close"] = smi_memory()
    row["memory_load_delta"] = memory_delta(row.get("memory_before"), row.get("memory_after_runtime_load"))
    row["memory_prefill_delta"] = memory_delta(row.get("memory_after_runtime_load"), row.get("memory_after_prefill"))
    row["memory_decode_delta"] = memory_delta(row.get("memory_after_prefill"), row.get("memory_after_decode"))
    return row


def summarize_ab(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_target: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_target.setdefault(int(row["target"]), {})[str(row["mode"])] = row
    comparisons = []
    for target, pair in sorted(by_target.items()):
        raw = pair.get("raw")
        retrieval = pair.get("retrieval_kv_plan")
        if not raw or not retrieval:
            continue
        comparisons.append(
            {
                "target": target,
                "raw_failed": bool(raw.get("failed")),
                "retrieval_failed": bool(retrieval.get("failed")),
                "raw_prompt_tokens": raw.get("prompt_tokens"),
                "retrieval_prompt_tokens": retrieval.get("prompt_tokens"),
                "prompt_token_reduction": (raw.get("prompt_tokens") or 0) - (retrieval.get("prompt_tokens") or 0),
                "raw_quality_hits": raw.get("quality", {}).get("hit_count"),
                "retrieval_quality_hits": retrieval.get("quality", {}).get("hit_count"),
                "raw_decode_ms_per_token": raw.get("decode_wall_ms_per_token"),
                "retrieval_decode_ms_per_token": retrieval.get("decode_wall_ms_per_token"),
                "kv_status_counts": (retrieval.get("kv_state_plan") or {}).get("status_counts"),
                "kv_decision_counts": (retrieval.get("kv_state_plan") or {}).get("decision_counts"),
            }
        )
    return {
        "failed_rows": [
            {"target": row["target"], "mode": row["mode"], "error": row.get("error")}
            for row in rows
            if row.get("failed")
        ],
        "comparisons": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B regress raw long context vs recent raw + retrieved text + KV state plan.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--targets", type=parse_ints, default=parse_ints("12288,16384,24576"))
    parser.add_argument("--turns", type=int, default=260)
    parser.add_argument("--raw-recent-tokens", type=int, default=2048)
    parser.add_argument("--chunk-token-target", type=int, default=512)
    parser.add_argument("--kv-block-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--max-seq-margin", type=int, default=512)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--out", default="qfast/profiles/long_context_text_kv_ab_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    cases = build_cases(
        tokenizer,
        args.targets,
        turns=args.turns,
        raw_recent_tokens=args.raw_recent_tokens,
        chunk_token_target=args.chunk_token_target,
        top_k=args.top_k,
        kv_block_tokens=args.kv_block_tokens,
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
                f"quality={row.get('quality', {}).get('hit_count')}/4 "
                f"kv={((row.get('kv_state_plan') or {}).get('status_counts'))}",
                flush=True,
            )
    result = {
        "mode": "long-context-text-kv-ab-regression",
        "targets": args.targets,
        "turns": args.turns,
        "raw_recent_tokens": args.raw_recent_tokens,
        "chunk_token_target": args.chunk_token_target,
        "kv_block_tokens": args.kv_block_tokens,
        "top_k": args.top_k,
        "decode_tokens": args.decode_tokens,
        "summary": summarize_ab(rows),
        "rows": rows,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("profile_path:", out_path)
    print("failed_rows:", len(result["summary"]["failed_rows"]))
    for item in result["summary"]["comparisons"]:
        print(
            f"target={item['target']} raw_failed={item['raw_failed']} retrieval_failed={item['retrieval_failed']} "
            f"tokens={item['raw_prompt_tokens']}->{item['retrieval_prompt_tokens']} "
            f"quality={item['raw_quality_hits']}->{item['retrieval_quality_hits']} "
            f"kv={item['kv_status_counts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
