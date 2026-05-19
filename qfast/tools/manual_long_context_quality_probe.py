#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSamplerConfig, QFastSession
from qfast.tools.eval_quality import eos_ids_from_tokenizer
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qwen35.pure.cuda_fixed_plan import LAYER_TYPES


FACTS = {
    "old_codename": "ORION-73",
    "old_owner": "Mina",
    "middle_recent_window": "2048",
    "middle_default_path": "normal loop + splitseq tile64 + fused MLP + qkvz off",
    "excluded_paths": ("graph default", "qkvz v1/v2", "split projection", "split down/residual"),
    "recent_next_step": "manual long conversation quality test",
}


@dataclass(frozen=True)
class ManualQuestion:
    name: str
    kind: str
    text: str
    expected_terms: tuple[str, ...]


QUESTIONS = [
    ManualQuestion(
        "old_fact",
        "very_old_fact",
        "最开始我埋下的项目代号是什么？负责人是谁？只回答这两个事实。",
        (FACTS["old_codename"].lower(), FACTS["old_owner"].lower()),
    ),
    ManualQuestion(
        "middle_state",
        "middle_history_state",
        "前面我们决定默认 recent window 是多少 token？当前默认推理路径是什么？",
        ("2048", "normal loop", "splitseq", "tile64", "fused mlp", "qkvz off"),
    ),
    ManualQuestion(
        "recent_context",
        "recent_context",
        "刚刚我说下一步先做什么？",
        ("manual", "quality", "test"),
    ),
    ManualQuestion(
        "multi_fact_combo",
        "multi_fact_combo",
        "把当前默认策略和暂时排除的实验路径一起总结一下。",
        ("normal loop", "splitseq", "tile64", "fused mlp", "qkvz", "graph", "split projection"),
    ),
]


def chat_piece(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def user_open(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def repair_mojibake(text: str) -> str:
    try:
        repaired = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        return text
    return repaired if repaired.count("�") <= text.count("�") else text


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text).ids)


def full_layers() -> list[int]:
    return [i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"]


def build_transcript(turns: int) -> list[tuple[str, str]]:
    rows = [
        (
            "user",
            f"请记住一个很早的事实：项目代号是 {FACTS['old_codename']}，负责人是 {FACTS['old_owner']}。"
            "这个事实后面会用于长上下文回忆测试。",
        ),
        (
            "assistant",
            f"已记录：项目代号 {FACTS['old_codename']}，负责人 {FACTS['old_owner']}。",
        ),
    ]
    topics = [
        "MLP INT4 gate/up fused decode",
        "linear attention projection single launch",
        "KV block table logical-to-physical mapping",
        "old KV INT8 quantization candidate",
        "retrieval text chunk index",
        "prefill 2191 boundary",
    ]
    midpoint = max(4, turns // 2)
    for i in range(1, turns + 1):
        topic = topics[i % len(topics)]
        if i == midpoint:
            rows.append(
                (
                    "user",
                    f"中段决策：默认 recent window 固定为 {FACTS['middle_recent_window']} tokens；"
                    f"当前默认推理路径保持 {FACTS['middle_default_path']}。",
                )
            )
            rows.append(
                (
                    "assistant",
                    "确认中段决策：recent window 是 2048 tokens，默认路径保持 normal loop、splitseq tile64、"
                    "fused MLP，并且 qkvz 默认关闭。",
                )
            )
            rows.append(
                (
                    "user",
                    "同时记住：暂时不要默认启用 graph default、qkvz v1/v2、split projection、split down/residual。",
                )
            )
            rows.append(("assistant", "已记录这些实验路径暂时不默认启用。"))
        rows.append(("user", f"turn {i}: 继续讨论 {topic}，关注 qfast 长上下文、稳定性和显存预算。"))
        rows.append(
            (
                "assistant",
                f"turn {i}: {topic} 需要通过 profiling-only 或 env-gated 验证，记录 correctness、速度和回滚路径。",
            )
        )
    rows.append(("user", f"最近几轮上下文：下一步先做 {FACTS['recent_next_step']}，不要急着改 attention 或 CUDA。"))
    rows.append(("assistant", "收到，下一步先做手动长对话质量测试，并记录证据是否进入 prompt。"))
    return rows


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


def build_kv_table(total_tokens: int, *, block_tokens: int) -> KVBlockTable:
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
                write_path="manual_quality_plan",
            )
    return table


def evidence_hits(text: str, expected_terms: tuple[str, ...]) -> dict[str, Any]:
    lower = repair_mojibake(text).lower()
    hits = {term: (term in lower) for term in expected_terms}
    return {"hits": hits, "hit_count": sum(1 for ok in hits.values() if ok), "total": len(hits)}


def build_prompt_and_plan(tokenizer, transcript, question: ManualQuestion, args) -> tuple[str, dict[str, Any]]:
    memory = make_memory(tokenizer, transcript, recent_tokens=args.recent_tokens, chunk_tokens=args.chunk_tokens)
    plan = memory.compose_prompt(
        system_prompt=(
            "你是 qfast 长上下文质量测试助手。回答时只依据 retrieved older context 和 recent raw conversation，"
            "不要编造；如果证据不足就说证据不足。"
        ),
        current_user=question.text,
        top_k=args.top_k,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    total_tokens = max((chunk.token_end for chunk in memory.archived_chunks), default=0) + plan.recent_tokens_est
    table = build_kv_table(total_tokens, block_tokens=args.kv_block_tokens)
    kv_plan = plan_text_kv_blocks(
        chunks=memory.archived_chunks,
        retrieved=plan.retrieved,
        table=table,
        total_logical_tokens=total_tokens,
        recent_tokens=args.recent_tokens,
    )
    info = {
        "prompt_tokens_est": plan.prompt_tokens_est,
        "recent_tokens_est": plan.recent_tokens_est,
        "retrieved_tokens_est": plan.retrieved_tokens_est,
        "summary_tokens_est": plan.summary_tokens_est,
        "archived_chunk_count": plan.archived_chunk_count,
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
                "token_start": item.chunk.token_start,
                "token_end": item.chunk.token_end,
                "keywords": list(item.chunk.keywords[:12]),
                "key_facts": list(item.chunk.key_facts[:8]),
                "summary": item.chunk.summary,
            }
            for item in plan.retrieved
        ],
        "kv_state_plan": kv_plan.to_dict(),
        "kv_status_counts": table.to_dict()["entries"] and {
            status: sum(1 for entry in table.entries if entry.status == status)
            for status in sorted({entry.status for entry in table.entries})
        },
    }
    return plan.prompt, info


def run_question(tokenizer, transcript, question: ManualQuestion, args) -> dict[str, Any]:
    prompt, plan_info = build_prompt_and_plan(tokenizer, transcript, question, args)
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
        cap = session.remaining_tokens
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
        }
    except Exception as exc:
        return {
            "name": question.name,
            "kind": question.kind,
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
    parser = argparse.ArgumentParser(description="Manual long-conversation quality probe for retrieval + KV state planning.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--turns", type=int, default=180)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--kv-block-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-prompt-tokens", type=int, default=6144)
    parser.add_argument("--max-seq", type=int, default=8192)
    parser.add_argument("--reserve-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-k-sample", type=int, default=30)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=20260519)
    parser.add_argument("--out", default="qfast/profiles/manual_long_context_quality_probe_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    transcript = build_transcript(args.turns)
    rows = []
    for question in QUESTIONS:
        print(f"question={question.name} kind={question.kind}", flush=True)
        row = run_question(tokenizer, transcript, question, args)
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
            print("  answer:", row["answer"].replace("\n", " ")[:240], flush=True)
    result = {
        "mode": "manual-long-context-quality-probe",
        "turns": args.turns,
        "recent_tokens": args.recent_tokens,
        "chunk_tokens": args.chunk_tokens,
        "kv_block_tokens": args.kv_block_tokens,
        "top_k": args.top_k,
        "max_prompt_tokens": args.max_prompt_tokens,
        "rows": rows,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("profile_path:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
