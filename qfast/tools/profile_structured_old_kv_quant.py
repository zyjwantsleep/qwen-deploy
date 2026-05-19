#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.kv_block_table import KVBlockTable
from qfast.runtime.long_context_block_index import plan_text_kv_blocks
from qfast.runtime.long_context_retrieval import LongConversationMemory
from qfast.runtime.old_kv_int8 import (
    attention_output,
    pack_fp8_e4m3,
    pack_int8_symmetric,
    tensor_error,
    unpack_fp8_e4m3,
    unpack_int8_symmetric,
)
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.runtime.real_kv_dump import dump_full_attn_cache_entry
from qfast.tools.manual_long_context_quality_probe import build_transcript
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, LAYER_TYPES


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def full_layers() -> list[int]:
    return [i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"]


def token_counter(tokenizer):
    def count(text: str) -> int:
        return len(tokenizer.encode(text).ids)

    return count


def make_memory(tokenizer, *, turns: int, recent_tokens: int, chunk_tokens: int) -> LongConversationMemory:
    memory = LongConversationMemory(
        token_counter=token_counter(tokenizer),
        raw_recent_tokens=recent_tokens,
        chunk_token_target=chunk_tokens,
    )
    for role, text in build_transcript(turns):
        memory.add_message(role, text)
    memory.archive_stable_prefix()
    return memory


def build_probe_query(tokenizer, seed_text: str) -> np.ndarray:
    ids = tokenizer.encode(seed_text).ids or [1]
    arr = np.zeros((FULL_NUM_HEADS, FULL_HEAD_DIM), dtype=np.float32)
    for h in range(FULL_NUM_HEADS):
        for d in range(FULL_HEAD_DIM):
            arr[h, d] = float(((ids[(h * 17 + d) % len(ids)] % 97) - 48) / 48.0)
    return arr


def make_real_prompt_ids(tokenizer, total_tokens: int) -> list[int]:
    base = (
        "qfast structured old KV quantization validation. "
        "The prompt repeats decisions about normal loop, splitseq tile64, fused MLP, qkvz off, "
        "graph excluded, old KV INT8, FP8, retrieved chunks, and KV block state planning.\n"
    )
    text = base
    while len(tokenizer.encode(text).ids) < total_tokens:
        text += base
    return list(tokenizer.encode(text).ids)[:total_tokens]


def build_matching_kv_table(runtime: QFastRuntime, *, total_tokens: int, block_tokens: int) -> KVBlockTable:
    table = KVBlockTable(block_tokens=block_tokens)
    runtime_entries = [entry for entry in runtime.kv_block_table.entries if entry.valid]
    if runtime_entries:
        for entry in runtime_entries:
            table.record_write(
                layer=entry.layer,
                logical_start=entry.logical_start,
                logical_end=entry.logical_end,
                physical_start=entry.physical_start,
                physical_end=entry.physical_end,
                write_path=entry.write_path,
                valid=entry.valid,
                status=entry.status,
            )
        return table
    for layer in full_layers():
        for start in range(0, total_tokens, block_tokens):
            end = min(total_tokens, start + block_tokens)
            table.record_write(
                layer=layer,
                logical_start=start,
                logical_end=end,
                physical_start=start,
                physical_end=end,
                write_path="assumed_linear_prefill",
            )
    return table


def sample_entries(entries, *, samples: int):
    rows = list(entries)
    if len(rows) <= samples:
        return rows
    picks = [rows[0]]
    if samples >= 3:
        picks.append(rows[len(rows) // 2])
    if samples >= 2:
        picks.append(rows[-1])
    out = []
    seen = set()
    for item in picks:
        if item.block_id in seen:
            continue
        out.append(item)
        seen.add(item.block_id)
    return out


def quant_errors(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> dict[str, Any]:
    out_ref = attention_output(q, k, v)
    k_i8 = pack_int8_symmetric(k)
    v_i8 = pack_int8_symmetric(v)
    k_i8_restore = unpack_int8_symmetric(k_i8)
    v_i8_restore = unpack_int8_symmetric(v_i8)
    out_i8 = attention_output(q, k_i8_restore, v_i8_restore)

    k_fp8 = pack_fp8_e4m3(k)
    v_fp8 = pack_fp8_e4m3(v)
    k_fp8_restore = unpack_fp8_e4m3(k_fp8)
    v_fp8_restore = unpack_fp8_e4m3(v_fp8)
    out_fp8 = attention_output(q, k_fp8_restore, v_fp8_restore)
    bf16_bytes = 2 * int(k.shape[0]) * int(k.shape[1]) * int(k.shape[2]) * 2
    return {
        "int8": {
            "k_error": tensor_error(k, k_i8_restore),
            "v_error": tensor_error(v, v_i8_restore),
            "attention_error": tensor_error(out_ref, out_i8),
            "bytes": k_i8.bytes + v_i8.bytes,
            "ratio_vs_bf16": (k_i8.bytes + v_i8.bytes) / bf16_bytes,
        },
        "fp8": {
            "k_error": tensor_error(k, k_fp8_restore),
            "v_error": tensor_error(v, v_fp8_restore),
            "attention_error": tensor_error(out_ref, out_fp8),
            "bytes": k_fp8.bytes + v_fp8.bytes,
            "ratio_vs_bf16": (k_fp8.bytes + v_fp8.bytes) / bf16_bytes,
        },
        "bf16_bytes": bf16_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline structured-facts-selected old KV INT8/FP8 error profile.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--turns", type=int, default=120)
    parser.add_argument("--query", default="What is the default path, qkvz setting, and excluded graph or split projection policy?")
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--kv-block-tokens", type=int, default=512)
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--decode-tokens", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--layers", type=parse_ints, default=parse_ints("3,7,11,15"))
    parser.add_argument("--samples-per-status", type=int, default=2)
    parser.add_argument("--out", default="qfast/profiles/structured_old_kv_quant_profile_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    memory = make_memory(tokenizer, turns=args.turns, recent_tokens=args.recent_tokens, chunk_tokens=args.chunk_tokens)
    retrieved = memory.retrieve(args.query, top_k=args.top_k)
    prompt_ids = make_real_prompt_ids(tokenizer, args.prompt_tokens)
    runtime = QFastRuntime(
        model_dir=Path(args.model_dir),
        qfast_path=args.qfast_path,
        max_seq=args.prompt_tokens + args.decode_tokens + 128,
    )
    session = QFastSession(runtime)
    try:
        session.prefill_ids(prompt_ids)
        if args.decode_tokens > 0:
            session.generate_argmax_fast(args.decode_tokens, use_graph=False)
        total_tokens = session.seq_len
        table = build_matching_kv_table(runtime, total_tokens=total_tokens, block_tokens=args.kv_block_tokens)
        plan = plan_text_kv_blocks(
            chunks=memory.archived_chunks,
            retrieved=retrieved,
            table=table,
            total_logical_tokens=total_tokens,
            recent_tokens=args.recent_tokens,
        )
        rows = []
        for status in ("quantized_candidate", "selected_old", "recent_raw", "spilled"):
            entries = [entry for entry in table.entries if entry.status == status and entry.valid and entry.layer in args.layers]
            for entry in sample_entries(entries, samples=args.samples_per_status):
                if status in {"recent_raw", "spilled"} and len([r for r in rows if r["status"] == status]) >= args.samples_per_status:
                    continue
                dump = dump_full_attn_cache_entry(runtime, entry)
                q = build_probe_query(tokenizer, f"{status} {entry.layer} {entry.logical_start}-{entry.logical_end}")
                errors = quant_errors(q, dump.cache_keys, dump.cache_values)
                rows.append(
                    {
                        "status": status,
                        "block_id": entry.block_id,
                        "layer": entry.layer,
                        "logical_start": entry.logical_start,
                        "logical_end": entry.logical_end,
                        "physical_start": entry.physical_start,
                        "physical_end": entry.physical_end,
                        "token_count": dump.token_count,
                        "write_path": entry.write_path,
                        **errors,
                    }
                )
    finally:
        runtime.close()

    result = {
        "mode": "structured-old-kv-quant-profile",
        "prompt_tokens": len(prompt_ids),
        "seq_len_after_decode": total_tokens,
        "turns": args.turns,
        "query": args.query,
        "recent_tokens": args.recent_tokens,
        "chunk_tokens": args.chunk_tokens,
        "kv_block_tokens": args.kv_block_tokens,
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
                "token_start": item.chunk.token_start,
                "token_end": item.chunk.token_end,
                "structured_facts": {key: list(value) for key, value in item.chunk.structured_facts.items()},
                "summary": item.chunk.summary,
            }
            for item in retrieved
        ],
        "plan": plan.to_dict(),
        "kv_status_counts": {
            status: sum(1 for entry in table.entries if entry.status == status)
            for status in sorted({entry.status for entry in table.entries})
        },
        "rows": rows,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("mode:", result["mode"])
    print("profile_path:", out)
    print("status_counts:", result["kv_status_counts"])
    print("rows:", len(rows))
    for row in rows:
        print(
            f"{row['status']}\tlayer={row['layer']}\tlogical={row['logical_start']}-{row['logical_end']}\t"
            f"int8_mean={row['int8']['attention_error']['mean_abs']:.6f}\t"
            f"fp8_mean={row['fp8']['attention_error']['mean_abs']:.6f}\t"
            f"int8_cos={row['int8']['attention_error']['cosine']:.8f}\t"
            f"fp8_cos={row['fp8']['attention_error']['cosine']:.8f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
