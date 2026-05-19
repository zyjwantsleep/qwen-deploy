#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.long_context_block_index import plan_text_kv_blocks
from qfast.runtime.old_kv_int8 import attention_output, pack_int8_symmetric, tensor_error, unpack_int8_symmetric
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.runtime.real_kv_dump import dump_full_attn_cache_entry
from qfast.tools.manual_long_context_quality_probe import build_transcript
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qfast.tools.profile_structured_old_kv_quant import (
    build_matching_kv_table,
    build_probe_query,
    make_memory,
    make_real_prompt_ids,
)


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def sample_entries(entries, *, limit: int):
    rows = list(entries)
    if len(rows) <= limit:
        return rows
    picks = []
    step = max(1, len(rows) // limit)
    for i in range(limit):
        picks.append(rows[min(i * step, len(rows) - 1)])
    out = []
    seen = set()
    for item in picks:
        if item.block_id in seen:
            continue
        out.append(item)
        seen.add(item.block_id)
    return out


def concat_dumps(runtime: QFastRuntime, entries) -> tuple[np.ndarray, np.ndarray, list[dict[str, int]]]:
    keys = []
    values = []
    ranges = []
    for entry in entries:
        dump = dump_full_attn_cache_entry(runtime, entry)
        keys.append(dump.cache_keys)
        values.append(dump.cache_values)
        ranges.append(
            {
                "block_id": entry.block_id,
                "layer": entry.layer,
                "logical_start": entry.logical_start,
                "logical_end": entry.logical_end,
                "physical_start": entry.physical_start,
                "physical_end": entry.physical_end,
                "tokens": dump.token_count,
            }
        )
    if not keys:
        raise RuntimeError("no KV entries to concatenate")
    return np.concatenate(keys, axis=0), np.concatenate(values, axis=0), ranges


def timed(fn, *, repeat: int = 5):
    durations = []
    result = None
    for _ in range(max(1, repeat)):
        start = time.perf_counter()
        result = fn()
        durations.append(time.perf_counter() - start)
    return result, {
        "repeat": int(repeat),
        "mean_ms": float(np.mean(durations) * 1000.0),
        "min_ms": float(np.min(durations) * 1000.0),
        "max_ms": float(np.max(durations) * 1000.0),
    }


def run_layer_case(runtime: QFastRuntime, tokenizer, *, table, layer: int, old_limit: int, recent_limit: int, repeat: int):
    old_entries = [
        entry
        for entry in table.entries
        if entry.layer == layer and entry.status in {"quantized_candidate", "selected_old"} and entry.valid
    ]
    recent_entries = [entry for entry in table.entries if entry.layer == layer and entry.status == "recent_raw" and entry.valid]
    old_entries = sample_entries(old_entries, limit=old_limit)
    recent_entries = sample_entries(recent_entries, limit=recent_limit)
    if not old_entries or not recent_entries:
        return {"layer": layer, "skipped": True, "reason": "missing old or recent entries"}

    old_k, old_v, old_ranges = concat_dumps(runtime, old_entries)
    recent_k, recent_v, recent_ranges = concat_dumps(runtime, recent_entries)
    q = build_probe_query(tokenizer, f"selected old scratch attention layer {layer}")

    raw_k = np.concatenate([old_k, recent_k], axis=0)
    raw_v = np.concatenate([old_v, recent_v], axis=0)
    recent_out, recent_attention_time = timed(lambda: attention_output(q, recent_k, recent_v), repeat=repeat)
    raw_out, raw_attention_time = timed(lambda: attention_output(q, raw_k, raw_v), repeat=repeat)

    def pack_unpack_concat():
        k_pack = pack_int8_symmetric(old_k)
        v_pack = pack_int8_symmetric(old_v)
        restored_old_k = unpack_int8_symmetric(k_pack)
        restored_old_v = unpack_int8_symmetric(v_pack)
        scratch_k = np.concatenate([restored_old_k, recent_k], axis=0)
        scratch_v = np.concatenate([restored_old_v, recent_v], axis=0)
        return k_pack, v_pack, scratch_k, scratch_v

    (k_pack, v_pack, scratch_k, scratch_v), gather_time = timed(pack_unpack_concat, repeat=repeat)
    scratch_out, scratch_attention_time = timed(lambda: attention_output(q, scratch_k, scratch_v), repeat=repeat)
    bf16_old_bytes = 2 * old_k.size * 2
    int8_old_bytes = k_pack.bytes + v_pack.bytes
    recent_bf16_bytes = 2 * recent_k.size * 2
    return {
        "layer": layer,
        "skipped": False,
        "old_tokens": int(old_k.shape[0]),
        "recent_tokens": int(recent_k.shape[0]),
        "scratch_tokens": int(scratch_k.shape[0]),
        "old_ranges": old_ranges,
        "recent_ranges": recent_ranges,
        "memory": {
            "old_bf16_bytes": int(bf16_old_bytes),
            "old_int8_bytes": int(int8_old_bytes),
            "old_int8_ratio_vs_bf16": float(int8_old_bytes / bf16_old_bytes) if bf16_old_bytes else None,
            "recent_bf16_bytes": int(recent_bf16_bytes),
            "scratch_contiguous_bf16_bytes": int(2 * scratch_k.size * 2),
        },
        "timing_ms": {
            "recent_attention": recent_attention_time,
            "raw_selected_recent_attention": raw_attention_time,
            "int8_pack_unpack_concat": gather_time,
            "int8_scratch_attention": scratch_attention_time,
        },
        "errors": {
            "recent_only_vs_raw_selected_recent": tensor_error(raw_out, recent_out),
            "int8_scratch_vs_raw_selected_recent": tensor_error(raw_out, scratch_out),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Scratch-gather selected old KV INT8 + recent BF16 attention prototype.")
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
    parser.add_argument("--old-blocks-per-layer", type=int, default=2)
    parser.add_argument("--recent-blocks-per-layer", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", default="qfast/profiles/selected_old_kv_scratch_attention_latest.json")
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
        layer_rows = [
            run_layer_case(
                runtime,
                tokenizer,
                table=table,
                layer=layer,
                old_limit=args.old_blocks_per_layer,
                recent_limit=args.recent_blocks_per_layer,
                repeat=args.repeat,
            )
            for layer in args.layers
        ]
    finally:
        runtime.close()

    valid_rows = [row for row in layer_rows if not row.get("skipped")]
    result = {
        "mode": "selected-old-kv-scratch-attention-prototype",
        "prompt_tokens": len(prompt_ids),
        "seq_len_after_decode": total_tokens,
        "turns": args.turns,
        "query": args.query,
        "recent_tokens": args.recent_tokens,
        "kv_block_tokens": args.kv_block_tokens,
        "old_blocks_per_layer": args.old_blocks_per_layer,
        "recent_blocks_per_layer": args.recent_blocks_per_layer,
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
        "plan": plan.to_dict(),
        "kv_status_counts": {
            status: sum(1 for entry in table.entries if entry.status == status)
            for status in sorted({entry.status for entry in table.entries})
        },
        "summary": {
            "max_int8_scratch_mean_abs": max(
                (row["errors"]["int8_scratch_vs_raw_selected_recent"]["mean_abs"] for row in valid_rows),
                default=None,
            ),
            "min_int8_scratch_cosine": min(
                (row["errors"]["int8_scratch_vs_raw_selected_recent"]["cosine"] for row in valid_rows),
                default=None,
            ),
            "max_recent_only_mean_abs": max(
                (row["errors"]["recent_only_vs_raw_selected_recent"]["mean_abs"] for row in valid_rows),
                default=None,
            ),
            "mean_old_int8_ratio_vs_bf16": float(
                np.mean([row["memory"]["old_int8_ratio_vs_bf16"] for row in valid_rows])
            )
            if valid_rows
            else None,
        },
        "layers": layer_rows,
        "notes": [
            "This is an offline scratch-gather attention prototype.",
            "It does not change qfast default attention or CUDA kernels.",
            "Quality is not directly measured here because the runtime cannot yet read discontiguous selected old KV blocks.",
        ],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("mode:", result["mode"])
    print("profile_path:", out)
    print("status_counts:", result["kv_status_counts"])
    print("summary:", result["summary"])
    for row in layer_rows:
        if row.get("skipped"):
            print(f"layer={row['layer']} skipped {row['reason']}")
            continue
        print(
            f"layer={row['layer']}\told={row['old_tokens']}\trecent={row['recent_tokens']}\t"
            f"recent_delta={row['errors']['recent_only_vs_raw_selected_recent']['mean_abs']:.6f}\t"
            f"int8_delta={row['errors']['int8_scratch_vs_raw_selected_recent']['mean_abs']:.6f}\t"
            f"int8_cos={row['errors']['int8_scratch_vs_raw_selected_recent']['cosine']:.8f}\t"
            f"gather_ms={row['timing_ms']['int8_pack_unpack_concat']['mean_ms']:.4f}\t"
            f"scratch_attn_ms={row['timing_ms']['int8_scratch_attention']['mean_ms']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
