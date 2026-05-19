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

from qfast.runtime.old_kv_int8 import attention_output, pack_int8_symmetric, tensor_error, unpack_int8_symmetric
from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.runtime.real_kv_dump import chunk_ranges_for_tokens, dump_full_attn_cache_entry
from qfast.tools.profile_prefill_chunks import load_tokenizer
from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, LAYER_TYPES


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def select_full_layers(count: int = 4) -> list[int]:
    layers = [i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention"]
    return layers if count <= 0 else layers[:count]


def make_prompt(tokenizer, tokens: int) -> tuple[str, list[int]]:
    base = (
        "This prompt establishes real qfast KV behavior for long-session validation. "
        "It deliberately repeats long-context details, KV cache policy, retrieval, and budget notes.\n"
    )
    text = base
    while len(tokenizer.encode(text).ids) < tokens:
        text += base
    ids = list(tokenizer.encode(text).ids)[:tokens]
    return tokenizer.decode(ids), ids


def fill_session(session: QFastSession, prompt_ids: list[int], *, mode: str) -> str:
    if mode == "chunked":
        session.prefill_ids(prompt_ids)
        return "chunked"
    if mode == "token":
        for token_id in prompt_ids:
            session.append_token(int(token_id))
        session.sync_cpp_tokens()
        return "token"
    if mode != "auto":
        raise ValueError(f"unknown fill mode: {mode}")
    try:
        session.prefill_ids(prompt_ids)
        return "chunked"
    except Exception:
        session.reset()
        for token_id in prompt_ids:
            session.append_token(int(token_id))
        session.sync_cpp_tokens()
        return "token"


def build_probe_query(tokenizer, text: str) -> np.ndarray:
    ids = tokenizer.encode(text).ids
    if not ids:
        ids = [1]
    heads = FULL_NUM_HEADS
    head_dim = FULL_HEAD_DIM
    arr = np.zeros((heads, head_dim), dtype=np.float32)
    for h in range(heads):
        for d in range(head_dim):
            arr[h, d] = float(((ids[(h + d) % len(ids)] % 97) - 48) / 48.0)
    return arr


def sample_ranges(start: int, end: int, block_tokens: int, *, samples: int = 3) -> list[tuple[int, int]]:
    if end <= start:
        return []
    block_spans = chunk_ranges_for_tokens(end - start, block_tokens)
    block_spans = [(s + start, e + start) for s, e in block_spans]
    if len(block_spans) <= samples:
        return block_spans
    picks = [block_spans[0]]
    if samples >= 3:
        picks.append(block_spans[len(block_spans) // 2])
    if samples >= 2:
        picks.append(block_spans[-1])
    if samples > 3:
        step = max(1, len(block_spans) // samples)
        picks = [block_spans[min(i * step, len(block_spans) - 1)] for i in range(samples)]
    unique: list[tuple[int, int]] = []
    seen = set()
    for span in picks:
        if span not in seen:
            unique.append(span)
            seen.add(span)
    return unique


def select_tokens_for_blocks(
    total_tokens: int,
    block_tokens: int,
    recent_tokens: int,
    selected_old_tokens: int,
    *,
    selected_chunks: list[dict[str, Any]] | None = None,
    samples_per_region: int = 3,
) -> dict[str, list[tuple[int, int]]]:
    recent_start = max(0, total_tokens - recent_tokens)
    recent_ranges = sample_ranges(recent_start, total_tokens, block_tokens, samples=samples_per_region)
    if selected_chunks:
        selected_old_ranges = []
        for item in selected_chunks:
            start = int(item.get("token_start", 0))
            end = int(item.get("token_end", 0))
            selected_old_ranges.extend(sample_ranges(start, end, block_tokens, samples=1))
    else:
        selected_old_end = min(recent_start, selected_old_tokens)
        selected_old_ranges = sample_ranges(0, selected_old_end, block_tokens, samples=samples_per_region)
    unrelated_old_ranges = sample_ranges(
        min(selected_old_tokens, recent_start),
        recent_start,
        block_tokens,
        samples=samples_per_region,
    )
    return {
        "recent": recent_ranges,
        "selected_old": selected_old_ranges,
        "unrelated_old": unrelated_old_ranges,
    }


def selected_table_ids_for_chunks(runtime: QFastRuntime, selected_chunks: list[dict[str, Any]] | None) -> list[int]:
    if not selected_chunks:
        return []
    selected: set[int] = set()
    for item in selected_chunks:
        start = int(item.get("token_start", 0))
        end = int(item.get("token_end", 0))
        for entry in runtime.kv_block_table.entries_for_logical_range(start, end):
            selected.add(entry.block_id)
    return sorted(selected)


def sample_entries(entries, *, samples: int) -> list[Any]:
    rows = list(entries)
    if len(rows) <= samples:
        return rows
    picks = [rows[0]]
    if samples >= 3:
        picks.append(rows[len(rows) // 2])
    if samples >= 2:
        picks.append(rows[-1])
    if samples > 3:
        step = max(1, len(rows) // samples)
        picks = [rows[min(i * step, len(rows) - 1)] for i in range(samples)]
    unique = []
    seen = set()
    for item in picks:
        if item.block_id in seen:
            continue
        unique.append(item)
        seen.add(item.block_id)
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile real qfast full-attn KV INT8 error on actual runtime dumps.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--decode-tokens", type=int, default=8)
    parser.add_argument("--layers", type=parse_ints, default=parse_ints("3,7,11,15"))
    parser.add_argument("--dump-block-tokens", type=int, default=512)
    parser.add_argument("--recent-tokens", type=int, default=2048)
    parser.add_argument("--selected-old-tokens", type=int, default=4096)
    parser.add_argument("--selected-chunks-json", default=None)
    parser.add_argument("--samples-per-region", type=int, default=3)
    parser.add_argument("--fill-mode", choices=["auto", "chunked", "token"], default="auto")
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--out", default="qfast/profiles/real_old_kv_int8_profile_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    prompt_text, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    runtime = QFastRuntime(model_dir=Path(args.model_dir), qfast_path=args.qfast_path, max_seq=args.prompt_tokens + args.decode_tokens + args.max_seq_margin)
    session = QFastSession(runtime)
    try:
        fill_used = fill_session(session, prompt_ids, mode=args.fill_mode)
        session.generate_argmax_fast(args.decode_tokens, use_graph=False)
        total_tokens = session.seq_len
        selected_chunks = None
        if args.selected_chunks_json:
            data = json.loads((ROOT / args.selected_chunks_json).read_text(encoding="utf-8"))
            selected_chunks = list(data.get("selected_chunks", data.get("retrieved", [])))
        selected_ids = selected_table_ids_for_chunks(runtime, selected_chunks)
        if not selected_ids:
            selected_ids = [
                entry.block_id
                for entry in runtime.kv_block_table.entries_for_logical_range(0, min(total_tokens, args.selected_old_tokens))
            ]
        runtime.kv_block_table.relabel(
            total_logical_tokens=total_tokens,
            recent_tokens=args.recent_tokens,
            selected_block_ids=selected_ids,
        )
        rows = []
        layers = select_full_layers(0) if args.layers == [0] else args.layers
        for layer in layers:
            for label in ("recent_raw", "selected_old", "unrelated_old"):
                entries = [
                    entry
                    for entry in runtime.kv_block_table.entries_for_status(label)
                    if entry.layer == layer and entry.physical_tokens > 0
                ]
                for entry in sample_entries(entries, samples=args.samples_per_region):
                    dump = dump_full_attn_cache_entry(runtime, entry)
                    q = build_probe_query(
                        tokenizer,
                        f"layer {layer} {label} logical {entry.logical_start}-{entry.logical_end} "
                        f"physical {entry.physical_start}-{entry.physical_end} {prompt_text[:64]}",
                    )
                    k_packed = pack_int8_symmetric(dump.cache_keys)
                    v_packed = pack_int8_symmetric(dump.cache_values)
                    k_restored = unpack_int8_symmetric(k_packed)
                    v_restored = unpack_int8_symmetric(v_packed)
                    out_ref = attention_output(q, dump.cache_keys, dump.cache_values)
                    out_int8 = attention_output(q, k_restored, v_restored)
                    bf16_bytes = 2 * dump.token_count * dump.heads * dump.head_dim * 2
                    k_abs_max = float(np.max(np.abs(dump.cache_keys)))
                    v_abs_max = float(np.max(np.abs(dump.cache_values)))
                    rows.append(
                        {
                            "layer": layer,
                            "label": label,
                            "block_id": entry.block_id,
                            "logical_start": entry.logical_start,
                            "logical_end": entry.logical_end,
                            "physical_start": entry.physical_start,
                            "physical_end": entry.physical_end,
                            "write_path": entry.write_path,
                            "linear": entry.linear,
                            "token_count": dump.token_count,
                            "valid_nonzero": bool(k_abs_max > 0.0 or v_abs_max > 0.0),
                            "k_abs_max": k_abs_max,
                            "v_abs_max": v_abs_max,
                            "k_error": tensor_error(dump.cache_keys, k_restored),
                            "v_error": tensor_error(dump.cache_values, v_restored),
                            "attention_error": tensor_error(out_ref, out_int8),
                            "int8_bytes": k_packed.bytes + v_packed.bytes,
                            "bf16_bytes": bf16_bytes,
                            "ratio": (k_packed.bytes + v_packed.bytes) / bf16_bytes,
                        }
                    )
    finally:
        runtime.close()

    result = {
        "mode": "real-old-kv-int8-profile",
        "prompt_tokens": len(prompt_ids),
        "decode_tokens": args.decode_tokens,
        "seq_len_after_decode": total_tokens,
        "layers": args.layers,
        "recent_tokens": args.recent_tokens,
        "selected_old_tokens": args.selected_old_tokens,
        "dump_block_tokens": args.dump_block_tokens,
        "selected_chunks_json": args.selected_chunks_json,
        "fill_mode": args.fill_mode,
        "fill_used": fill_used,
        "kv_block_table": runtime.kv_block_table.to_dict(),
        "rows": rows,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("layer\tlabel\ttokens\tk_mean\tv_mean\tattn_mean\tattn_cos\tratio")
    for row in rows:
        print(
            f"{row['layer']}\t{row['label']}\t{row['token_count']}\t"
            f"{row['k_error']['mean_abs']:.6f}\t{row['v_error']['mean_abs']:.6f}\t"
            f"{row['attention_error']['mean_abs']:.6f}\t{row['attention_error']['cosine']:.8f}\t"
            f"{row['ratio']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
