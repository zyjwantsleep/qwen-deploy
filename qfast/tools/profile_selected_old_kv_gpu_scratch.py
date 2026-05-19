#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import os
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


class DeviceBuffer:
    def __init__(self, lib, host_array: np.ndarray | None = None, *, bytes_count: int | None = None):
        self.lib = lib
        if host_array is not None:
            self.host_array = np.ascontiguousarray(host_array)
            nbytes = int(self.host_array.nbytes)
        elif bytes_count is not None:
            self.host_array = None
            nbytes = int(bytes_count)
        else:
            raise ValueError("host_array or bytes_count is required")
        if nbytes <= 0:
            raise ValueError("empty device allocation")
        self.ptr = lib.qfast_cuda_malloc_bytes(nbytes)
        if not self.ptr:
            raise RuntimeError(f"cuda malloc failed for {nbytes} bytes")
        self.nbytes = nbytes
        if host_array is not None:
            code = lib.qfast_cuda_copy_host_to_device(
                self.ptr,
                self.host_array.ctypes.data_as(ctypes.c_void_p),
                self.nbytes,
            )
            if code != 0:
                self.close()
                raise RuntimeError(f"host to device copy failed: {code}")

    def copy_to_host(self, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        expected = int(out.nbytes)
        if expected != self.nbytes:
            raise ValueError(f"host output expects {expected} bytes, device buffer has {self.nbytes}")
        code = self.lib.qfast_cuda_copy_device_to_host(
            out.ctypes.data_as(ctypes.c_void_p),
            self.ptr,
            self.nbytes,
        )
        if code != 0:
            raise RuntimeError(f"device to host copy failed: {code}")
        return out

    def close(self) -> None:
        ptr = getattr(self, "ptr", None)
        if ptr:
            self.lib.qfast_cuda_free(ptr)
            self.ptr = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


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


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(x, dtype=np.float32)
    return (data.view(np.uint32) >> 16).astype(np.uint16)


def bf16_bits_to_f32(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32).copy()


def timed(fn, *, repeat: int = 5) -> tuple[Any, dict[str, float | int]]:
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


def run_gpu_gather(runtime: QFastRuntime, old_k: np.ndarray, old_v: np.ndarray, recent_k: np.ndarray, recent_v: np.ndarray, *, kernel_repeat: int, outer_repeat: int):
    k_pack = pack_int8_symmetric(old_k)
    v_pack = pack_int8_symmetric(old_v)
    recent_k_bf16 = f32_to_bf16_bits(recent_k)
    recent_v_bf16 = f32_to_bf16_bits(recent_v)
    old_tokens, heads, head_dim = old_k.shape
    recent_tokens = recent_k.shape[0]
    scratch_shape = (old_tokens + recent_tokens, heads, head_dim)
    scratch_bytes = int(np.prod(scratch_shape) * np.dtype(np.uint16).itemsize)

    buffers: list[DeviceBuffer] = []
    try:
        staging_start = time.perf_counter()
        buffers.extend(
            [
                DeviceBuffer(runtime.lib, np.ascontiguousarray(k_pack.values, dtype=np.int8)),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(v_pack.values, dtype=np.int8)),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(k_pack.scales, dtype=np.float32)),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(v_pack.scales, dtype=np.float32)),
                DeviceBuffer(runtime.lib, recent_k_bf16),
                DeviceBuffer(runtime.lib, recent_v_bf16),
                DeviceBuffer(runtime.lib, bytes_count=scratch_bytes),
                DeviceBuffer(runtime.lib, bytes_count=scratch_bytes),
            ]
        )
        staging_ms = (time.perf_counter() - staging_start) * 1000.0
        old_k_dev, old_v_dev, old_ks_dev, old_vs_dev, recent_k_dev, recent_v_dev, scratch_k_dev, scratch_v_dev = buffers

        def launch():
            code = runtime.lib.qfast_selected_old_kv_scratch_gather_int8_bf16(
                old_k_dev.ptr,
                old_v_dev.ptr,
                old_ks_dev.ptr,
                old_vs_dev.ptr,
                recent_k_dev.ptr,
                recent_v_dev.ptr,
                scratch_k_dev.ptr,
                scratch_v_dev.ptr,
                int(old_tokens),
                int(recent_tokens),
                int(heads),
                int(head_dim),
                int(kernel_repeat),
            )
            if code != 0:
                raise RuntimeError(f"GPU selected-old KV scratch gather failed: {code}")
            return code

        _, timing = timed(launch, repeat=outer_repeat)
        timing["kernel_repeat"] = int(kernel_repeat)
        timing["mean_ms_per_kernel"] = float(timing["mean_ms"]) / float(kernel_repeat)
        timing["min_ms_per_kernel"] = float(timing["min_ms"]) / float(kernel_repeat)
        timing["max_ms_per_kernel"] = float(timing["max_ms"]) / float(kernel_repeat)

        copy_start = time.perf_counter()
        scratch_k_bits = scratch_k_dev.copy_to_host(np.uint16, scratch_shape)
        scratch_v_bits = scratch_v_dev.copy_to_host(np.uint16, scratch_shape)
        readback_ms = (time.perf_counter() - copy_start) * 1000.0
        return {
            "k_pack": k_pack,
            "v_pack": v_pack,
            "scratch_k": bf16_bits_to_f32(scratch_k_bits),
            "scratch_v": bf16_bits_to_f32(scratch_v_bits),
            "timing": {
                "device_staging_ms": float(staging_ms),
                "gpu_gather_dequant_concat": timing,
                "scratch_readback_ms": float(readback_ms),
            },
        }
    finally:
        for buffer in reversed(buffers):
            buffer.close()


def run_gpu_attention(runtime: QFastRuntime, q: np.ndarray, k: np.ndarray, v: np.ndarray, *, kernel_repeat: int, outer_repeat: int):
    q_host = np.ascontiguousarray(q, dtype=np.float32)
    k_host = f32_to_bf16_bits(k)
    v_host = f32_to_bf16_bits(v)
    tokens, heads, head_dim = k.shape
    out_shape = (heads, head_dim)
    buffers: list[DeviceBuffer] = []
    try:
        staging_start = time.perf_counter()
        buffers.extend(
            [
                DeviceBuffer(runtime.lib, q_host),
                DeviceBuffer(runtime.lib, k_host),
                DeviceBuffer(runtime.lib, v_host),
                DeviceBuffer(runtime.lib, bytes_count=int(np.prod(out_shape) * np.dtype(np.float32).itemsize)),
            ]
        )
        staging_ms = (time.perf_counter() - staging_start) * 1000.0
        q_dev, k_dev, v_dev, out_dev = buffers

        def launch():
            code = runtime.lib.qfast_bf16_kv_attention_f32(
                q_dev.ptr,
                k_dev.ptr,
                v_dev.ptr,
                out_dev.ptr,
                int(tokens),
                int(heads),
                int(head_dim),
                int(kernel_repeat),
            )
            if code != 0:
                raise RuntimeError(f"GPU BF16 KV attention failed: {code}")
            return code

        _, timing = timed(launch, repeat=outer_repeat)
        timing["kernel_repeat"] = int(kernel_repeat)
        timing["mean_ms_per_kernel"] = float(timing["mean_ms"]) / float(kernel_repeat)
        timing["min_ms_per_kernel"] = float(timing["min_ms"]) / float(kernel_repeat)
        timing["max_ms_per_kernel"] = float(timing["max_ms"]) / float(kernel_repeat)
        copy_start = time.perf_counter()
        out = out_dev.copy_to_host(np.float32, out_shape)
        readback_ms = (time.perf_counter() - copy_start) * 1000.0
        return out, {
            "device_staging_ms": float(staging_ms),
            "attention": timing,
            "output_readback_ms": float(readback_ms),
        }
    finally:
        for buffer in reversed(buffers):
            buffer.close()


def run_gpu_direct_old_int8_attention(
    runtime: QFastRuntime,
    q: np.ndarray,
    k_pack,
    v_pack,
    recent_k: np.ndarray,
    recent_v: np.ndarray,
    *,
    kernel_repeat: int,
    outer_repeat: int,
):
    q_host = np.ascontiguousarray(q, dtype=np.float32)
    recent_k_bf16 = f32_to_bf16_bits(recent_k)
    recent_v_bf16 = f32_to_bf16_bits(recent_v)
    old_tokens, heads, head_dim = k_pack.values.shape
    recent_tokens = recent_k.shape[0]
    out_shape = (heads, head_dim)
    buffers: list[DeviceBuffer] = []
    try:
        staging_start = time.perf_counter()
        buffers.extend(
            [
                DeviceBuffer(runtime.lib, q_host),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(k_pack.values, dtype=np.int8)),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(v_pack.values, dtype=np.int8)),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(k_pack.scales, dtype=np.float32)),
                DeviceBuffer(runtime.lib, np.ascontiguousarray(v_pack.scales, dtype=np.float32)),
                DeviceBuffer(runtime.lib, recent_k_bf16),
                DeviceBuffer(runtime.lib, recent_v_bf16),
                DeviceBuffer(runtime.lib, bytes_count=int(np.prod(out_shape) * np.dtype(np.float32).itemsize)),
            ]
        )
        staging_ms = (time.perf_counter() - staging_start) * 1000.0
        q_dev, old_k_dev, old_v_dev, old_ks_dev, old_vs_dev, recent_k_dev, recent_v_dev, out_dev = buffers

        def launch():
            code = runtime.lib.qfast_selected_old_kv_direct_attention_int8_bf16_f32(
                q_dev.ptr,
                old_k_dev.ptr,
                old_v_dev.ptr,
                old_ks_dev.ptr,
                old_vs_dev.ptr,
                recent_k_dev.ptr,
                recent_v_dev.ptr,
                out_dev.ptr,
                int(old_tokens),
                int(recent_tokens),
                int(heads),
                int(head_dim),
                int(kernel_repeat),
            )
            if code != 0:
                raise RuntimeError(f"GPU selected-old direct attention failed: {code}")
            return code

        _, timing = timed(launch, repeat=outer_repeat)
        timing["kernel_repeat"] = int(kernel_repeat)
        timing["mean_ms_per_kernel"] = float(timing["mean_ms"]) / float(kernel_repeat)
        timing["min_ms_per_kernel"] = float(timing["min_ms"]) / float(kernel_repeat)
        timing["max_ms_per_kernel"] = float(timing["max_ms"]) / float(kernel_repeat)
        copy_start = time.perf_counter()
        out = out_dev.copy_to_host(np.float32, out_shape)
        readback_ms = (time.perf_counter() - copy_start) * 1000.0
        return out, {
            "device_staging_ms": float(staging_ms),
            "direct_attention": timing,
            "output_readback_ms": float(readback_ms),
        }
    finally:
        for buffer in reversed(buffers):
            buffer.close()


def run_layer_case(runtime: QFastRuntime, tokenizer, *, table, layer: int, old_limit: int, recent_limit: int, kernel_repeat: int, outer_repeat: int):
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
    if old_k.shape[1:] != recent_k.shape[1:]:
        return {"layer": layer, "skipped": True, "reason": "old/recent KV shapes do not match"}

    q = build_probe_query(tokenizer, f"selected old GPU scratch attention layer {layer}")
    raw_k = np.concatenate([old_k, recent_k], axis=0)
    raw_v = np.concatenate([old_v, recent_v], axis=0)
    raw_out, raw_attention_time = timed(lambda: attention_output(q, raw_k, raw_v), repeat=max(1, outer_repeat))
    recent_out, recent_attention_time = timed(lambda: attention_output(q, recent_k, recent_v), repeat=max(1, outer_repeat))
    gpu_recent_out, gpu_recent_timing = run_gpu_attention(
        runtime,
        q,
        recent_k,
        recent_v,
        kernel_repeat=kernel_repeat,
        outer_repeat=outer_repeat,
    )
    gpu_raw_out, gpu_raw_timing = run_gpu_attention(
        runtime,
        q,
        raw_k,
        raw_v,
        kernel_repeat=kernel_repeat,
        outer_repeat=outer_repeat,
    )

    gpu = run_gpu_gather(
        runtime,
        old_k,
        old_v,
        recent_k,
        recent_v,
        kernel_repeat=kernel_repeat,
        outer_repeat=outer_repeat,
    )
    gpu_scratch_out, gpu_scratch_attention_time = timed(
        lambda: attention_output(q, gpu["scratch_k"], gpu["scratch_v"]),
        repeat=max(1, outer_repeat),
    )
    gpu_scratch_attention_out, gpu_scratch_attention_timing = run_gpu_attention(
        runtime,
        q,
        gpu["scratch_k"],
        gpu["scratch_v"],
        kernel_repeat=kernel_repeat,
        outer_repeat=outer_repeat,
    )
    gpu_direct_out, gpu_direct_timing = run_gpu_direct_old_int8_attention(
        runtime,
        q,
        gpu["k_pack"],
        gpu["v_pack"],
        recent_k,
        recent_v,
        kernel_repeat=kernel_repeat,
        outer_repeat=outer_repeat,
    )
    cpu_old_k = unpack_int8_symmetric(gpu["k_pack"])
    cpu_old_v = unpack_int8_symmetric(gpu["v_pack"])
    cpu_scratch_k = np.concatenate([cpu_old_k, recent_k], axis=0)
    cpu_scratch_v = np.concatenate([cpu_old_v, recent_v], axis=0)

    bf16_old_bytes = 2 * old_k.size * 2
    int8_old_bytes = gpu["k_pack"].bytes + gpu["v_pack"].bytes
    return {
        "layer": layer,
        "skipped": False,
        "old_tokens": int(old_k.shape[0]),
        "recent_tokens": int(recent_k.shape[0]),
        "scratch_tokens": int(gpu["scratch_k"].shape[0]),
        "old_ranges": old_ranges,
        "recent_ranges": recent_ranges,
        "memory": {
            "old_bf16_bytes": int(bf16_old_bytes),
            "old_int8_bytes": int(int8_old_bytes),
            "old_int8_ratio_vs_bf16": float(int8_old_bytes / bf16_old_bytes) if bf16_old_bytes else None,
            "scratch_contiguous_bf16_bytes": int(2 * gpu["scratch_k"].size * 2),
        },
        "timing_ms": {
            "raw_selected_recent_attention_reference": raw_attention_time,
            "recent_only_attention_reference": recent_attention_time,
            "gpu_scratch_attention_reference": gpu_scratch_attention_time,
            "gpu_recent_only_attention": gpu_recent_timing,
            "gpu_raw_selected_recent_attention": gpu_raw_timing,
            "gpu_int8_scratch_attention": gpu_scratch_attention_timing,
            "gpu_selected_old_int8_direct_attention": gpu_direct_timing,
            "gpu_int8_scratch_gather_plus_attention_mean_ms": float(
                gpu["timing"]["gpu_gather_dequant_concat"]["mean_ms_per_kernel"]
                + gpu_scratch_attention_timing["attention"]["mean_ms_per_kernel"]
            ),
            **gpu["timing"],
        },
        "errors": {
            "recent_only_vs_raw_selected_recent": tensor_error(raw_out, recent_out),
            "gpu_int8_scratch_vs_raw_selected_recent": tensor_error(raw_out, gpu_scratch_out),
            "gpu_recent_attention_vs_reference": tensor_error(recent_out, gpu_recent_out),
            "gpu_raw_attention_vs_reference": tensor_error(raw_out, gpu_raw_out),
            "gpu_int8_scratch_attention_vs_raw_gpu_attention": tensor_error(gpu_raw_out, gpu_scratch_attention_out),
            "gpu_int8_scratch_attention_vs_raw_reference": tensor_error(raw_out, gpu_scratch_attention_out),
            "gpu_direct_int8_attention_vs_raw_gpu_attention": tensor_error(gpu_raw_out, gpu_direct_out),
            "gpu_direct_int8_attention_vs_scratch_attention": tensor_error(gpu_scratch_attention_out, gpu_direct_out),
            "gpu_direct_int8_attention_vs_raw_reference": tensor_error(raw_out, gpu_direct_out),
            "gpu_scratch_k_vs_cpu_int8_scratch_k": tensor_error(cpu_scratch_k, gpu["scratch_k"]),
            "gpu_scratch_v_vs_cpu_int8_scratch_v": tensor_error(cpu_scratch_v, gpu["scratch_v"]),
        },
    }


def write_summary(result: dict[str, Any], out_json: Path) -> Path:
    out_md = out_json.with_suffix(".md")
    lines = [
        "# selected old KV GPU scratch profile",
        "",
        f"- mode: `{result['mode']}`",
        f"- prompt_tokens: `{result['prompt_tokens']}`",
        f"- seq_len_after_decode: `{result['seq_len_after_decode']}`",
        f"- status_counts: `{result['kv_status_counts']}`",
        f"- summary: `{result['summary']}`",
        "",
        "| layer | old tokens | recent tokens | scratch full ms | direct ms | direct mean abs | direct cosine | recent-only mean abs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["layers"]:
        if row.get("skipped"):
            lines.append(f"| {row['layer']} | skipped | | | | | |")
            continue
        gather = row["timing_ms"]["gpu_gather_dequant_concat"]["mean_ms_per_kernel"]
        attn = row["timing_ms"]["gpu_int8_scratch_attention"]["attention"]["mean_ms_per_kernel"]
        full = row["timing_ms"]["gpu_int8_scratch_gather_plus_attention_mean_ms"]
        direct = row["timing_ms"]["gpu_selected_old_int8_direct_attention"]["direct_attention"]["mean_ms_per_kernel"]
        int8_err = row["errors"]["gpu_direct_int8_attention_vs_raw_gpu_attention"]
        recent_err = row["errors"]["recent_only_vs_raw_selected_recent"]
        lines.append(
            f"| {row['layer']} | {row['old_tokens']} | {row['recent_tokens']} | "
            f"{full:.6f} | {direct:.6f} | {int8_err['mean_abs']:.6f} | {int8_err['cosine']:.8f} | "
            f"{recent_err['mean_abs']:.6f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> int:
    if os.environ.get("QFAST_SELECTED_OLD_KV_SCRATCH") != "1":
        print("QFAST_SELECTED_OLD_KV_SCRATCH is not enabled; set it to 1 to run this env-gated experiment.")
        return 2

    parser = argparse.ArgumentParser(description="GPU scratch-gather selected old INT8 KV + recent BF16 KV prototype.")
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
    parser.add_argument("--kernel-repeat", type=int, default=50)
    parser.add_argument("--outer-repeat", type=int, default=5)
    parser.add_argument("--out", default="qfast/profiles/selected_old_kv_gpu_scratch_latest.json")
    args = parser.parse_args()

    tokenizer = load_tokenizer(Path(args.model_dir))
    memory = make_memory(tokenizer, turns=args.turns, recent_tokens=args.recent_tokens, chunk_tokens=args.chunk_tokens)
    retrieved = memory.retrieve(args.query, top_k=args.top_k)
    prompt_ids = make_real_prompt_ids(tokenizer, args.prompt_tokens)
    total_tokens = 0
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
                kernel_repeat=args.kernel_repeat,
                outer_repeat=args.outer_repeat,
            )
            for layer in args.layers
        ]
    finally:
        runtime.close()

    valid_rows = [row for row in layer_rows if not row.get("skipped")]
    result = {
        "mode": "env-gated-selected-old-kv-gpu-scratch",
        "env": {"QFAST_SELECTED_OLD_KV_SCRATCH": os.environ.get("QFAST_SELECTED_OLD_KV_SCRATCH")},
        "prompt_tokens": len(prompt_ids),
        "seq_len_after_decode": total_tokens,
        "turns": args.turns,
        "query": args.query,
        "recent_tokens": args.recent_tokens,
        "kv_block_tokens": args.kv_block_tokens,
        "old_blocks_per_layer": args.old_blocks_per_layer,
        "recent_blocks_per_layer": args.recent_blocks_per_layer,
        "kernel_repeat": args.kernel_repeat,
        "outer_repeat": args.outer_repeat,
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
            "max_gpu_int8_scratch_mean_abs": max(
                (row["errors"]["gpu_int8_scratch_vs_raw_selected_recent"]["mean_abs"] for row in valid_rows),
                default=None,
            ),
            "min_gpu_int8_scratch_cosine": min(
                (row["errors"]["gpu_int8_scratch_vs_raw_selected_recent"]["cosine"] for row in valid_rows),
                default=None,
            ),
            "max_recent_only_mean_abs": max(
                (row["errors"]["recent_only_vs_raw_selected_recent"]["mean_abs"] for row in valid_rows),
                default=None,
            ),
            "mean_gpu_gather_ms_per_kernel": float(
                np.mean(
                    [
                        row["timing_ms"]["gpu_gather_dequant_concat"]["mean_ms_per_kernel"]
                        for row in valid_rows
                    ]
                )
            )
            if valid_rows
            else None,
            "mean_gpu_int8_scratch_attention_ms_per_kernel": float(
                np.mean(
                    [
                        row["timing_ms"]["gpu_int8_scratch_attention"]["attention"]["mean_ms_per_kernel"]
                        for row in valid_rows
                    ]
                )
            )
            if valid_rows
            else None,
            "mean_gpu_int8_scratch_gather_plus_attention_ms": float(
                np.mean(
                    [
                        row["timing_ms"]["gpu_int8_scratch_gather_plus_attention_mean_ms"]
                        for row in valid_rows
                    ]
                )
            )
            if valid_rows
            else None,
            "mean_gpu_selected_old_int8_direct_attention_ms_per_kernel": float(
                np.mean(
                    [
                        row["timing_ms"]["gpu_selected_old_int8_direct_attention"]["direct_attention"]["mean_ms_per_kernel"]
                        for row in valid_rows
                    ]
                )
            )
            if valid_rows
            else None,
            "mean_gpu_raw_selected_recent_attention_ms_per_kernel": float(
                np.mean(
                    [
                        row["timing_ms"]["gpu_raw_selected_recent_attention"]["attention"]["mean_ms_per_kernel"]
                        for row in valid_rows
                    ]
                )
            )
            if valid_rows
            else None,
            "mean_gpu_recent_only_attention_ms_per_kernel": float(
                np.mean(
                    [
                        row["timing_ms"]["gpu_recent_only_attention"]["attention"]["mean_ms_per_kernel"]
                        for row in valid_rows
                    ]
                )
            )
            if valid_rows
            else None,
            "mean_old_int8_ratio_vs_bf16": float(
                np.mean([row["memory"]["old_int8_ratio_vs_bf16"] for row in valid_rows])
            )
            if valid_rows
            else None,
        },
        "layers": layer_rows,
        "notes": [
            "This is an env-gated GPU scratch-gather prototype; qfast default decode is unchanged.",
            "Timing excludes long-session prefill and measures the gather/dequant/concat kernel with staged GPU inputs.",
            "Attention stability is checked with the existing reference attention over the returned contiguous scratch.",
            "GPU attention is a profile-only contiguous BF16 KV reference kernel, not the production splitseq kernel.",
            "Direct-read attention reads selected old INT8 KV and recent BF16 KV without scratch concat.",
            "The production attention kernel still does not directly read selected old block-table entries.",
        ],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    out_md = write_summary(result, out)
    print("mode:", result["mode"])
    print("profile_path:", out)
    print("summary_path:", out_md)
    print("status_counts:", result["kv_status_counts"])
    print("summary:", result["summary"])
    for row in layer_rows:
        if row.get("skipped"):
            print(f"layer={row['layer']} skipped {row['reason']}")
            continue
        gather = row["timing_ms"]["gpu_gather_dequant_concat"]["mean_ms_per_kernel"]
        attn = row["timing_ms"]["gpu_int8_scratch_attention"]["attention"]["mean_ms_per_kernel"]
        full = row["timing_ms"]["gpu_int8_scratch_gather_plus_attention_mean_ms"]
        direct = row["timing_ms"]["gpu_selected_old_int8_direct_attention"]["direct_attention"]["mean_ms_per_kernel"]
        int8_err = row["errors"]["gpu_direct_int8_attention_vs_raw_gpu_attention"]
        recent_err = row["errors"]["recent_only_vs_raw_selected_recent"]
        print(
            f"layer={row['layer']}\told={row['old_tokens']}\trecent={row['recent_tokens']}\t"
            f"scratch_full_ms={full:.6f}\tdirect_ms={direct:.6f}\tint8_delta={int8_err['mean_abs']:.6f}\t"
            f"int8_cos={int8_err['cosine']:.8f}\trecent_delta={recent_err['mean_abs']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
