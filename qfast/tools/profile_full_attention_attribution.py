#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, FULL_NUM_KV_HEADS


LIB = ROOT / "qfast" / "libqfast_kernels.so"

MODES = {
    0: "qk_norm_kv_write_baseline",
    1: "qk_scan_only_baseline",
    2: "qk_scan_plus_global_scores_baseline",
    5: "qk_scan_plus_scores_plus_softmax_baseline",
    6: "qk_scan_plus_softmax_plus_v_reduce_baseline",
    7: "qk_norm_kv_write_plus_scan_softmax_v_split",
    8: "standalone_fused_baseline",
    9: "standalone_fused_warp1",
    10: "qk_scan_only_warp1",
    11: "standalone_fused_recompute_scores",
    12: "v_reduce_nowrite",
    13: "v_cache_read_only",
    14: "v_reduce_split4",
    15: "v_reduce_split8",
    16: "qk_softmax_v_split4",
    17: "qk_softmax_v_split8",
    18: "qk_norm_kv_write_qk_softmax_v_split4",
    19: "standalone_fused_online_softmax_v",
    20: "standalone_fused_vec2_bf16",
    21: "standalone_fused_threads128",
    22: "standalone_fused_threads64",
    23: "qk_scan_splitseq_tile32",
    24: "qk_scan_splitseq_tile64",
    25: "qk_scan_splitseq_tile128",
    26: "qk_scan_splitseq_tile256",
    27: "qk_splitseq_tile32_plus_softmax",
    28: "qk_splitseq_tile64_plus_softmax",
    29: "qk_splitseq_tile128_plus_softmax",
    30: "qk_splitseq_tile256_plus_softmax",
    31: "qk_splitseq_tile32_plus_softmax_v",
    32: "qk_splitseq_tile64_plus_softmax_v",
    33: "qk_splitseq_tile128_plus_softmax_v",
    34: "qk_splitseq_tile256_plus_softmax_v",
    35: "splitseq_tile32_partial_only",
    36: "splitseq_tile64_partial_only",
    37: "splitseq_tile128_partial_only",
    38: "splitseq_tile256_partial_only",
    39: "splitseq_tile32_partial_merge",
    40: "splitseq_tile64_partial_merge",
    41: "splitseq_tile128_partial_merge",
    42: "splitseq_tile256_partial_merge",
    43: "fullscope_splitseq_tile32_partial_merge",
    44: "fullscope_splitseq_tile64_partial_merge",
}


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    lib.qfast_full_attention_attribution_profile_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_full_attention_attribution_profile_f32.restype = ctypes.c_int
    return lib


def fp32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (bits >> 16).astype(np.uint16)


def copy_array(lib, values: np.ndarray):
    values = np.ascontiguousarray(values)
    raw = values.tobytes()
    arr = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    ptr = lib.qfast_cuda_malloc_bytes(len(raw))
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(raw))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy host to device failed: {code}")
    return ptr


def malloc_zeroish(lib, bytes_count: int):
    zeros = np.zeros(bytes_count, dtype=np.uint8)
    return copy_array(lib, zeros)


def copy_float_output(lib, ptr, count: int) -> np.ndarray:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy device to host failed: {code}")
    return np.ctypeslib.as_array(arr).copy()


def copy_scores_output(lib, ptr, heads: int, seq: int) -> np.ndarray:
    return copy_float_output(lib, ptr, heads * seq)


def make_inputs(seq: int, heads: int, kv_heads: int, head_dim: int, kv_cache_dtype: int) -> dict[str, np.ndarray]:
    flat = heads * head_dim
    kv_flat = kv_heads * head_dim
    q_raw = np.fromfunction(lambda i: np.sin(i * 0.013 + seq * 0.001), (flat * 2,), dtype=np.float32)
    k_raw = np.fromfunction(lambda i: np.cos(i * 0.017 + seq * 0.002), (kv_flat,), dtype=np.float32)
    v_raw = np.fromfunction(lambda i: np.sin(i * 0.011 + 0.5), (kv_flat,), dtype=np.float32)
    q_norm = np.fromfunction(lambda i: 0.01 * np.sin(i * 0.007), (head_dim,), dtype=np.float32)
    k_norm = np.fromfunction(lambda i: 0.01 * np.cos(i * 0.009), (head_dim,), dtype=np.float32)
    cache_keys_f32 = np.fromfunction(lambda i: np.sin(i * 0.003 + 0.25), (seq * flat,), dtype=np.float32)
    cache_values_f32 = np.fromfunction(lambda i: np.cos(i * 0.005 + 0.75), (seq * flat,), dtype=np.float32)
    if kv_cache_dtype == 1:
        cache_keys = cache_keys_f32.astype(np.float32)
        cache_values = cache_values_f32.astype(np.float32)
    else:
        cache_keys = fp32_to_bf16_bits(cache_keys_f32)
        cache_values = fp32_to_bf16_bits(cache_values_f32)
    return {
        "q_raw": q_raw.astype(np.float32),
        "k_raw": k_raw.astype(np.float32),
        "v_raw": v_raw.astype(np.float32),
        "q_norm": q_norm.astype(np.float32),
        "k_norm": k_norm.astype(np.float32),
        "cache_keys": cache_keys,
        "cache_values": cache_values,
    }


def call_mode(lib, ptrs: dict[str, int], seq: int, heads: int, kv_heads: int, head_dim: int, kv_dtype: int, mode: int, repeat: int):
    code = lib.qfast_full_attention_attribution_profile_f32(
        ptrs["q_raw"],
        ptrs["k_raw"],
        ptrs["v_raw"],
        ptrs["q_norm"],
        ptrs["k_norm"],
        ptrs["cache_keys"],
        ptrs["cache_values"],
        ptrs["query"],
        ptrs["scratch"],
        ptrs["gated"],
        ptrs["sink"],
        seq,
        heads,
        kv_heads,
        head_dim,
        kv_dtype,
        mode,
        repeat,
    )
    if code != 0:
        raise RuntimeError(f"mode {mode} failed: {code}")


def bench_mode(
    lib,
    ptrs: dict[str, int],
    *,
    seq: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    kv_dtype: int,
    mode: int,
    repeat: int,
) -> dict[str, Any]:
    call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, 0, 2)
    if mode in {12, 14, 15}:
        call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, 5, 1)
    call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, mode, 2)
    if mode in {12, 14, 15}:
        call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, 5, 1)
    start = time.perf_counter()
    call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, mode, repeat)
    seconds = time.perf_counter() - start
    return {
        "mode": mode,
        "name": MODES[mode],
        "repeat": repeat,
        "seconds": seconds,
        "ms_per_call": seconds * 1000 / repeat,
    }


def run_case(
    lib,
    seq: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    kv_dtype: int,
    repeat: int,
    modes: list[int],
    check_against_mode: int | None = None,
    check_scores_against_mode: int | None = None,
) -> list[dict[str, Any]]:
    host = make_inputs(seq, heads, kv_heads, head_dim, kv_dtype)
    flat = heads * head_dim
    ptrs: dict[str, int] = {}
    try:
        for name, values in host.items():
            ptrs[name] = copy_array(lib, values)
        ptrs["query"] = malloc_zeroish(lib, flat * 4)
        ptrs["scratch"] = malloc_zeroish(lib, heads * seq * 4)
        ptrs["gated"] = malloc_zeroish(lib, flat * 4)
        max_tiles = (seq + 31) // 32
        ptrs["sink"] = malloc_zeroish(lib, max(heads * 4, 8 * flat * 4, max_tiles * flat * 4))
        reference = None
        if check_against_mode is not None:
            call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, 0, 1)
            call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, check_against_mode, 2)
            reference = copy_float_output(lib, ptrs["gated"], flat)
        score_reference = None
        if check_scores_against_mode is not None:
            call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, 0, 1)
            call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, check_scores_against_mode, 2)
            score_reference = copy_scores_output(lib, ptrs["scratch"], heads, seq)
        rows = []
        for mode in modes:
            row = bench_mode(
                lib,
                ptrs,
                seq=seq,
                heads=heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                kv_dtype=kv_dtype,
                mode=mode,
                repeat=repeat,
            )
            if reference is not None:
                call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, mode, 1)
                actual = copy_float_output(lib, ptrs["gated"], flat)
                diff = np.abs(reference - actual)
                row["check_against_mode"] = check_against_mode
                row["max_abs_err"] = float(np.max(diff))
                row["mean_abs_err"] = float(np.mean(diff))
            if score_reference is not None:
                call_mode(lib, ptrs, seq, heads, kv_heads, head_dim, kv_dtype, mode, 1)
                actual_scores = copy_scores_output(lib, ptrs["scratch"], heads, seq)
                diff = np.abs(score_reference - actual_scores)
                row["check_scores_against_mode"] = check_scores_against_mode
                row["score_max_abs_err"] = float(np.max(diff))
                row["score_mean_abs_err"] = float(np.mean(diff))
            rows.append(row)
        by_name = {row["name"]: row for row in rows}
        if "standalone_fused_baseline" in by_name:
            base = by_name["standalone_fused_baseline"]["ms_per_call"]
            for row in rows:
                row["vs_fused_baseline"] = row["ms_per_call"] / base if base > 0 else None
            if "standalone_fused_warp1" in by_name:
                warp = by_name["standalone_fused_warp1"]["ms_per_call"]
                by_name["standalone_fused_warp1"]["warp1_speedup_vs_baseline"] = base / warp if warp > 0 else None
            if "qk_norm_kv_write_plus_scan_softmax_v_split" in by_name:
                by_name["qk_norm_kv_write_plus_scan_softmax_v_split"]["split_vs_fused_delta_ms"] = (
                    by_name["qk_norm_kv_write_plus_scan_softmax_v_split"]["ms_per_call"] - base
                )
            if "qk_norm_kv_write_baseline" in by_name:
                by_name["qk_norm_kv_write_baseline"]["kv_write_stage_fraction_of_fused"] = (
                    by_name["qk_norm_kv_write_baseline"]["ms_per_call"] / base if base > 0 else None
                )
            if "standalone_fused_recompute_scores" in by_name:
                by_name["standalone_fused_recompute_scores"]["recompute_vs_fused_delta_ms"] = (
                    by_name["standalone_fused_recompute_scores"]["ms_per_call"] - base
                )
            if "qk_norm_kv_write_qk_softmax_v_split4" in by_name:
                by_name["qk_norm_kv_write_qk_softmax_v_split4"]["split4_fullscope_vs_fused_delta_ms"] = (
                    by_name["qk_norm_kv_write_qk_softmax_v_split4"]["ms_per_call"] - base
                )
            if "standalone_fused_online_softmax_v" in by_name:
                by_name["standalone_fused_online_softmax_v"]["online_vs_fused_delta_ms"] = (
                    by_name["standalone_fused_online_softmax_v"]["ms_per_call"] - base
                )
        if {"qk_scan_only_baseline", "qk_scan_plus_global_scores_baseline"} <= set(by_name):
            qk_only = by_name["qk_scan_only_baseline"]["ms_per_call"]
            qk_shared = by_name["qk_scan_plus_global_scores_baseline"]["ms_per_call"]
            by_name["qk_scan_plus_global_scores_baseline"]["shared_scores_delta_ms"] = qk_shared - qk_only
        if {"qk_scan_plus_global_scores_baseline", "qk_scan_plus_scores_plus_softmax_baseline"} <= set(by_name):
            qk_shared = by_name["qk_scan_plus_global_scores_baseline"]["ms_per_call"]
            qk_softmax = by_name["qk_scan_plus_scores_plus_softmax_baseline"]["ms_per_call"]
            by_name["qk_scan_plus_scores_plus_softmax_baseline"]["softmax_delta_ms"] = qk_softmax - qk_shared
        if {"qk_scan_plus_scores_plus_softmax_baseline", "qk_scan_plus_softmax_plus_v_reduce_baseline"} <= set(by_name):
            qk_softmax = by_name["qk_scan_plus_scores_plus_softmax_baseline"]["ms_per_call"]
            qk_v = by_name["qk_scan_plus_softmax_plus_v_reduce_baseline"]["ms_per_call"]
            by_name["qk_scan_plus_softmax_plus_v_reduce_baseline"]["v_reduce_delta_ms"] = qk_v - qk_softmax
            if "qk_softmax_v_split4" in by_name:
                by_name["qk_softmax_v_split4"]["split4_pipeline_vs_qk_softmax_v_delta_ms"] = by_name["qk_softmax_v_split4"]["ms_per_call"] - qk_v
            if "qk_softmax_v_split8" in by_name:
                by_name["qk_softmax_v_split8"]["split8_pipeline_vs_qk_softmax_v_delta_ms"] = by_name["qk_softmax_v_split8"]["ms_per_call"] - qk_v
            if "v_reduce_split4" in by_name:
                by_name["v_reduce_split4"]["split4_vs_v_reduce_delta_ms"] = by_name["v_reduce_split4"]["ms_per_call"] - qk_v
            if "v_reduce_split8" in by_name:
                by_name["v_reduce_split8"]["split8_vs_v_reduce_delta_ms"] = by_name["v_reduce_split8"]["ms_per_call"] - qk_v
        if {"v_reduce_nowrite", "v_cache_read_only"} <= set(by_name):
            by_name["v_reduce_nowrite"]["output_write_delta_ms"] = (
                by_name["v_reduce_nowrite"]["ms_per_call"] - by_name["v_cache_read_only"]["ms_per_call"]
            )
        return rows
    finally:
        for ptr in reversed(list(ptrs.values())):
            if ptr:
                lib.qfast_cuda_free(ptr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Attribution profile for full-attention long decode scan variants.")
    parser.add_argument("--seq-lens", type=parse_ints, default=parse_ints("512,2048"))
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--heads", type=int, default=FULL_NUM_HEADS)
    parser.add_argument("--kv-heads", type=int, default=FULL_NUM_KV_HEADS)
    parser.add_argument("--head-dim", type=int, default=FULL_HEAD_DIM)
    parser.add_argument("--cache-dtypes", default="fp32,bf16")
    parser.add_argument("--modes", default=None, help="Comma-separated numeric mode ids to run; default runs all modes.")
    parser.add_argument("--check-against-mode", type=int, default=None)
    parser.add_argument("--check-scores-against-mode", type=int, default=None)
    parser.add_argument("--out", default="qfast/profiles/full_attention_attribution_latest.json")
    args = parser.parse_args()

    dtype_codes = []
    for item in [x.strip() for x in args.cache_dtypes.split(",") if x.strip()]:
        if item == "fp32":
            dtype_codes.append(("fp32", 1))
        elif item == "bf16":
            dtype_codes.append(("bf16", 0))
        else:
            raise SystemExit(f"unknown cache dtype: {item}")

    lib = setup_lib()
    modes = list(MODES) if args.modes is None else parse_ints(args.modes)
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        raise SystemExit(f"unknown modes: {unknown}")
    cases = []
    for dtype_name, dtype_code in dtype_codes:
        for seq in args.seq_lens:
            rows = run_case(
                lib,
                seq,
                args.heads,
                args.kv_heads,
                args.head_dim,
                dtype_code,
                args.repeat,
                modes,
                args.check_against_mode,
                args.check_scores_against_mode,
            )
            cases.append(
                {
                    "seq_len": seq,
                    "cache_dtype": dtype_name,
                    "kv_cache_dtype_code": dtype_code,
                    "rows": rows,
                }
            )

    result = {
        "mode": "qfast-full-attention-attribution-profile",
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "repeat": args.repeat,
        "cases": cases,
        "notes": {
            "default_warp1_decode_path": "disabled unless QFAST_FULL_ATTN_WARP1_MIN_SEQ is set to a positive threshold",
            "mode_0": "q/k norm plus current-token KV write on the fused baseline path",
            "mode_7": "split path that adds q/k norm plus current-token KV write before QK scores, softmax, and V reduce",
            "bf16_cache": "matches the default runtime KV cache storage more closely than the older standalone FP32-only profile",
        },
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    for case in cases:
        print("case:", f"seq={case['seq_len']}", f"cache={case['cache_dtype']}")
        for row in case["rows"]:
            extra = ""
            if row["name"] == "standalone_fused_warp1":
                extra = f" speedup={row['warp1_speedup_vs_baseline']:.6f}"
            if "max_abs_err" in row:
                extra += f" max_abs_err={row['max_abs_err']:.9g}"
            if "score_max_abs_err" in row:
                extra += f" score_max_abs_err={row['score_max_abs_err']:.9g}"
            print(f"  {row['name']}: {row['ms_per_call']:.6f} ms{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
