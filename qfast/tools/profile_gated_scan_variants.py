#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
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


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    lib.qfast_full_attention_gated_scan_profile_f32.argtypes = [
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
    ]
    lib.qfast_full_attention_gated_scan_profile_f32.restype = ctypes.c_int
    return lib


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def copy_floats(lib, values: np.ndarray):
    values = np.asarray(values, dtype=np.float32)
    arr = (ctypes.c_float * values.size)(*values.reshape(-1).tolist())
    ptr = lib.qfast_cuda_malloc_bytes(values.size * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, values.size * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy host to device failed: {code}")
    return ptr


def copy_out(lib, ptr, count: int) -> np.ndarray:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy device to host failed: {code}")
    return np.ctypeslib.as_array(arr).copy()


def make_inputs(seq: int, heads: int, kv_heads: int, head_dim: int) -> dict[str, np.ndarray]:
    q_raw = np.fromfunction(lambda i: np.sin(i * 0.013 + seq * 0.001), (heads * head_dim * 2,), dtype=np.float32)
    k_raw = np.fromfunction(lambda i: np.cos(i * 0.017 + seq * 0.002), (kv_heads * head_dim,), dtype=np.float32)
    v_raw = np.fromfunction(lambda i: np.sin(i * 0.011 + 0.5), (kv_heads * head_dim,), dtype=np.float32)
    q_norm = np.fromfunction(lambda i: 0.01 * np.sin(i * 0.007), (head_dim,), dtype=np.float32)
    k_norm = np.fromfunction(lambda i: 0.01 * np.cos(i * 0.009), (head_dim,), dtype=np.float32)
    cache_keys = np.fromfunction(lambda i: np.sin(i * 0.003 + 0.25), (seq * heads * head_dim,), dtype=np.float32)
    cache_values = np.fromfunction(lambda i: np.cos(i * 0.005 + 0.75), (seq * heads * head_dim,), dtype=np.float32)
    return {
        "q_raw": q_raw.astype(np.float32),
        "k_raw": k_raw.astype(np.float32),
        "v_raw": v_raw.astype(np.float32),
        "q_norm": q_norm.astype(np.float32),
        "k_norm": k_norm.astype(np.float32),
        "cache_keys": cache_keys.astype(np.float32),
        "cache_values": cache_values.astype(np.float32),
    }


def run_variant(lib, ptrs: dict[str, int], seq: int, heads: int, kv_heads: int, head_dim: int, variant: int, repeat: int):
    warm = lib.qfast_full_attention_gated_scan_profile_f32(
        ptrs["q_raw"],
        ptrs["k_raw"],
        ptrs["v_raw"],
        ptrs["q_norm"],
        ptrs["k_norm"],
        ptrs["cache_keys"],
        ptrs["cache_values"],
        ptrs["gated"],
        seq,
        heads,
        kv_heads,
        head_dim,
        variant,
        2,
    )
    if warm != 0:
        raise RuntimeError(f"warmup failed variant={variant}: {warm}")
    start = time.perf_counter()
    code = lib.qfast_full_attention_gated_scan_profile_f32(
        ptrs["q_raw"],
        ptrs["k_raw"],
        ptrs["v_raw"],
        ptrs["q_norm"],
        ptrs["k_norm"],
        ptrs["cache_keys"],
        ptrs["cache_values"],
        ptrs["gated"],
        seq,
        heads,
        kv_heads,
        head_dim,
        variant,
        repeat,
    )
    seconds = time.perf_counter() - start
    if code != 0:
        raise RuntimeError(f"run failed variant={variant}: {code}")
    return seconds, copy_out(lib, ptrs["gated"], heads * head_dim)


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone qfast gated full-attention scan variant profiler.")
    parser.add_argument("--seq-lens", type=parse_ints, default=parse_ints("128,512,1024,2048"))
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--heads", type=int, default=FULL_NUM_HEADS)
    parser.add_argument("--kv-heads", type=int, default=FULL_NUM_KV_HEADS)
    parser.add_argument("--head-dim", type=int, default=FULL_HEAD_DIM)
    parser.add_argument("--out", default="qfast/profiles/gated_scan_variants_latest.json")
    args = parser.parse_args()

    lib = setup_lib()
    rows: list[dict[str, Any]] = []
    for seq in args.seq_lens:
        host = make_inputs(seq, args.heads, args.kv_heads, args.head_dim)
        ptrs: dict[str, int] = {}
        try:
            for name, values in host.items():
                ptrs[name] = copy_floats(lib, values)
            ptrs["gated"] = lib.qfast_cuda_malloc_bytes(args.heads * args.head_dim * 4)
            if not ptrs["gated"]:
                raise RuntimeError("cuda malloc gated failed")

            base_seconds, base = run_variant(lib, ptrs, seq, args.heads, args.kv_heads, args.head_dim, 0, args.repeat)
            warp_seconds, warp = run_variant(lib, ptrs, seq, args.heads, args.kv_heads, args.head_dim, 1, args.repeat)
            rows.append(
                {
                    "seq_len": seq,
                    "repeat": args.repeat,
                    "baseline_seconds": base_seconds,
                    "baseline_ms_per_call": base_seconds * 1000 / args.repeat,
                    "warp1_seconds": warp_seconds,
                    "warp1_ms_per_call": warp_seconds * 1000 / args.repeat,
                    "warp1_speedup": base_seconds / warp_seconds if warp_seconds > 0 else None,
                    "max_abs_err": float(np.max(np.abs(base - warp))),
                    "mean_abs_err": float(np.mean(np.abs(base - warp))),
                }
            )
        finally:
            for ptr in reversed(list(ptrs.values())):
                if ptr:
                    lib.qfast_cuda_free(ptr)

    result = {
        "mode": "qfast-gated-scan-variants-profile",
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "rows": rows,
        "interpretation": {
            "baseline": "existing qfast_full_attention_store_cache_gated_kernel",
            "warp1": "one-warp-per-head standalone profile kernel; not wired into full-layer/generate path",
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("seq\tbaseline_ms\twarp1_ms\tspeedup\tmax_abs_err")
    for row in rows:
        print(
            f"{row['seq_len']}\t"
            f"{row['baseline_ms_per_call']:.6f}\t"
            f"{row['warp1_ms_per_call']:.6f}\t"
            f"{row['warp1_speedup']:.6f}\t"
            f"{row['max_abs_err']:.9g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
