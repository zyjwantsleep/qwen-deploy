#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35.pure.cuda_fixed_plan import (
    LINEAR_CHANNELS,
    LINEAR_CONV_KERNEL,
    LINEAR_KEY_DIM,
    LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS,
)
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_linear_attention_scan_batch_f32.argtypes = [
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
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_linear_attention_scan_batch_f32.restype = ctypes.c_int
    return lib


def copy_floats(lib, values: list[float]):
    arr = (ctypes.c_float * len(values))(*values)
    ptr = lib.qfast_cuda_malloc_bytes(len(values) * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy floats failed: {code}")
    return ptr


def malloc_zero(lib, count: int):
    ptr = lib.qfast_cuda_malloc_bytes(count * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_memset_zero(ptr, count * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"memset failed: {code}")
    return ptr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    lib = setup_lib()
    v_flat = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    base = f"model.language_model.layers.{args.layer}.linear_attn"
    ptrs = []
    try:
        with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", ROOT / "qwen35" / "qpack.int4.qpack") as runtime:
            conv_weight = copy_floats(lib, runtime.conv_weight(f"{base}.conv1d.weight", LINEAR_CHANNELS, LINEAR_CONV_KERNEL))
            a_log = copy_floats(lib, runtime.vector(f"{base}.A_log", LINEAR_VALUE_HEADS))
            dt_bias = copy_floats(lib, runtime.vector(f"{base}.dt_bias", LINEAR_VALUE_HEADS))
            norm = copy_floats(lib, runtime.vector(f"{base}.norm.weight", LINEAR_VALUE_DIM))
        mixed_values = [
            math.sin(i * 0.007 + token * 0.11)
            for token in range(args.batch)
            for i in range(LINEAR_CHANNELS)
        ]
        a_values = [
            math.sin(i * 0.19 + token * 0.03)
            for token in range(args.batch)
            for i in range(LINEAR_VALUE_HEADS)
        ]
        b_values = [
            math.cos(i * 0.17 + token * 0.05)
            for token in range(args.batch)
            for i in range(LINEAR_VALUE_HEADS)
        ]
        z_values = [
            math.sin(i * 0.009 + token * 0.07)
            for token in range(args.batch)
            for i in range(v_flat)
        ]
        mixed = copy_floats(lib, mixed_values)
        a = copy_floats(lib, a_values)
        b = copy_floats(lib, b_values)
        z = copy_floats(lib, z_values)
        conv_state = malloc_zero(lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL)
        recurrent_state = malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM)
        conv_out = malloc_zero(lib, args.batch * LINEAR_CHANNELS)
        core = malloc_zero(lib, args.batch * v_flat)
        ptrs = [conv_weight, a_log, dt_bias, norm, mixed, a, b, z, conv_state, recurrent_state, conv_out, core]

        def run(repeat: int) -> None:
            code = lib.qfast_linear_attention_scan_batch_f32(
                mixed,
                a,
                b,
                z,
                conv_weight,
                a_log,
                dt_bias,
                norm,
                conv_state,
                recurrent_state,
                conv_out,
                core,
                args.batch,
                LINEAR_CHANNELS,
                LINEAR_VALUE_HEADS,
                LINEAR_KEY_DIM,
                LINEAR_VALUE_DIM,
                LINEAR_CONV_KERNEL,
                repeat,
            )
            if code != 0:
                raise RuntimeError(f"scan failed: {code}")

        run(10)
        start = time.perf_counter()
        run(args.repeat)
        seconds = time.perf_counter() - start
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-batched-linear-scan-bench")
    print("layer:", args.layer)
    print("batch:", args.batch)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_batch_scan:", round(seconds * 1000 / args.repeat, 6))
    print("ms_per_token_scan:", round(seconds * 1000 / (args.repeat * args.batch), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
