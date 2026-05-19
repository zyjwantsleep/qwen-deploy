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

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, VOCAB_SIZE


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32.argtypes = [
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
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_profile_final_norm_logits_argmax_int4_tile8x64_f32.argtypes = [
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
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.qfast_profile_final_norm_logits_argmax_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32.argtypes = [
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
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32.restype = ctypes.c_int
    lib.qfast_profile_final_norm_logits_argmax_int4_tile8x64_fused_f32.argtypes = [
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
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.qfast_profile_final_norm_logits_argmax_int4_tile8x64_fused_f32.restype = ctypes.c_int
    return lib


def copy_bytes(lib, payload: bytes):
    arr = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    ptr = lib.qfast_cuda_malloc_bytes(len(payload))
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(payload))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy bytes failed: {code}")
    return ptr


def malloc_zero(lib, bytes_count: int):
    ptr = lib.qfast_cuda_malloc_bytes(bytes_count)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_memset_zero(ptr, bytes_count)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"cuda memset failed: {code}")
    return ptr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--logits-blocks", type=int, default=16384)
    parser.add_argument("--pack", default="qfast/qwen35_4b.int4head.qfast")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--legacy-blocks", action="store_true")
    args = parser.parse_args()

    qfast = QFastFile(ROOT / args.pack)
    lib = setup_lib()
    weight_name = "model.language_model.embed_tokens.weight"
    hidden = [math.sin(i * 0.013) for i in range(HIDDEN_SIZE)]
    norm_weight = [0.01 * math.cos(i * 0.017) for i in range(HIDDEN_SIZE)]
    weight = hidden_ptr = norm_ptr = norm_buf = partial = block_values = block_indices = best_value = best_index = None
    try:
        weight = copy_bytes(lib, qfast.read_tensor_bytes(weight_name))
        hidden_arr = (ctypes.c_float * HIDDEN_SIZE)(*hidden)
        norm_arr = (ctypes.c_float * HIDDEN_SIZE)(*norm_weight)
        hidden_ptr = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        norm_ptr = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        norm_buf = malloc_zero(lib, HIDDEN_SIZE * 4)
        partial = malloc_zero(lib, 8 * 4)
        tile_count = (VOCAB_SIZE + 7) // 8
        use_tile_capacity = args.fused or not args.profile
        block_items = max(args.logits_blocks, tile_count if use_tile_capacity else VOCAB_SIZE)
        block_values = malloc_zero(lib, block_items * 4)
        block_indices = malloc_zero(lib, block_items * 4)
        best_value = malloc_zero(lib, 4)
        best_index = malloc_zero(lib, 4)
        if not all([hidden_ptr, norm_ptr, norm_buf, partial, block_values, block_indices, best_value, best_index]):
            raise RuntimeError("cuda malloc failed")
        if lib.qfast_cuda_copy_host_to_device(hidden_ptr, hidden_arr, HIDDEN_SIZE * 4) != 0:
            raise RuntimeError("copy hidden failed")
        if lib.qfast_cuda_copy_host_to_device(norm_ptr, norm_arr, HIDDEN_SIZE * 4) != 0:
            raise RuntimeError("copy norm failed")

        index = ctypes.c_int(-1)
        value = ctypes.c_float(0.0)
        stage_ms = (ctypes.c_float * 5)()

        def run_once(repeat: int) -> None:
            if args.profile and args.fused:
                code = lib.qfast_profile_final_norm_logits_argmax_int4_tile8x64_fused_f32(
                    weight,
                    norm_ptr,
                    hidden_ptr,
                    norm_buf,
                    partial,
                    block_values,
                    block_indices,
                    best_value,
                    best_index,
                    VOCAB_SIZE,
                    HIDDEN_SIZE,
                    block_items,
                    ctypes.byref(index),
                    ctypes.byref(value),
                    1.0e-6,
                    stage_ms,
                    5,
                )
            elif args.profile:
                code = lib.qfast_profile_final_norm_logits_argmax_int4_tile8x64_f32(
                    weight,
                    norm_ptr,
                    hidden_ptr,
                    norm_buf,
                    partial,
                    block_values,
                    block_indices,
                    best_value,
                    best_index,
                    VOCAB_SIZE,
                    HIDDEN_SIZE,
                    args.logits_blocks,
                    ctypes.byref(index),
                    ctypes.byref(value),
                    1.0e-6,
                    stage_ms,
                    5,
                )
            elif args.fused:
                code = lib.qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32(
                    weight,
                    norm_ptr,
                    hidden_ptr,
                    norm_buf,
                    partial,
                    block_values,
                    block_indices,
                    best_value,
                    best_index,
                    VOCAB_SIZE,
                    HIDDEN_SIZE,
                    block_items,
                    ctypes.byref(index),
                    ctypes.byref(value),
                    1.0e-6,
                )
            else:
                logits_capacity = args.logits_blocks if args.legacy_blocks else tile_count
                code = lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32(
                    weight,
                    norm_ptr,
                    hidden_ptr,
                    norm_buf,
                    partial,
                    block_values,
                    block_indices,
                    best_value,
                    best_index,
                    VOCAB_SIZE,
                    HIDDEN_SIZE,
                    logits_capacity,
                    ctypes.byref(index),
                    ctypes.byref(value),
                    1.0e-6,
                )
            if code != 0:
                raise RuntimeError(f"logits kernel failed: {code}")

        run_once(args.warmup)
        start = time.perf_counter()
        for _ in range(args.repeat):
            run_once(1)
        seconds = time.perf_counter() - start
    finally:
        for ptr in [weight, hidden_ptr, norm_ptr, norm_buf, partial, block_values, block_indices, best_value, best_index]:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-real-int4-logits-bench")
    print("pack:", args.pack)
    print("repeat:", args.repeat)
    print("logits_blocks:", args.logits_blocks)
    print("fused:", bool(args.fused))
    print("seconds:", round(seconds, 6))
    print("ms_per_logits:", round(seconds * 1000 / args.repeat, 6))
    if args.profile:
        names = ["norm_sum", "norm_apply", "int4_gemv_write", "argmax_reduce", "host_copy"]
        for name, ms in zip(names, stage_ms):
            print(f"profile_{name}_ms:", round(float(ms), 6))
    print("last_next_id:", int(index.value))
    print("last_logit:", float(value.value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
