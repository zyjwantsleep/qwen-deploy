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

from qfast.tests.test_qfast_real_linear_layer import copy_bytes_to_device, copy_floats_to_device
from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, HIDDEN_SIZE
from qwen35.pure.qpack_io import QPackFile


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_bf16_gemv_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_bf16_gemv_f32.restype = ctypes.c_int
    lib.qfast_bf16_gemv_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_bf16_gemv_batch_f32.restype = ctypes.c_int
    return lib


def malloc_bytes(lib, bytes_count: int):
    ptr = lib.qfast_cuda_malloc_bytes(bytes_count)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    return ptr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    rows = FULL_NUM_HEADS * FULL_HEAD_DIM * 2
    cols = HIDDEN_SIZE
    qpack = QPackFile(ROOT / "qwen35" / "qpack.int4.qpack")
    name = f"model.language_model.layers.{args.layer}.self_attn.q_proj.weight"
    lib = setup_lib()
    ptrs = []
    try:
        weight = copy_bytes_to_device(lib, qpack.read_tensor_bytes(name))
        x_values = [math.sin(i * 0.011 + token * 0.17) for token in range(args.batch) for i in range(cols)]
        x = copy_floats_to_device(lib, x_values)
        out = malloc_bytes(lib, args.batch * rows * 4)
        out_one = malloc_bytes(lib, rows * 4)
        ptrs.extend([weight, x, out, out_one])

        code = lib.qfast_bf16_gemv_batch_f32(weight, x, out, args.batch, rows, cols, 5)
        if code != 0:
            raise RuntimeError(f"batch warmup failed: {code}")
        start = time.perf_counter()
        code = lib.qfast_bf16_gemv_batch_f32(weight, x, out, args.batch, rows, cols, args.repeat)
        batch_seconds = time.perf_counter() - start
        if code != 0:
            raise RuntimeError(f"batch bench failed: {code}")

        for token in range(args.batch):
            code = lib.qfast_bf16_gemv_f32(weight, x + token * cols * 4, out_one, rows, cols, 1)
            if code != 0:
                raise RuntimeError(f"single warmup failed: {code}")
        start = time.perf_counter()
        for _ in range(args.repeat):
            for token in range(args.batch):
                code = lib.qfast_bf16_gemv_f32(weight, x + token * cols * 4, out_one, rows, cols, 1)
                if code != 0:
                    raise RuntimeError(f"single bench failed: {code}")
        single_seconds = time.perf_counter() - start
    finally:
        for ptr in reversed(ptrs):
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-bf16-gemv-batch-bench")
    print("layer:", args.layer)
    print("batch:", args.batch)
    print("repeat:", args.repeat)
    print("rows:", rows)
    print("cols:", cols)
    print("single_ms_per_token:", round(single_seconds * 1000 / (args.repeat * args.batch), 6))
    print("batch_ms_per_batch:", round(batch_seconds * 1000 / args.repeat, 6))
    print("batch_ms_per_token:", round(batch_seconds * 1000 / (args.repeat * args.batch), 6))
    print("speedup:", round(single_seconds / batch_seconds, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
