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
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, LINEAR_VALUE_DIM, LINEAR_VALUE_HEADS


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_batch_f32.restype = ctypes.c_int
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=300)
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    args = parser.parse_args()
    rows = HIDDEN_SIZE
    cols = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    qfast = QFastFile(ROOT / args.pack)
    name = f"model.language_model.layers.{args.layer}.linear_attn.out_proj.weight"
    lib = setup_lib()
    ptrs = []
    try:
        weight = copy_bytes(lib, qfast.read_tensor_bytes(name))
        x_values = [math.sin(i * 0.017 + token * 0.13) for token in range(args.batch) for i in range(cols)]
        x_arr = (ctypes.c_float * len(x_values))(*x_values)
        x = lib.qfast_cuda_malloc_bytes(len(x_values) * 4)
        out = lib.qfast_cuda_malloc_bytes(args.batch * rows * 4)
        ptrs = [weight, x, out]
        if not x or not out:
            raise RuntimeError("cuda malloc failed")
        if lib.qfast_cuda_copy_host_to_device(x, x_arr, len(x_values) * 4) != 0:
            raise RuntimeError("copy input failed")

        def run(repeat: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_batch_f32(weight, x, out, args.batch, rows, cols, repeat)
            if code != 0:
                raise RuntimeError(f"batch gemv failed: {code}")

        run(10)
        start = time.perf_counter()
        run(args.repeat)
        seconds = time.perf_counter() - start
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-gemv-batch-bench")
    print("layer:", args.layer)
    print("batch:", args.batch)
    print("repeat:", args.repeat)
    print("rows:", rows)
    print("cols:", cols)
    print("seconds:", round(seconds, 6))
    print("ms_per_batch_gemv:", round(seconds * 1000 / args.repeat, 6))
    print("ms_per_token_gemv:", round(seconds * 1000 / (args.repeat * args.batch), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
