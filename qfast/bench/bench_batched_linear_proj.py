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
    lib.qfast_linear_attention_proj_batch_f32.argtypes = [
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
    ]
    lib.qfast_linear_attention_proj_batch_f32.restype = ctypes.c_int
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
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    args = parser.parse_args()
    qfast = QFastFile(ROOT / args.pack)
    lib = setup_lib()
    prefix = f"model.language_model.layers.{args.layer}.linear_attn"
    names = [
        f"{prefix}.in_proj_qkv.weight",
        f"{prefix}.in_proj_a.weight",
        f"{prefix}.in_proj_b.weight",
        f"{prefix}.in_proj_z.weight",
    ]
    channels = 8192
    v_flat = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    heads = LINEAR_VALUE_HEADS
    handles = []
    ptrs = []
    try:
        handles = [copy_bytes(lib, qfast.read_tensor_bytes(name)) for name in names]
        x = [
            math.sin(i * 0.013 + token * 0.17)
            for token in range(args.batch)
            for i in range(HIDDEN_SIZE)
        ]
        x_arr = (ctypes.c_float * len(x))(*x)
        x_ptr = lib.qfast_cuda_malloc_bytes(len(x) * 4)
        out_qkv = lib.qfast_cuda_malloc_bytes(args.batch * channels * 4)
        out_a = lib.qfast_cuda_malloc_bytes(args.batch * heads * 4)
        out_b = lib.qfast_cuda_malloc_bytes(args.batch * heads * 4)
        out_z = lib.qfast_cuda_malloc_bytes(args.batch * v_flat * 4)
        ptrs = [x_ptr, out_qkv, out_a, out_b, out_z]
        if not all(ptrs):
            raise RuntimeError("cuda malloc failed")
        if lib.qfast_cuda_copy_host_to_device(x_ptr, x_arr, len(x) * 4) != 0:
            raise RuntimeError("copy hidden batch failed")

        def run(repeat: int) -> None:
            code = lib.qfast_linear_attention_proj_batch_f32(
                handles[0],
                handles[1],
                handles[2],
                handles[3],
                x_ptr,
                out_qkv,
                out_a,
                out_b,
                out_z,
                args.batch,
                HIDDEN_SIZE,
                channels,
                v_flat,
                heads,
                repeat,
            )
            if code != 0:
                raise RuntimeError(f"batched projection failed: {code}")

        run(10)
        start = time.perf_counter()
        run(args.repeat)
        seconds = time.perf_counter() - start
    finally:
        for ptr in handles + ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-batched-linear-proj-bench")
    print("layer:", args.layer)
    print("batch:", args.batch)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_batch_projection_group:", round(seconds * 1000 / args.repeat, 6))
    print("ms_per_token_projection_group:", round(seconds * 1000 / (args.repeat * args.batch), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
