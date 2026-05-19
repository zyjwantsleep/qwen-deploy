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
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, INTERMEDIATE_SIZE


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_mlp_batch_f32.argtypes = [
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
    ]
    lib.qfast_int4_tile8x64_mlp_batch_f32.restype = ctypes.c_int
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
    prefix = f"model.language_model.layers.{args.layer}.mlp"
    gate = up = down = dev_x = scratch_mid = dev_out = None
    try:
        gate = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.gate_proj.weight"))
        up = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.up_proj.weight"))
        down = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.down_proj.weight"))
        values = [
            math.sin(i * 0.017 + row * 0.13)
            for row in range(args.batch)
            for i in range(HIDDEN_SIZE)
        ]
        x_arr = (ctypes.c_float * (args.batch * HIDDEN_SIZE))(*values)
        dev_x = lib.qfast_cuda_malloc_bytes(args.batch * HIDDEN_SIZE * 4)
        scratch_mid = lib.qfast_cuda_malloc_bytes(args.batch * INTERMEDIATE_SIZE * 4)
        dev_out = lib.qfast_cuda_malloc_bytes(args.batch * HIDDEN_SIZE * 4)
        if not all([dev_x, scratch_mid, dev_out]):
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_cuda_copy_host_to_device(dev_x, x_arr, args.batch * HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        code = lib.qfast_int4_tile8x64_mlp_batch_f32(
            gate, up, down, dev_x, scratch_mid, dev_out,
            args.batch, HIDDEN_SIZE, INTERMEDIATE_SIZE, 5,
        )
        if code != 0:
            raise RuntimeError(f"warmup failed: {code}")
        start = time.perf_counter()
        code = lib.qfast_int4_tile8x64_mlp_batch_f32(
            gate, up, down, dev_x, scratch_mid, dev_out,
            args.batch, HIDDEN_SIZE, INTERMEDIATE_SIZE, args.repeat,
        )
        seconds = time.perf_counter() - start
        if code != 0:
            raise RuntimeError(f"batch mlp failed: {code}")
    finally:
        for ptr in [gate, up, down, dev_x, scratch_mid, dev_out]:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-batched-mlp-bench")
    print("layer:", args.layer)
    print("batch:", args.batch)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_batch_mlp:", round(seconds * 1000 / args.repeat, 6))
    print("ms_per_token_mlp:", round(seconds * 1000 / (args.repeat * args.batch), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
