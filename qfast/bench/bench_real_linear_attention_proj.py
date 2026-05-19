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
    lib.qfast_int4_tile8x64_gemv_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_f32.restype = ctypes.c_int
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
    parser.add_argument("--repeat", type=int, default=300)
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
        f"{prefix}.out_proj.weight",
    ]
    handles = []
    x_hidden = None
    x_core = None
    outs = []
    try:
        handles = [copy_bytes(lib, qfast.read_tensor_bytes(name)) for name in names]
        hidden = [math.sin(i * 0.013) for i in range(HIDDEN_SIZE)]
        core_len = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
        core = [math.cos(i * 0.019) for i in range(core_len)]
        hidden_arr = (ctypes.c_float * HIDDEN_SIZE)(*hidden)
        core_arr = (ctypes.c_float * core_len)(*core)
        x_hidden = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        x_core = lib.qfast_cuda_malloc_bytes(core_len * 4)
        if not x_hidden or not x_core:
            raise RuntimeError("cuda malloc failed")
        if lib.qfast_cuda_copy_host_to_device(x_hidden, hidden_arr, HIDDEN_SIZE * 4) != 0:
            raise RuntimeError("copy hidden failed")
        if lib.qfast_cuda_copy_host_to_device(x_core, core_arr, core_len * 4) != 0:
            raise RuntimeError("copy core failed")
        for name in names:
            rows, _ = qfast.meta(name).shape
            ptr = lib.qfast_cuda_malloc_bytes(rows * 4)
            if not ptr:
                raise RuntimeError("cuda malloc failed")
            outs.append(ptr)

        def run_once(repeat: int) -> None:
            specs = [
                (0, x_hidden, outs[0], 8192, HIDDEN_SIZE),
                (1, x_hidden, outs[1], 32, HIDDEN_SIZE),
                (2, x_hidden, outs[2], 32, HIDDEN_SIZE),
                (3, x_hidden, outs[3], core_len, HIDDEN_SIZE),
                (4, x_core, outs[4], HIDDEN_SIZE, core_len),
            ]
            for idx, x_ptr, out_ptr, rows, cols in specs:
                code = lib.qfast_int4_tile8x64_gemv_f32(handles[idx], x_ptr, out_ptr, rows, cols, repeat)
                if code != 0:
                    raise RuntimeError(f"gemv {idx} failed: {code}")

        run_once(10)
        start = time.perf_counter()
        run_once(args.repeat)
        seconds = time.perf_counter() - start
    finally:
        for ptr in handles + [x_hidden, x_core] + outs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-real-linear-attention-proj-bench")
    print("layer:", args.layer)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_projection_group:", round(seconds * 1000 / args.repeat, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

