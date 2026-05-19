#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import math
import struct
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "qfast" / "libqfast_kernels.so"


def f32_to_f16_bits(value: float) -> int:
    return int.from_bytes(struct.pack("<e", value), "little")


def pack_tile8x64(rows: int, cols: int) -> bytes:
    col_groups = (cols + 63) // 64
    row_tiles = (rows + 7) // 8
    out = bytearray(col_groups * row_tiles * 272)
    for group in range(col_groups):
        for row_tile in range(row_tiles):
            tile_offset = (group * row_tiles + row_tile) * 272
            for r in range(8):
                row = row_tile * 8 + r
                row_offset = tile_offset + r * 34
                scale_bits = f32_to_f16_bits(0.03125)
                out[row_offset] = scale_bits & 0xff
                out[row_offset + 1] = (scale_bits >> 8) & 0xff
                for i in range(32):
                    c0 = group * 64 + i * 2
                    c1 = c0 + 1
                    v0 = ((row * 13 + c0 * 7) % 16) & 0x0F if row < rows and c0 < cols else 0
                    v1 = ((row * 13 + c1 * 7) % 16) & 0x0F if row < rows and c1 < cols else 0
                    out[row_offset + 2 + i] = v0 | (v1 << 4)
    return bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=9216)
    parser.add_argument("--cols", type=int, default=2560)
    parser.add_argument("--repeat", type=int, default=200)
    args = parser.parse_args()
    if not LIB.exists():
        raise SystemExit("missing qfast/libqfast_kernels.so; run qfast/build_cuda.sh")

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

    packed = pack_tile8x64(args.rows, args.cols)
    x = [math.sin(i * 0.01) for i in range(args.cols)]
    packed_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
    x_arr = (ctypes.c_float * args.cols)(*x)

    dev_packed = lib.qfast_cuda_malloc_bytes(len(packed))
    dev_x = lib.qfast_cuda_malloc_bytes(args.cols * 4)
    dev_out = lib.qfast_cuda_malloc_bytes(args.rows * 4)
    try:
        if not dev_packed or not dev_x or not dev_out:
            raise SystemExit("cuda malloc failed")
        code = lib.qfast_cuda_copy_host_to_device(dev_packed, packed_arr, len(packed))
        if code != 0:
            raise SystemExit(f"copy packed failed: {code}")
        code = lib.qfast_cuda_copy_host_to_device(dev_x, x_arr, args.cols * 4)
        if code != 0:
            raise SystemExit(f"copy x failed: {code}")

        code = lib.qfast_int4_tile8x64_gemv_f32(dev_packed, dev_x, dev_out, args.rows, args.cols, 10)
        if code != 0:
            raise SystemExit(f"warmup failed: {code}")
        start = time.perf_counter()
        code = lib.qfast_int4_tile8x64_gemv_f32(dev_packed, dev_x, dev_out, args.rows, args.cols, args.repeat)
        seconds = time.perf_counter() - start
        if code != 0:
            raise SystemExit(f"kernel failed: {code}")
    finally:
        lib.qfast_cuda_free(dev_packed)
        lib.qfast_cuda_free(dev_x)
        lib.qfast_cuda_free(dev_out)

    print("mode: qfast-int4-tile8x64-gemv-bench")
    print("rows:", args.rows)
    print("cols:", args.cols)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_gemv:", round(seconds * 1000 / args.repeat, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

