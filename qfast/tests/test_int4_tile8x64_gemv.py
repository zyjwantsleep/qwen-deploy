from __future__ import annotations

import ctypes
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "qfast" / "libqfast_kernels.so"


def f32_to_f16_bits(value: float) -> int:
    import struct

    return int.from_bytes(struct.pack("<e", value), "little")


def pack_tile8x64(q: list[list[int]], scales: list[list[float]], rows: int, cols: int) -> bytes:
    col_groups = (cols + 63) // 64
    row_tiles = (rows + 7) // 8
    out = bytearray(col_groups * row_tiles * 272)
    for group in range(col_groups):
        for row_tile in range(row_tiles):
            tile_offset = (group * row_tiles + row_tile) * 272
            for r in range(8):
                row = row_tile * 8 + r
                row_offset = tile_offset + r * 34
                scale = scales[row][group] if row < rows else 1.0
                scale_bits = f32_to_f16_bits(scale)
                out[row_offset] = scale_bits & 0xff
                out[row_offset + 1] = (scale_bits >> 8) & 0xff
                for i in range(32):
                    c0 = group * 64 + i * 2
                    c1 = c0 + 1
                    v0 = q[row][c0] if row < rows and c0 < cols else 0
                    v1 = q[row][c1] if row < rows and c1 < cols else 0
                    out[row_offset + 2 + i] = (v0 & 0x0F) | ((v1 & 0x0F) << 4)
    return bytes(out)


def cpu_ref(q: list[list[int]], scales: list[list[float]], x: list[float], rows: int, cols: int) -> list[float]:
    out = []
    for r in range(rows):
        total = 0.0
        for c in range(cols):
            total += q[r][c] * scales[r][c // 64] * x[c]
        out.append(total)
    return out


def test_int4_tile8x64_gemv_matches_cpu() -> None:
    assert LIB.exists(), "run: NVCC=/usr/local/cuda/bin/nvcc bash qfast/build_cuda.sh"
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_splitk_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_splitk_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_multiwarp_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_multiwarp_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_multirow_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_multirow_f32.restype = ctypes.c_int

    rows, cols = 17, 257
    col_groups = (cols + 63) // 64
    q = [[((r * 13 + c * 7) % 16) - 8 for c in range(cols)] for r in range(rows)]
    scales = [[0.03 + 0.001 * ((r + g) % 5) for g in range(col_groups)] for r in range(rows)]
    x = [math.sin(i * 0.13) for i in range(cols)]
    packed = pack_tile8x64(q, scales, rows, cols)
    expected = cpu_ref(q, scales, x, rows, cols)

    packed_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
    x_arr = (ctypes.c_float * cols)(*x)
    out_arr = (ctypes.c_float * rows)()
    split_arr = (ctypes.c_float * rows)()
    multi_arr = (ctypes.c_float * rows)()
    multirow_results: list[tuple[int, int, list[float]]] = []

    dev_packed = lib.qfast_cuda_malloc_bytes(len(packed))
    dev_x = lib.qfast_cuda_malloc_bytes(cols * 4)
    dev_out = lib.qfast_cuda_malloc_bytes(rows * 4)
    dev_split = lib.qfast_cuda_malloc_bytes(rows * 4)
    dev_multi = lib.qfast_cuda_malloc_bytes(rows * 4)
    dev_multirow = lib.qfast_cuda_malloc_bytes(rows * 4)
    dev_partials = lib.qfast_cuda_malloc_bytes(rows * 4 * 4)
    try:
        assert dev_packed
        assert dev_x
        assert dev_out
        assert dev_split
        assert dev_multi
        assert dev_multirow
        assert dev_partials
        assert lib.qfast_cuda_copy_host_to_device(dev_packed, packed_arr, len(packed)) == 0
        assert lib.qfast_cuda_copy_host_to_device(dev_x, x_arr, cols * 4) == 0
        assert lib.qfast_int4_tile8x64_gemv_f32(dev_packed, dev_x, dev_out, rows, cols, 1) == 0
        assert lib.qfast_int4_tile8x64_gemv_multiwarp_f32(dev_packed, dev_x, dev_multi, rows, cols, 4, 1) == 0
        for rows_per_block, warps_per_row in ((2, 2), (2, 4), (4, 2), (4, 4)):
            multirow_arr = (ctypes.c_float * rows)()
            assert lib.qfast_int4_tile8x64_gemv_multirow_f32(
                dev_packed, dev_x, dev_multirow, rows, cols, rows_per_block, warps_per_row, 1
            ) == 0
            assert lib.qfast_cuda_copy_device_to_host(multirow_arr, dev_multirow, rows * 4) == 0
            multirow_results.append(
                (rows_per_block, warps_per_row, [float(multirow_arr[i]) for i in range(rows)])
            )
        assert lib.qfast_int4_tile8x64_gemv_splitk_f32(
            dev_packed, dev_x, dev_split, dev_partials, rows, cols, 4, 1
        ) == 0
        assert lib.qfast_cuda_copy_device_to_host(out_arr, dev_out, rows * 4) == 0
        assert lib.qfast_cuda_copy_device_to_host(multi_arr, dev_multi, rows * 4) == 0
        assert lib.qfast_cuda_copy_device_to_host(split_arr, dev_split, rows * 4) == 0
    finally:
        lib.qfast_cuda_free(dev_packed)
        lib.qfast_cuda_free(dev_x)
        lib.qfast_cuda_free(dev_out)
        lib.qfast_cuda_free(dev_split)
        lib.qfast_cuda_free(dev_multi)
        lib.qfast_cuda_free(dev_multirow)
        lib.qfast_cuda_free(dev_partials)

    got = [float(out_arr[i]) for i in range(rows)]
    multi_got = [float(multi_arr[i]) for i in range(rows)]
    split_got = [float(split_arr[i]) for i in range(rows)]
    max_abs = max(abs(a - b) for a, b in zip(expected, got))
    assert max_abs < 2e-4
    multi_max_abs = max(abs(a - b) for a, b in zip(got, multi_got))
    assert multi_max_abs < 2e-4
    for rows_per_block, warps_per_row, multirow_got in multirow_results:
        multirow_max_abs = max(abs(a - b) for a, b in zip(got, multirow_got))
        assert multirow_max_abs < 2e-4, (rows_per_block, warps_per_row, multirow_max_abs)
    split_max_abs = max(abs(a - b) for a, b in zip(got, split_got))
    assert split_max_abs < 2e-4


if __name__ == "__main__":
    test_int4_tile8x64_gemv_matches_cpu()
    print("tile8x64 test passed")
