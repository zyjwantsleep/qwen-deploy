from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "qfast" / "libqfast_kernels.so"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.tests.test_int4_tile8x64_gemv import cpu_ref, pack_tile8x64


def _copy_to_device(lib, data, nbytes: int):
    ptr = lib.qfast_cuda_malloc_bytes(nbytes)
    assert ptr
    assert lib.qfast_cuda_copy_host_to_device(ptr, data, nbytes) == 0
    return ptr


def test_int4_embedding_lookup_and_logits_argmax() -> None:
    assert LIB.exists(), "run: NVCC=/usr/local/cuda/bin/nvcc bash qfast/build_cuda.sh"
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    lib.qfast_embedding_lookup_int4_tile8x64_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_embedding_lookup_int4_tile8x64_f32.restype = ctypes.c_int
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

    rows, cols = 17, 130
    col_groups = (cols + 63) // 64
    q = [[((r * 13 + c * 7) % 16) - 8 for c in range(cols)] for r in range(rows)]
    scales = [[0.03 + 0.001 * ((r + g) % 5) for g in range(col_groups)] for r in range(rows)]
    x = [math.sin(i * 0.13) for i in range(cols)]
    norm_weight = [0.01 * math.cos(i * 0.17) for i in range(cols)]
    packed = pack_tile8x64(q, scales, rows, cols)

    row_id = 5
    expected_row = [q[row_id][c] * scales[row_id][c // 64] for c in range(cols)]
    ss = sum(v * v for v in x)
    inv_rms = 1.0 / math.sqrt(ss / cols + 1.0e-6)
    normed = [x[i] * inv_rms * (1.0 + norm_weight[i]) for i in range(cols)]
    expected_logits = cpu_ref(q, scales, normed, rows, cols)
    expected_index = max(range(rows), key=lambda i: expected_logits[i])

    packed_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
    x_arr = (ctypes.c_float * cols)(*x)
    norm_arr = (ctypes.c_float * cols)(*norm_weight)
    row_arr = (ctypes.c_float * cols)()
    index = ctypes.c_int(-1)
    value = ctypes.c_float(0.0)

    ptrs = []
    try:
        dev_packed = _copy_to_device(lib, packed_arr, len(packed))
        dev_x = _copy_to_device(lib, x_arr, cols * 4)
        dev_norm_weight = _copy_to_device(lib, norm_arr, cols * 4)
        dev_row = lib.qfast_cuda_malloc_bytes(cols * 4)
        dev_norm = lib.qfast_cuda_malloc_bytes(cols * 4)
        dev_partial = lib.qfast_cuda_malloc_bytes(8 * 4)
        dev_block_values = lib.qfast_cuda_malloc_bytes(rows * 4)
        dev_block_indices = lib.qfast_cuda_malloc_bytes(4 * 4)
        dev_best_value = lib.qfast_cuda_malloc_bytes(4)
        dev_best_index = lib.qfast_cuda_malloc_bytes(4)
        ptrs.extend(
            [
                dev_packed,
                dev_x,
                dev_norm_weight,
                dev_row,
                dev_norm,
                dev_partial,
                dev_block_values,
                dev_block_indices,
                dev_best_value,
                dev_best_index,
            ]
        )
        assert all(ptrs)

        assert lib.qfast_embedding_lookup_int4_tile8x64_f32(dev_packed, row_id, dev_row, rows, cols) == 0
        assert lib.qfast_cuda_copy_device_to_host(row_arr, dev_row, cols * 4) == 0
        got_row = [float(row_arr[i]) for i in range(cols)]
        assert max(abs(a - b) for a, b in zip(expected_row, got_row)) < 2e-4

        code = lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32(
            dev_packed,
            dev_norm_weight,
            dev_x,
            dev_norm,
            dev_partial,
            dev_block_values,
            dev_block_indices,
            dev_best_value,
            dev_best_index,
            rows,
            cols,
            4,
            ctypes.byref(index),
            ctypes.byref(value),
            1.0e-6,
        )
        assert code == 0
        assert int(index.value) == expected_index
        max_value_err = abs(float(value.value) - expected_logits[expected_index])
        assert max_value_err < 3e-4, (float(value.value), expected_logits[expected_index], max_value_err)
    finally:
        for ptr in reversed(ptrs):
            if ptr:
                lib.qfast_cuda_free(ptr)


if __name__ == "__main__":
    test_int4_embedding_lookup_and_logits_argmax()
    print("int4 logits test passed")
