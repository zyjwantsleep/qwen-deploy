from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, LINEAR_VALUE_DIM, LINEAR_VALUE_HEADS


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def load_lib():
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


def copy_out(lib, ptr, count: int) -> list[float]:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy out failed: {code}")
    return [float(arr[i]) for i in range(count)]


def main() -> int:
    batch = 4
    rows = HIDDEN_SIZE
    cols = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    name = "model.language_model.layers.0.linear_attn.out_proj.weight"
    lib = load_lib()
    ptrs = []
    try:
        weight = copy_bytes(lib, qfast.read_tensor_bytes(name))
        x_values = [math.sin(i * 0.017 + token * 0.13) for token in range(batch) for i in range(cols)]
        x_batch = copy_floats(lib, x_values)
        out_batch = lib.qfast_cuda_malloc_bytes(batch * rows * 4)
        ptrs = [weight, x_batch, out_batch]
        if not out_batch:
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_int4_tile8x64_gemv_batch_f32(weight, x_batch, out_batch, batch, rows, cols, 1)
        if code != 0:
            raise RuntimeError(f"batch gemv failed: {code}")
        got = copy_out(lib, out_batch, batch * rows)
        worst = 0.0
        for token in range(batch):
            x_one = x_batch + token * cols * 4
            out_one = lib.qfast_cuda_malloc_bytes(rows * 4)
            ptrs.append(out_one)
            if not out_one:
                raise RuntimeError("cuda malloc failed")
            code = lib.qfast_int4_tile8x64_gemv_f32(weight, x_one, out_one, rows, cols, 1)
            if code != 0:
                raise RuntimeError(f"single gemv failed: {code}")
            ref = copy_out(lib, out_one, rows)
            start = token * rows
            err = max(abs(a - b) for a, b in zip(ref, got[start : start + rows]))
            worst = max(worst, err)
            print(f"token_{token}_max_abs_err:", err)
        print("mode: qfast-gemv-batch-test")
        print("batch:", batch)
        print("worst_max_abs_err:", worst)
        if worst > 1e-6:
            raise SystemExit("batch gemv mismatch")
        return 0
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)


if __name__ == "__main__":
    raise SystemExit(main())
