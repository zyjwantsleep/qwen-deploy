#!/usr/bin/env python3
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, INTERMEDIATE_SIZE


def main() -> int:
    lib = ctypes.CDLL(str(ROOT / "qfast" / "libqfast_kernels.so"))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    for fn in ["qfast_int4_tile8x64_gemv_f32", "qfast_int4_tile8x64_gemv_warpgroup_f32"]:
        getattr(lib, fn).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        getattr(lib, fn).restype = ctypes.c_int

    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    tests = [
        ("gate", "model.language_model.layers.0.mlp.gate_proj.weight", INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ("down", "model.language_model.layers.0.mlp.down_proj.weight", HIDDEN_SIZE, INTERMEDIATE_SIZE),
    ]

    results = []
    for name, weight_name, rows, cols in tests:
        weight = qfast.read_tensor_bytes(weight_name)
        weight_ptr = lib.qfast_cuda_malloc_bytes(len(weight))
        assert weight_ptr
        weight_arr = (ctypes.c_uint8 * len(weight)).from_buffer_copy(weight)
        assert lib.qfast_cuda_copy_host_to_device(weight_ptr, weight_arr, len(weight)) == 0

        x_vals = [math.sin(i * (0.017 if name == "gate" else 0.019)) for i in range(cols)]
        x_arr = (ctypes.c_float * cols)(*x_vals)
        x_ptr = lib.qfast_cuda_malloc_bytes(cols * 4)
        out0_ptr = lib.qfast_cuda_malloc_bytes(rows * 4)
        out1_ptr = lib.qfast_cuda_malloc_bytes(rows * 4)
        assert x_ptr and out0_ptr and out1_ptr
        assert lib.qfast_cuda_copy_host_to_device(x_ptr, x_arr, cols * 4) == 0
        assert lib.qfast_int4_tile8x64_gemv_f32(weight_ptr, x_ptr, out0_ptr, rows, cols, 1) == 0
        assert lib.qfast_int4_tile8x64_gemv_warpgroup_f32(weight_ptr, x_ptr, out1_ptr, rows, cols, 1) == 0
        out0 = (ctypes.c_float * rows)()
        out1 = (ctypes.c_float * rows)()
        assert lib.qfast_cuda_copy_device_to_host(out0, out0_ptr, rows * 4) == 0
        assert lib.qfast_cuda_copy_device_to_host(out1, out1_ptr, rows * 4) == 0

        max_abs = 0.0
        max_rel = 0.0
        max_idx = 0
        for i, (a, b) in enumerate(zip(out0, out1)):
            abs_err = abs(a - b)
            rel_err = abs_err / max(abs(a), abs(b), 1e-6)
            if abs_err > max_abs:
                max_abs = abs_err
                max_idx = i
            if rel_err > max_rel:
                max_rel = rel_err
        results.append((name, max_abs, max_rel, max_idx, float(out0[max_idx]), float(out1[max_idx])))

        for ptr in [weight_ptr, x_ptr, out0_ptr, out1_ptr]:
            lib.qfast_cuda_free(ptr)

    for name, max_abs, max_rel, idx, a, b in results:
        print(f"{name}: max_abs={max_abs:.6g} max_rel={max_rel:.6g} idx={idx} baseline={a:.6g} warpgroup={b:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
