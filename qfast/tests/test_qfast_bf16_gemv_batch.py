from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.tests.test_qfast_real_linear_layer import copy_bytes_to_device, copy_floats_to_device
from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, FULL_NUM_KV_HEADS, HIDDEN_SIZE, RMS_NORM_EPS
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime
from qwen35.pure.qpack_io import QPackFile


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
    lib.qfast_rms_norm_rows_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
    ]
    lib.qfast_rms_norm_rows_f32.restype = ctypes.c_int
    return lib


def copy_out(lib, ptr, count: int) -> list[float]:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy out failed: {code}")
    return [float(arr[i]) for i in range(count)]


def malloc_bytes(lib, bytes_count: int):
    ptr = lib.qfast_cuda_malloc_bytes(bytes_count)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    return ptr


def main() -> int:
    layer = 3
    batch = 4
    qpack = QPackFile(ROOT / "qwen35" / "qpack.int4.qpack")
    flat = FULL_NUM_HEADS * FULL_HEAD_DIM
    cases = [
        ("q_proj", HIDDEN_SIZE, FULL_NUM_HEADS * FULL_HEAD_DIM * 2),
        ("k_proj", HIDDEN_SIZE, FULL_NUM_KV_HEADS * FULL_HEAD_DIM),
        ("v_proj", HIDDEN_SIZE, FULL_NUM_KV_HEADS * FULL_HEAD_DIM),
        ("o_proj", flat, HIDDEN_SIZE),
    ]
    lib = load_lib()
    ptrs = []
    try:
        with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", ROOT / "qwen35" / "qpack.int4.qpack") as runtime:
            norm_weight = copy_floats_to_device(
                lib,
                runtime.vector(f"model.language_model.layers.{layer}.input_layernorm.weight", HIDDEN_SIZE),
            )
        x_values = [math.sin(i * 0.011 + token * 0.17) for token in range(batch) for i in range(HIDDEN_SIZE)]
        x = copy_floats_to_device(lib, x_values)
        norm = malloc_bytes(lib, batch * HIDDEN_SIZE * 4)
        partial = malloc_bytes(lib, batch * 8 * 4)
        ptrs.extend([x, norm_weight, norm, partial])
        code = lib.qfast_rms_norm_rows_f32(x, norm_weight, partial, norm, batch, HIDDEN_SIZE, RMS_NORM_EPS, 8)
        if code != 0:
            raise RuntimeError(f"batch rms norm failed: {code}")
        worst = 0.0
        for proj, cols, rows in cases:
            name = f"model.language_model.layers.{layer}.self_attn.{proj}.weight"
            weight = copy_bytes_to_device(lib, qpack.read_tensor_bytes(name))
            out = malloc_bytes(lib, batch * rows * 4)
            ptrs.extend([weight, out])
            if cols == HIDDEN_SIZE:
                x_batch = norm
            else:
                x_o_values = [math.cos(i * 0.013 + token * 0.23) for token in range(batch) for i in range(cols)]
                x_batch = copy_floats_to_device(lib, x_o_values)
                ptrs.append(x_batch)
            code = lib.qfast_bf16_gemv_batch_f32(weight, x_batch, out, batch, rows, cols, 1)
            if code != 0:
                raise RuntimeError(f"batch bf16 gemv failed for {proj}: {code}")
            got = copy_out(lib, out, batch * rows)
            for token in range(batch):
                out_one = malloc_bytes(lib, rows * 4)
                norm_one = malloc_bytes(lib, cols * 4)
                partial_one = malloc_bytes(lib, 8 * 4)
                ptrs.extend([out_one, norm_one, partial_one])
                if cols == HIDDEN_SIZE:
                    code = lib.qfast_rms_norm_rows_f32(
                        x + token * HIDDEN_SIZE * 4, norm_weight, partial_one, norm_one, 1, cols, RMS_NORM_EPS, 8
                    )
                    if code != 0:
                        raise RuntimeError(f"single rms norm failed for {proj}: {code}")
                else:
                    code = lib.qfast_cuda_copy_host_to_device(
                        norm_one,
                        (ctypes.c_float * cols)(*(math.cos(i * 0.013 + token * 0.23) for i in range(cols))),
                        cols * 4,
                    )
                    if code != 0:
                        raise RuntimeError(f"single x copy failed for {proj}: {code}")
                code = lib.qfast_bf16_gemv_f32(weight, norm_one, out_one, rows, cols, 1)
                if code != 0:
                    raise RuntimeError(f"single bf16 gemv failed for {proj}: {code}")
                ref = copy_out(lib, out_one, rows)
                start = token * rows
                err = max(abs(a - b) for a, b in zip(ref, got[start : start + rows]))
                worst = max(worst, err)
                print(f"{proj}_token_{token}_max_abs_err:", err)
        print("mode: qfast-bf16-gemv-batch-test")
        print("batch:", batch)
        print("worst_max_abs_err:", worst)
        if worst > 1e-6:
            raise SystemExit("bf16 batch gemv mismatch")
        return 0
    finally:
        for ptr in reversed(ptrs):
            if ptr:
                lib.qfast_cuda_free(ptr)


if __name__ == "__main__":
    raise SystemExit(main())
