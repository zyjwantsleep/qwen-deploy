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


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def main() -> int:
    batch = 4
    layer = 0
    channels = 8192
    v_flat = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    heads = LINEAR_VALUE_HEADS
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    prefix = f"model.language_model.layers.{layer}.linear_attn"
    names = {
        "qkv": f"{prefix}.in_proj_qkv.weight",
        "a": f"{prefix}.in_proj_a.weight",
        "b": f"{prefix}.in_proj_b.weight",
        "z": f"{prefix}.in_proj_z.weight",
    }
    lib = load_lib()
    handles = []
    ptrs = []
    try:
        qkv_w = copy_bytes(lib, qfast.read_tensor_bytes(names["qkv"]))
        a_w = copy_bytes(lib, qfast.read_tensor_bytes(names["a"]))
        b_w = copy_bytes(lib, qfast.read_tensor_bytes(names["b"]))
        z_w = copy_bytes(lib, qfast.read_tensor_bytes(names["z"]))
        handles = [qkv_w, a_w, b_w, z_w]
        x_rows = [
            [math.sin(i * 0.013 + token * 0.17) for i in range(HIDDEN_SIZE)]
            for token in range(batch)
        ]
        x_flat = [v for row in x_rows for v in row]
        x_batch = copy_floats(lib, x_flat)
        out_qkv = lib.qfast_cuda_malloc_bytes(batch * channels * 4)
        out_a = lib.qfast_cuda_malloc_bytes(batch * heads * 4)
        out_b = lib.qfast_cuda_malloc_bytes(batch * heads * 4)
        out_z = lib.qfast_cuda_malloc_bytes(batch * v_flat * 4)
        ptrs = [x_batch, out_qkv, out_a, out_b, out_z]
        if not all(ptrs):
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_linear_attention_proj_batch_f32(
            qkv_w,
            a_w,
            b_w,
            z_w,
            x_batch,
            out_qkv,
            out_a,
            out_b,
            out_z,
            batch,
            HIDDEN_SIZE,
            channels,
            v_flat,
            heads,
            1,
        )
        if code != 0:
            raise RuntimeError(f"batched projection failed: {code}")

        got = {
            "qkv": copy_out(lib, out_qkv, batch * channels),
            "a": copy_out(lib, out_a, batch * heads),
            "b": copy_out(lib, out_b, batch * heads),
            "z": copy_out(lib, out_z, batch * v_flat),
        }
        specs = {
            "qkv": (qkv_w, channels),
            "a": (a_w, heads),
            "b": (b_w, heads),
            "z": (z_w, v_flat),
        }
        worst = 0.0
        for token, row in enumerate(x_rows):
            x_one = copy_floats(lib, row)
            ptrs.append(x_one)
            for name, (weight, rows) in specs.items():
                out_one = lib.qfast_cuda_malloc_bytes(rows * 4)
                ptrs.append(out_one)
                if not out_one:
                    raise RuntimeError("cuda malloc failed")
                code = lib.qfast_int4_tile8x64_gemv_f32(weight, x_one, out_one, rows, HIDDEN_SIZE, 1)
                if code != 0:
                    raise RuntimeError(f"single {name} failed: {code}")
                ref = copy_out(lib, out_one, rows)
                start = token * rows
                err = max_abs_diff(ref, got[name][start : start + rows])
                worst = max(worst, err)
                print(f"{name}_{token}_max_abs_err:", err)
        print("mode: qfast-batched-linear-proj-test")
        print("batch:", batch)
        print("worst_max_abs_err:", worst)
        if worst > 1e-6:
            raise SystemExit("batched linear projection mismatch")
        return 0
    finally:
        for ptr in handles + ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)


if __name__ == "__main__":
    raise SystemExit(main())
