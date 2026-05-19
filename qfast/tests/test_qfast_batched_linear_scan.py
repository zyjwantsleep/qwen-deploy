from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35.pure.cuda_fixed_plan import (
    LINEAR_CHANNELS,
    LINEAR_CONV_KERNEL,
    LINEAR_KEY_DIM,
    LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS,
)
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def load_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    lib.qfast_linear_attention_scan_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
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
        ctypes.c_int,
    ]
    lib.qfast_linear_attention_scan_batch_f32.restype = ctypes.c_int
    return lib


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


def malloc_zero(lib, count: int):
    ptr = lib.qfast_cuda_malloc_bytes(count * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_memset_zero(ptr, count * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"memset failed: {code}")
    return ptr


def copy_out(lib, ptr, count: int) -> list[float]:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy out failed: {code}")
    return [float(arr[i]) for i in range(count)]


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def run_scan(lib, ptrs: dict[str, int], batch: int, repeat: int) -> None:
    code = lib.qfast_linear_attention_scan_batch_f32(
        ptrs["mixed"],
        ptrs["a"],
        ptrs["b"],
        ptrs["z"],
        ptrs["conv_weight"],
        ptrs["a_log"],
        ptrs["dt_bias"],
        ptrs["norm"],
        ptrs["conv_state"],
        ptrs["recurrent_state"],
        ptrs["conv_out"],
        ptrs["core"],
        batch,
        LINEAR_CHANNELS,
        LINEAR_VALUE_HEADS,
        LINEAR_KEY_DIM,
        LINEAR_VALUE_DIM,
        LINEAR_CONV_KERNEL,
        repeat,
    )
    if code != 0:
        raise RuntimeError(f"scan failed: {code}")


def main() -> int:
    batch = 4
    v_flat = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    layer = 0
    base = f"model.language_model.layers.{layer}.linear_attn"
    lib = load_lib()
    ptrs_batch: dict[str, int] = {}
    ptrs_seq: dict[str, int] = {}
    try:
        with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", ROOT / "qwen35" / "qpack.int4.qpack") as runtime:
            shared = {
                "conv_weight": runtime.conv_weight(f"{base}.conv1d.weight", LINEAR_CHANNELS, LINEAR_CONV_KERNEL),
                "a_log": runtime.vector(f"{base}.A_log", LINEAR_VALUE_HEADS),
                "dt_bias": runtime.vector(f"{base}.dt_bias", LINEAR_VALUE_HEADS),
                "norm": runtime.vector(f"{base}.norm.weight", LINEAR_VALUE_DIM),
            }
        mixed = [
            math.sin(i * 0.007 + token * 0.11)
            for token in range(batch)
            for i in range(LINEAR_CHANNELS)
        ]
        a = [math.sin(i * 0.19 + token * 0.03) for token in range(batch) for i in range(LINEAR_VALUE_HEADS)]
        b = [math.cos(i * 0.17 + token * 0.05) for token in range(batch) for i in range(LINEAR_VALUE_HEADS)]
        z = [math.sin(i * 0.009 + token * 0.07) for token in range(batch) for i in range(v_flat)]
        for target in (ptrs_batch, ptrs_seq):
            target["mixed"] = copy_floats(lib, mixed)
            target["a"] = copy_floats(lib, a)
            target["b"] = copy_floats(lib, b)
            target["z"] = copy_floats(lib, z)
            for name, values in shared.items():
                target[name] = copy_floats(lib, values)
            target["conv_state"] = malloc_zero(lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL)
            target["recurrent_state"] = malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM)
            target["conv_out"] = malloc_zero(lib, batch * LINEAR_CHANNELS)
            target["core"] = malloc_zero(lib, batch * v_flat)

        run_scan(lib, ptrs_batch, batch, 1)
        for token in range(batch):
            call_ptrs = dict(ptrs_seq)
            call_ptrs["mixed"] = ptrs_seq["mixed"] + token * LINEAR_CHANNELS * 4
            call_ptrs["a"] = ptrs_seq["a"] + token * LINEAR_VALUE_HEADS * 4
            call_ptrs["b"] = ptrs_seq["b"] + token * LINEAR_VALUE_HEADS * 4
            call_ptrs["z"] = ptrs_seq["z"] + token * v_flat * 4
            call_ptrs["conv_out"] = ptrs_seq["conv_out"] + token * LINEAR_CHANNELS * 4
            call_ptrs["core"] = ptrs_seq["core"] + token * v_flat * 4
            run_scan(lib, call_ptrs, 1, 1)

        batch_core = copy_out(lib, ptrs_batch["core"], batch * v_flat)
        seq_core = copy_out(lib, ptrs_seq["core"], batch * v_flat)
        err = max_abs_diff(batch_core, seq_core)
        print("mode: qfast-batched-linear-scan-test")
        print("batch:", batch)
        print("core_max_abs_err:", err)
        if err > 1e-6:
            raise SystemExit("batched linear scan mismatch")
        return 0
    finally:
        seen = set()
        for group in (ptrs_batch, ptrs_seq):
            for ptr in group.values():
                base_ptr = int(ptr)
                if base_ptr and base_ptr not in seen:
                    seen.add(base_ptr)
                    lib.qfast_cuda_free(ptr)


if __name__ == "__main__":
    raise SystemExit(main())
