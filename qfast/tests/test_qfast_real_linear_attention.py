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
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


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
    return lib


def copy_bytes_to_device(lib, payload: bytes):
    arr = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    ptr = lib.qfast_cuda_malloc_bytes(len(payload))
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(payload))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy bytes failed: {code}")
    return ptr


def qfast_matvec(lib, qfast: QFastFile, name: str, x: list[float]) -> list[float]:
    item = qfast.meta(name)
    rows, cols = item.shape
    if len(x) != cols:
        raise ValueError(f"{name}: x length mismatch")
    weight = dev_x = dev_out = None
    try:
        weight = copy_bytes_to_device(lib, qfast.read_tensor_bytes(name))
        x_arr = (ctypes.c_float * cols)(*x)
        dev_x = lib.qfast_cuda_malloc_bytes(cols * 4)
        dev_out = lib.qfast_cuda_malloc_bytes(rows * 4)
        if not dev_x or not dev_out:
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_cuda_copy_host_to_device(dev_x, x_arr, cols * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        code = lib.qfast_int4_tile8x64_gemv_f32(weight, dev_x, dev_out, rows, cols, 1)
        if code != 0:
            raise RuntimeError(f"qfast gemv failed: {code}")
        out_arr = (ctypes.c_float * rows)()
        code = lib.qfast_cuda_copy_device_to_host(out_arr, dev_out, rows * 4)
        if code != 0:
            raise RuntimeError(f"copy out failed: {code}")
        return [float(out_arr[i]) for i in range(rows)]
    finally:
        for ptr in [weight, dev_x, dev_out]:
            if ptr:
                lib.qfast_cuda_free(ptr)


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def main() -> int:
    layer = 0
    prefix = f"model.language_model.layers.{layer}.linear_attn"
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    lib = load_lib()
    hidden = [math.sin(i * 0.013) for i in range(HIDDEN_SIZE)]
    core_len = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
    core = [math.cos(i * 0.019) for i in range(core_len)]
    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", ROOT / "qwen35" / "qpack.int4.qpack") as runtime:
        expected = runtime.run_linear_attention_projections(layer, hidden)
        expected_out = runtime.run_linear_attention_out_proj(layer, core)

    checks = {
        "qkv": (
            expected["qkv"],
            qfast_matvec(lib, qfast, f"{prefix}.in_proj_qkv.weight", hidden),
        ),
        "a": (
            expected["a"],
            qfast_matvec(lib, qfast, f"{prefix}.in_proj_a.weight", hidden),
        ),
        "b": (
            expected["b"],
            qfast_matvec(lib, qfast, f"{prefix}.in_proj_b.weight", hidden),
        ),
        "z": (
            expected["z"],
            qfast_matvec(lib, qfast, f"{prefix}.in_proj_z.weight", hidden),
        ),
        "out": (
            expected_out,
            qfast_matvec(lib, qfast, f"{prefix}.out_proj.weight", core),
        ),
    }
    print("mode: qfast-real-linear-attention-test")
    print("layer:", layer)
    worst = 0.0
    for name, (ref, got) in checks.items():
        err = max_abs_diff(ref, got)
        worst = max(worst, err)
        print(f"{name}_max_abs_err:", err)
    if worst > 2e-4:
        raise SystemExit("qfast linear attention projection mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

