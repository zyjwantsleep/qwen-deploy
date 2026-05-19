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
    lib.qfast_int4_tile8x64_mlp_f32.argtypes = [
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
    ]
    lib.qfast_int4_tile8x64_mlp_f32.restype = ctypes.c_int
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


def main() -> int:
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    layer = 0
    prefix = f"model.language_model.layers.{layer}.mlp"
    hidden = [math.sin(i * 0.017) for i in range(HIDDEN_SIZE)]
    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as runtime:
        expected = runtime.run_mlp_layer(layer, hidden)

    lib = load_lib()
    gate = up = down = dev_x = scratch_gate = scratch_up = scratch_mid = dev_out = None
    try:
        gate = copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{prefix}.gate_proj.weight"))
        up = copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{prefix}.up_proj.weight"))
        down = copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{prefix}.down_proj.weight"))
        x_arr = (ctypes.c_float * HIDDEN_SIZE)(*hidden)
        dev_x = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        scratch_gate = lib.qfast_cuda_malloc_bytes(INTERMEDIATE_SIZE * 4)
        scratch_up = lib.qfast_cuda_malloc_bytes(INTERMEDIATE_SIZE * 4)
        scratch_mid = lib.qfast_cuda_malloc_bytes(INTERMEDIATE_SIZE * 4)
        dev_out = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        if not all([dev_x, scratch_gate, scratch_up, scratch_mid, dev_out]):
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_cuda_copy_host_to_device(dev_x, x_arr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        code = lib.qfast_int4_tile8x64_mlp_f32(
            gate,
            up,
            down,
            dev_x,
            scratch_gate,
            scratch_up,
            scratch_mid,
            dev_out,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            1,
        )
        if code != 0:
            raise RuntimeError(f"qfast mlp failed: {code}")
        out_arr = (ctypes.c_float * HIDDEN_SIZE)()
        code = lib.qfast_cuda_copy_device_to_host(out_arr, dev_out, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy out failed: {code}")
    finally:
        for ptr in [gate, up, down, dev_x, scratch_gate, scratch_up, scratch_mid, dev_out]:
            if ptr:
                lib.qfast_cuda_free(ptr)

    got = [float(out_arr[i]) for i in range(HIDDEN_SIZE)]
    max_abs = max(abs(a - b) for a, b in zip(expected, got))
    print("mode: qfast-real-mlp-test")
    print("layer:", layer)
    print("max_abs_err:", max_abs)
    if max_abs > 2e-4:
        raise SystemExit("qfast real mlp mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

