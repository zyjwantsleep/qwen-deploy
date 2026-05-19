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
    lib.qfast_int4_tile8x64_mlp_batch_f32.argtypes = [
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
    ]
    lib.qfast_int4_tile8x64_mlp_batch_f32.restype = ctypes.c_int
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
    batch = 4
    layer = 0
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    prefix = f"model.language_model.layers.{layer}.mlp"
    inputs = [
        [math.sin(i * 0.017 + row * 0.13) for i in range(HIDDEN_SIZE)]
        for row in range(batch)
    ]

    lib = load_lib()
    gate = up = down = dev_batch = dev_mid = dev_batch_out = None
    dev_single = scratch_gate = scratch_up = scratch_mid = dev_single_out = None
    try:
        gate = copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{prefix}.gate_proj.weight"))
        up = copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{prefix}.up_proj.weight"))
        down = copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{prefix}.down_proj.weight"))
        flat = [v for row in inputs for v in row]
        batch_arr = (ctypes.c_float * (batch * HIDDEN_SIZE))(*flat)
        dev_batch = lib.qfast_cuda_malloc_bytes(batch * HIDDEN_SIZE * 4)
        dev_mid = lib.qfast_cuda_malloc_bytes(batch * INTERMEDIATE_SIZE * 4)
        dev_batch_out = lib.qfast_cuda_malloc_bytes(batch * HIDDEN_SIZE * 4)
        dev_single = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        scratch_gate = lib.qfast_cuda_malloc_bytes(INTERMEDIATE_SIZE * 4)
        scratch_up = lib.qfast_cuda_malloc_bytes(INTERMEDIATE_SIZE * 4)
        scratch_mid = lib.qfast_cuda_malloc_bytes(INTERMEDIATE_SIZE * 4)
        dev_single_out = lib.qfast_cuda_malloc_bytes(HIDDEN_SIZE * 4)
        ptrs = [dev_batch, dev_mid, dev_batch_out, dev_single, scratch_gate, scratch_up, scratch_mid, dev_single_out]
        if not all(ptrs):
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_cuda_copy_host_to_device(dev_batch, batch_arr, batch * HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy batch failed: {code}")
        code = lib.qfast_int4_tile8x64_mlp_batch_f32(
            gate, up, down, dev_batch, dev_mid, dev_batch_out,
            batch, HIDDEN_SIZE, INTERMEDIATE_SIZE, 1,
        )
        if code != 0:
            raise RuntimeError(f"batch mlp failed: {code}")
        batch_out = (ctypes.c_float * (batch * HIDDEN_SIZE))()
        code = lib.qfast_cuda_copy_device_to_host(batch_out, dev_batch_out, batch * HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy batch out failed: {code}")

        max_abs = 0.0
        for row, hidden in enumerate(inputs):
            arr = (ctypes.c_float * HIDDEN_SIZE)(*hidden)
            code = lib.qfast_cuda_copy_host_to_device(dev_single, arr, HIDDEN_SIZE * 4)
            if code != 0:
                raise RuntimeError(f"copy single failed: {code}")
            code = lib.qfast_int4_tile8x64_mlp_f32(
                gate, up, down, dev_single, scratch_gate, scratch_up, scratch_mid, dev_single_out,
                HIDDEN_SIZE, INTERMEDIATE_SIZE, 1,
            )
            if code != 0:
                raise RuntimeError(f"single mlp failed: {code}")
            single_out = (ctypes.c_float * HIDDEN_SIZE)()
            code = lib.qfast_cuda_copy_device_to_host(single_out, dev_single_out, HIDDEN_SIZE * 4)
            if code != 0:
                raise RuntimeError(f"copy single out failed: {code}")
            for i in range(HIDDEN_SIZE):
                max_abs = max(max_abs, abs(float(single_out[i]) - float(batch_out[row * HIDDEN_SIZE + i])))
    finally:
        for ptr in [gate, up, down, dev_batch, dev_mid, dev_batch_out, dev_single, scratch_gate, scratch_up, scratch_mid, dev_single_out]:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-batched-mlp-test")
    print("batch:", batch)
    print("max_abs_err:", max_abs)
    if max_abs > 1e-6:
        raise SystemExit("qfast batched mlp mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
