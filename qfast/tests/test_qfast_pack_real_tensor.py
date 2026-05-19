from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.qpack_io import QPackFile


QFAST_LIB = ROOT / "qfast" / "libqfast_kernels.so"
QWEN35_LIB = ROOT / "qwen35" / "kernels" / "libqwen35cuda.so"


def main() -> int:
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    qfast_path = ROOT / "qfast" / "qwen35_4b.qfast"
    tensor_name = "model.language_model.layers.0.mlp.gate_proj.weight"
    qpack = QPackFile(qpack_path)
    qfast = QFastFile(qfast_path)
    qpack_item = qpack.meta(tensor_name)
    qfast_item = qfast.meta(tensor_name)
    rows, cols = qfast_item.shape

    with qpack.path.open("rb") as f:
        f.seek(qpack.data_offset + qpack_item.payload_offset)
        rowmajor = f.read(qpack_item.payload_size)
    tiled = qfast.read_tensor_bytes(tensor_name)
    x = [math.sin(i * 0.011) for i in range(cols)]
    x_arr = (ctypes.c_float * cols)(*x)

    qlib = ctypes.CDLL(str(QWEN35_LIB))
    qlib.cuda_create_int4_block64_matrix_handle.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    qlib.cuda_create_int4_block64_matrix_handle.restype = ctypes.c_void_p
    qlib.cuda_free_int4_block64_matrix_handle.argtypes = [ctypes.c_void_p]
    qlib.cuda_matvec_int4_block64_handle_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    qlib.cuda_matvec_int4_block64_handle_f32.restype = ctypes.c_int
    rowmajor_arr = (ctypes.c_uint8 * len(rowmajor)).from_buffer_copy(rowmajor)
    ref_out = (ctypes.c_float * rows)()
    handle = qlib.cuda_create_int4_block64_matrix_handle(rowmajor_arr, rows, cols)
    try:
        if not handle:
            raise RuntimeError("cuda_create_int4_block64_matrix_handle failed")
        code = qlib.cuda_matvec_int4_block64_handle_f32(handle, x_arr, ref_out)
        if code != 0:
            raise RuntimeError(f"cuda_matvec_int4_block64_handle_f32 failed: {code}")
    finally:
        if handle:
            qlib.cuda_free_int4_block64_matrix_handle(handle)

    flib = ctypes.CDLL(str(QFAST_LIB))
    flib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    flib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    flib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    flib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    flib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    flib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    flib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    flib.qfast_int4_tile8x64_gemv_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    flib.qfast_int4_tile8x64_gemv_f32.restype = ctypes.c_int
    tiled_arr = (ctypes.c_uint8 * len(tiled)).from_buffer_copy(tiled)
    out = (ctypes.c_float * rows)()
    dev_tiled = flib.qfast_cuda_malloc_bytes(len(tiled))
    dev_x = flib.qfast_cuda_malloc_bytes(cols * 4)
    dev_out = flib.qfast_cuda_malloc_bytes(rows * 4)
    try:
        if not dev_tiled or not dev_x or not dev_out:
            raise RuntimeError("qfast cuda malloc failed")
        if flib.qfast_cuda_copy_host_to_device(dev_tiled, tiled_arr, len(tiled)) != 0:
            raise RuntimeError("copy tiled failed")
        if flib.qfast_cuda_copy_host_to_device(dev_x, x_arr, cols * 4) != 0:
            raise RuntimeError("copy x failed")
        code = flib.qfast_int4_tile8x64_gemv_f32(dev_tiled, dev_x, dev_out, rows, cols, 1)
        if code != 0:
            raise RuntimeError(f"qfast gemv failed: {code}")
        if flib.qfast_cuda_copy_device_to_host(out, dev_out, rows * 4) != 0:
            raise RuntimeError("copy out failed")
    finally:
        flib.qfast_cuda_free(dev_tiled)
        flib.qfast_cuda_free(dev_x)
        flib.qfast_cuda_free(dev_out)

    max_abs = max(abs(float(ref_out[i]) - float(out[i])) for i in range(rows))
    print("mode: qfast-pack-real-tensor-test")
    print("tensor:", tensor_name)
    print("shape:", [rows, cols])
    print("max_abs_err:", max_abs)
    if max_abs > 2e-4:
        raise SystemExit("qfast packed tensor mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

