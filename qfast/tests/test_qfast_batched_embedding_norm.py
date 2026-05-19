from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, RMS_NORM_EPS, VOCAB_SIZE
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime
from qwen35.pure.qpack_io import QPackFile, bf16_bytes_to_float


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
    lib.qfast_embedding_lookup_bf16_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_embedding_lookup_bf16_batch_f32.restype = ctypes.c_int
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


def copy_floats_to_device(lib, values: list[float]):
    arr = (ctypes.c_float * len(values))(*values)
    ptr = lib.qfast_cuda_malloc_bytes(len(values) * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy floats failed: {code}")
    return ptr


def read_embedding_row(qpack: QPackFile, token_id: int) -> list[float]:
    item = qpack.meta("model.language_model.embed_tokens.weight")
    row_bytes = HIDDEN_SIZE * 2
    with qpack.path.open("rb") as handle:
        handle.seek(qpack.data_offset + item.payload_offset + token_id * row_bytes)
        raw = handle.read(row_bytes)
    return [bf16_bytes_to_float(raw[i * 2 : i * 2 + 2]) for i in range(HIDDEN_SIZE)]


def main() -> int:
    batch = 4
    token_ids = [9419, 11, 353, 1044]
    model_dir = ROOT / "models" / "Qwen3.5-4B"
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    qpack = QPackFile(qpack_path)
    with QPackInt4Runtime(model_dir, qpack_path) as runtime:
        norm_weight = runtime.vector("model.language_model.norm.weight", HIDDEN_SIZE)

    lib = load_lib()
    embed = ids_dev = rows = partial = norm_dev = norm_out = None
    try:
        embed = copy_bytes_to_device(lib, qpack.read_tensor_bytes("model.language_model.embed_tokens.weight"))
        ids_arr = (ctypes.c_int * batch)(*token_ids)
        ids_dev = lib.qfast_cuda_malloc_bytes(batch * 4)
        rows = lib.qfast_cuda_malloc_bytes(batch * HIDDEN_SIZE * 4)
        partial = lib.qfast_cuda_malloc_bytes(batch * 8 * 4)
        norm_dev = copy_floats_to_device(lib, norm_weight)
        norm_out = lib.qfast_cuda_malloc_bytes(batch * HIDDEN_SIZE * 4)
        if not all([ids_dev, rows, partial, norm_dev, norm_out]):
            raise RuntimeError("cuda malloc failed")
        code = lib.qfast_cuda_copy_host_to_device(ids_dev, ids_arr, batch * 4)
        if code != 0:
            raise RuntimeError(f"copy ids failed: {code}")
        code = lib.qfast_embedding_lookup_bf16_batch_f32(embed, ids_dev, rows, batch, VOCAB_SIZE, HIDDEN_SIZE)
        if code != 0:
            raise RuntimeError(f"batch embedding failed: {code}")
        emb_out = (ctypes.c_float * (batch * HIDDEN_SIZE))()
        code = lib.qfast_cuda_copy_device_to_host(emb_out, rows, batch * HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy embeddings failed: {code}")
        code = lib.qfast_rms_norm_rows_f32(rows, norm_dev, partial, norm_out, batch, HIDDEN_SIZE, RMS_NORM_EPS, 8)
        if code != 0:
            raise RuntimeError(f"batch norm failed: {code}")
        norm_host = (ctypes.c_float * (batch * HIDDEN_SIZE))()
        code = lib.qfast_cuda_copy_device_to_host(norm_host, norm_out, batch * HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy norm failed: {code}")
    finally:
        for ptr in [embed, ids_dev, rows, partial, norm_dev, norm_out]:
            if ptr:
                lib.qfast_cuda_free(ptr)

    max_emb_abs = 0.0
    max_norm_abs = 0.0
    for row, token_id in enumerate(token_ids):
        expected = read_embedding_row(qpack, token_id)
        ss = sum(v * v for v in expected)
        inv = 1.0 / math.sqrt(ss / HIDDEN_SIZE + RMS_NORM_EPS)
        for i, value in enumerate(expected):
            got = float(emb_out[row * HIDDEN_SIZE + i])
            max_emb_abs = max(max_emb_abs, abs(got - value))
            expected_norm = value * inv * (1.0 + norm_weight[i])
            got_norm = float(norm_host[row * HIDDEN_SIZE + i])
            max_norm_abs = max(max_norm_abs, abs(got_norm - expected_norm))

    print("mode: qfast-batched-embedding-norm-test")
    print("batch:", batch)
    print("max_embedding_abs_err:", max_emb_abs)
    print("max_norm_abs_err:", max_norm_abs)
    if max_emb_abs > 0.0 or max_norm_abs > 2e-5:
        raise SystemExit("qfast batched embedding/norm mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
