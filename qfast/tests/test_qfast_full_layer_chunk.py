from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qfast.tests.test_qfast_real_linear_layer import copy_bytes_to_device, copy_floats_to_device, malloc_zero
from qwen35.pure.cuda_fixed_plan import (
    FULL_HEAD_DIM,
    FULL_NUM_HEADS,
    FULL_NUM_KV_HEADS,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    RMS_NORM_EPS,
)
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
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
    single_tail = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_full_layer_bf16_attn_int4_mlp_f32.argtypes = [ctypes.c_void_p] * 30 + single_tail
    lib.qfast_full_layer_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
    chunk_tail = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_full_layer_chunk_bf16_attn_int4_mlp_f32.argtypes = [ctypes.c_void_p] * 30 + chunk_tail
    lib.qfast_full_layer_chunk_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
    lib.qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32.argtypes = [ctypes.c_void_p] * 30 + chunk_tail
    lib.qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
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
    return lib


def copy_out(lib, ptr, count: int) -> list[float]:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy out failed: {code}")
    return [float(arr[i]) for i in range(count)]


def make_scratch(lib, batch: int, max_seq: int):
    flat = FULL_NUM_HEADS * FULL_HEAD_DIM
    kv_flat = FULL_NUM_KV_HEADS * FULL_HEAD_DIM
    return {
        "cache_keys": malloc_zero(lib, max_seq * flat * 4),
        "cache_values": malloc_zero(lib, max_seq * flat * 4),
        "norm": malloc_zero(lib, batch * HIDDEN_SIZE * 4),
        "partial": malloc_zero(lib, batch * 8 * 4),
        "q_raw": malloc_zero(lib, batch * flat * 2 * 4),
        "k_raw": malloc_zero(lib, batch * kv_flat * 4),
        "v_raw": malloc_zero(lib, batch * kv_flat * 4),
        "query": malloc_zero(lib, flat * 4),
        "q_gate": malloc_zero(lib, flat * 4),
        "gated": malloc_zero(lib, batch * flat * 4),
        "attn_out": malloc_zero(lib, batch * HIDDEN_SIZE * 4),
        "residual": malloc_zero(lib, batch * HIDDEN_SIZE * 4),
        "post": malloc_zero(lib, batch * HIDDEN_SIZE * 4),
        "gate_buf": malloc_zero(lib, INTERMEDIATE_SIZE * 4),
        "up_buf": malloc_zero(lib, INTERMEDIATE_SIZE * 4),
        "mid": malloc_zero(lib, batch * INTERMEDIATE_SIZE * 4),
        "mlp": malloc_zero(lib, batch * HIDDEN_SIZE * 4),
        "out": malloc_zero(lib, batch * HIDDEN_SIZE * 4),
    }


def main() -> int:
    layer = 3
    batch = 4
    max_seq = 16
    lib = load_lib()
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    qpack = QPackFile(qpack_path)
    ptrs = []
    try:
        def keep(ptr):
            ptrs.append(ptr)
            return ptr

        kv_cache_dtype = 0
        prefix = f"model.language_model.layers.{layer}"
        ap = f"{prefix}.self_attn"
        mp = f"{prefix}.mlp"
        with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as runtime:
            weights = [
                keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.q_proj.weight"))),
                keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.k_proj.weight"))),
                keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.v_proj.weight"))),
                keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.o_proj.weight"))),
                keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.gate_proj.weight"))),
                keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.up_proj.weight"))),
                keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.down_proj.weight"))),
                keep(copy_floats_to_device(lib, runtime.vector(f"{prefix}.input_layernorm.weight", HIDDEN_SIZE))),
                keep(copy_floats_to_device(lib, runtime.vector(f"{prefix}.post_attention_layernorm.weight", HIDDEN_SIZE))),
                keep(copy_floats_to_device(lib, runtime.vector(f"{ap}.q_norm.weight", FULL_HEAD_DIM))),
                keep(copy_floats_to_device(lib, runtime.vector(f"{ap}.k_norm.weight", FULL_HEAD_DIM))),
            ]
        x_values = [math.sin(i * 0.007 + t * 0.19) for t in range(batch) for i in range(HIDDEN_SIZE)]
        dev_x = keep(copy_floats_to_device(lib, x_values))
        chunk = make_scratch(lib, batch, max_seq)
        chunk_qkv = make_scratch(lib, batch, max_seq)
        seq = make_scratch(lib, batch, max_seq)
        expect_qkv = make_scratch(lib, batch, max_seq)
        ptrs.extend(chunk.values())
        ptrs.extend(chunk_qkv.values())
        ptrs.extend(seq.values())
        ptrs.extend(expect_qkv.values())
        code = lib.qfast_rms_norm_rows_f32(
            dev_x, weights[7], expect_qkv["partial"], expect_qkv["norm"], batch, HIDDEN_SIZE, RMS_NORM_EPS, 8
        )
        if code != 0:
            raise RuntimeError(f"expected batch norm failed: {code}")
        flat = FULL_NUM_HEADS * FULL_HEAD_DIM
        kv_flat = FULL_NUM_KV_HEADS * FULL_HEAD_DIM
        for weight, out, rows, label in [
            (weights[0], expect_qkv["q_raw"], flat * 2, "q"),
            (weights[1], expect_qkv["k_raw"], kv_flat, "k"),
            (weights[2], expect_qkv["v_raw"], kv_flat, "v"),
        ]:
            code = lib.qfast_bf16_gemv_batch_f32(weight, expect_qkv["norm"], out, batch, rows, HIDDEN_SIZE, 1)
            if code != 0:
                raise RuntimeError(f"expected batch {label} failed: {code}")
        seq_chunk = ctypes.c_int(0)
        code = lib.qfast_full_layer_chunk_bf16_attn_int4_mlp_f32(
            weights[0], weights[1], weights[2], weights[3], weights[4], weights[5], weights[6],
            dev_x, weights[7], weights[8], weights[9], weights[10],
            chunk["cache_keys"], chunk["cache_values"], chunk["norm"], chunk["partial"],
            chunk["q_raw"], chunk["k_raw"], chunk["v_raw"], chunk["query"], chunk["q_gate"],
            chunk["gated"], chunk["attn_out"], chunk["residual"], chunk["post"], chunk["gate_buf"],
            chunk["up_buf"], chunk["mid"], chunk["mlp"], chunk["out"], ctypes.byref(seq_chunk),
            batch, max_seq, HIDDEN_SIZE, INTERMEDIATE_SIZE, FULL_NUM_HEADS, FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM, RMS_NORM_EPS, kv_cache_dtype, 0,
        )
        if code != 0:
            raise RuntimeError(f"chunk full layer failed: {code}")
        seq_chunk_qkv = ctypes.c_int(0)
        code = lib.qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32(
            weights[0], weights[1], weights[2], weights[3], weights[4], weights[5], weights[6],
            dev_x, weights[7], weights[8], weights[9], weights[10],
            chunk_qkv["cache_keys"], chunk_qkv["cache_values"], chunk_qkv["norm"], chunk_qkv["partial"],
            chunk_qkv["q_raw"], chunk_qkv["k_raw"], chunk_qkv["v_raw"], chunk_qkv["query"], chunk_qkv["q_gate"],
            chunk_qkv["gated"], chunk_qkv["attn_out"], chunk_qkv["residual"], chunk_qkv["post"], chunk_qkv["gate_buf"],
            chunk_qkv["up_buf"], chunk_qkv["mid"], chunk_qkv["mlp"], chunk_qkv["out"], ctypes.byref(seq_chunk_qkv),
            batch, max_seq, HIDDEN_SIZE, INTERMEDIATE_SIZE, FULL_NUM_HEADS, FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM, RMS_NORM_EPS, kv_cache_dtype, 0,
        )
        if code != 0:
            raise RuntimeError(f"batched-qkv chunk full layer failed: {code}")
        seq_single = ctypes.c_int(0)
        seq_gated_rows: list[float] = []
        seq_attn_out_rows: list[float] = []
        seq_residual_rows: list[float] = []
        seq_post_rows: list[float] = []
        seq_mlp_rows: list[float] = []
        for t in range(batch):
            code = lib.qfast_full_layer_bf16_attn_int4_mlp_f32(
                weights[0], weights[1], weights[2], weights[3], weights[4], weights[5], weights[6],
                dev_x + t * HIDDEN_SIZE * 4, weights[7], weights[8], weights[9], weights[10],
                seq["cache_keys"], seq["cache_values"], seq["norm"], seq["partial"],
                seq["q_raw"], seq["k_raw"], seq["v_raw"], seq["query"], seq["q_gate"],
                seq["gated"], seq["attn_out"], seq["residual"], seq["post"], seq["gate_buf"],
                seq["up_buf"], seq["mid"], seq["mlp"], seq["out"] + t * HIDDEN_SIZE * 4,
                ctypes.byref(seq_single), max_seq, HIDDEN_SIZE, INTERMEDIATE_SIZE,
                FULL_NUM_HEADS, FULL_NUM_KV_HEADS, FULL_HEAD_DIM, RMS_NORM_EPS, 1, kv_cache_dtype, 0,
            )
            if code != 0:
                raise RuntimeError(f"single full layer failed: {code}")
            seq_gated_rows.extend(copy_out(lib, seq["gated"], FULL_NUM_HEADS * FULL_HEAD_DIM))
            seq_attn_out_rows.extend(copy_out(lib, seq["attn_out"], HIDDEN_SIZE))
            seq_residual_rows.extend(copy_out(lib, seq["residual"], HIDDEN_SIZE))
            seq_post_rows.extend(copy_out(lib, seq["post"], HIDDEN_SIZE))
            seq_mlp_rows.extend(copy_out(lib, seq["mlp"], HIDDEN_SIZE))
        got = copy_out(lib, chunk["out"], batch * HIDDEN_SIZE)
        got_qkv = copy_out(lib, chunk_qkv["out"], batch * HIDDEN_SIZE)
        ref = copy_out(lib, seq["out"], batch * HIDDEN_SIZE)
        gated_qkv = copy_out(lib, chunk_qkv["gated"], batch * FULL_NUM_HEADS * FULL_HEAD_DIM)
        attn_out_qkv = copy_out(lib, chunk_qkv["attn_out"], batch * HIDDEN_SIZE)
        residual_qkv = copy_out(lib, chunk_qkv["residual"], batch * HIDDEN_SIZE)
        post_qkv = copy_out(lib, chunk_qkv["post"], batch * HIDDEN_SIZE)
        mlp_qkv = copy_out(lib, chunk_qkv["mlp"], batch * HIDDEN_SIZE)
        q_after = copy_out(lib, chunk_qkv["q_raw"], batch * flat * 2)
        q_expect = copy_out(lib, expect_qkv["q_raw"], batch * flat * 2)
        k_after = copy_out(lib, chunk_qkv["k_raw"], batch * kv_flat)
        k_expect = copy_out(lib, expect_qkv["k_raw"], batch * kv_flat)
        v_after = copy_out(lib, chunk_qkv["v_raw"], batch * kv_flat)
        v_expect = copy_out(lib, expect_qkv["v_raw"], batch * kv_flat)
    finally:
        for ptr in reversed(ptrs):
            if ptr:
                lib.qfast_cuda_free(ptr)
    err = max(abs(a - b) for a, b in zip(ref, got))
    err_qkv = max(abs(a - b) for a, b in zip(ref, got_qkv))
    q_scratch_err = max(abs(a - b) for a, b in zip(q_expect, q_after))
    k_scratch_err = max(abs(a - b) for a, b in zip(k_expect, k_after))
    v_scratch_err = max(abs(a - b) for a, b in zip(v_expect, v_after))
    gated_err = max(abs(a - b) for a, b in zip(seq_gated_rows, gated_qkv))
    attn_out_err = max(abs(a - b) for a, b in zip(seq_attn_out_rows, attn_out_qkv))
    residual_err = max(abs(a - b) for a, b in zip(seq_residual_rows, residual_qkv))
    post_err = max(abs(a - b) for a, b in zip(seq_post_rows, post_qkv))
    mlp_err = max(abs(a - b) for a, b in zip(seq_mlp_rows, mlp_qkv))
    token_errs_qkv = []
    for t in range(batch):
        start = t * HIDDEN_SIZE
        end = start + HIDDEN_SIZE
        token_errs_qkv.append(max(abs(a - b) for a, b in zip(ref[start:end], got_qkv[start:end])))
    print("mode: qfast-full-layer-chunk-test")
    print("batch:", batch)
    print("seq_chunk:", seq_chunk.value)
    print("seq_chunk_qkv:", seq_chunk_qkv.value)
    print("seq_single:", seq_single.value)
    print("max_abs_err:", err)
    print("batched_qkv_max_abs_err:", err_qkv)
    print("batched_qkv_token_max_abs_errs:", token_errs_qkv)
    print("q_scratch_after_max_abs_err:", q_scratch_err)
    print("k_scratch_after_max_abs_err:", k_scratch_err)
    print("v_scratch_after_max_abs_err:", v_scratch_err)
    print("gated_max_abs_err:", gated_err)
    print("attn_out_max_abs_err:", attn_out_err)
    print("residual_max_abs_err:", residual_err)
    print("post_max_abs_err:", post_err)
    print("mlp_max_abs_err:", mlp_err)
    if seq_chunk.value != batch or seq_chunk_qkv.value != batch or seq_single.value != batch:
        raise SystemExit("full chunk seq mismatch")
    if err > 1e-6 or err_qkv > 1e-6:
        raise SystemExit("full chunk output mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
