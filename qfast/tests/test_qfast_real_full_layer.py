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
    lib.qfast_full_layer_bf16_attn_int4_mlp_f32.argtypes = [ctypes.c_void_p] * 32 + [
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
    lib.qfast_full_layer_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
    return lib


def main() -> int:
    layer = 3
    max_seq = 16
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    qpack = QPackFile(qpack_path)
    hidden = [math.sin(i * 0.007) for i in range(HIDDEN_SIZE)]

    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as runtime:
        expected = runtime.run_full_layer(layer, hidden, max_seq=max_seq)
        prefix = f"model.language_model.layers.{layer}"
        attn_prefix = f"{prefix}.self_attn"
        input_norm = runtime.vector(f"{prefix}.input_layernorm.weight", HIDDEN_SIZE)
        post_norm = runtime.vector(f"{prefix}.post_attention_layernorm.weight", HIDDEN_SIZE)
        q_norm = runtime.vector(f"{attn_prefix}.q_norm.weight", FULL_HEAD_DIM)
        k_norm = runtime.vector(f"{attn_prefix}.k_norm.weight", FULL_HEAD_DIM)

    lib = load_lib()
    ptrs = []
    try:
        def keep(ptr):
            ptrs.append(ptr)
            return ptr

        ap = f"model.language_model.layers.{layer}.self_attn"
        mp = f"model.language_model.layers.{layer}.mlp"
        q = keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.q_proj.weight")))
        k = keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.k_proj.weight")))
        v = keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.v_proj.weight")))
        o = keep(copy_bytes_to_device(lib, qpack.read_tensor_bytes(f"{ap}.o_proj.weight")))
        gate = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.gate_proj.weight")))
        up = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.up_proj.weight")))
        down = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.down_proj.weight")))
        dev_x = keep(copy_floats_to_device(lib, hidden))
        dev_input_norm = keep(copy_floats_to_device(lib, input_norm))
        dev_post_norm = keep(copy_floats_to_device(lib, post_norm))
        dev_q_norm = keep(copy_floats_to_device(lib, q_norm))
        dev_k_norm = keep(copy_floats_to_device(lib, k_norm))

        flat = FULL_NUM_HEADS * FULL_HEAD_DIM
        kv_flat = FULL_NUM_KV_HEADS * FULL_HEAD_DIM
        cache_keys = keep(malloc_zero(lib, max_seq * flat * 4))
        cache_values = keep(malloc_zero(lib, max_seq * flat * 4))
        norm = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        partial = keep(malloc_zero(lib, 8 * 4))
        q_raw = keep(malloc_zero(lib, flat * 2 * 4))
        k_raw = keep(malloc_zero(lib, kv_flat * 4))
        v_raw = keep(malloc_zero(lib, kv_flat * 4))
        query = keep(malloc_zero(lib, flat * 4))
        q_gate = keep(malloc_zero(lib, flat * 4))
        gated = keep(malloc_zero(lib, flat * 4))
        attn_out = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        residual = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        post = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        scratch_gate = keep(malloc_zero(lib, INTERMEDIATE_SIZE * 4))
        scratch_up = keep(malloc_zero(lib, INTERMEDIATE_SIZE * 4))
        mid = keep(malloc_zero(lib, INTERMEDIATE_SIZE * 4))
        mlp = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        split_tiles = (max_seq + 31) // 32
        split_stats = keep(malloc_zero(lib, 2 * FULL_NUM_HEADS * split_tiles * 4))
        split_partial = keep(malloc_zero(lib, split_tiles * FULL_NUM_HEADS * FULL_HEAD_DIM * 4))
        dev_out = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        seq = ctypes.c_int(0)

        code = lib.qfast_full_layer_bf16_attn_int4_mlp_f32(
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            dev_x,
            dev_input_norm,
            dev_post_norm,
            dev_q_norm,
            dev_k_norm,
            cache_keys,
            cache_values,
            norm,
            partial,
            q_raw,
            k_raw,
            v_raw,
            query,
            q_gate,
            gated,
            attn_out,
            residual,
            post,
            scratch_gate,
            scratch_up,
            mid,
            mlp,
            split_stats,
            split_partial,
            dev_out,
            ctypes.byref(seq),
            max_seq,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
            1,
            0,
            0,
        )
        if code != 0:
            raise RuntimeError(f"qfast full layer failed: {code}")
        out_arr = (ctypes.c_float * HIDDEN_SIZE)()
        code = lib.qfast_cuda_copy_device_to_host(out_arr, dev_out, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy out failed: {code}")
    finally:
        for ptr in reversed(ptrs):
            if ptr:
                lib.qfast_cuda_free(ptr)

    got = [float(out_arr[i]) for i in range(HIDDEN_SIZE)]
    max_abs = max(abs(a - b) for a, b in zip(expected, got))
    print("mode: qfast-real-full-layer-test")
    print("layer:", layer)
    print("seq_after:", seq.value)
    print("max_abs_err:", max_abs)
    if seq.value != 1:
        raise SystemExit("qfast full attention seq mismatch")
    if max_abs > 3e-3:
        raise SystemExit("qfast real full layer mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
