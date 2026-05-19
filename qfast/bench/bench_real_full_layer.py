#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qfast.tests.test_qfast_real_full_layer import load_lib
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=128)
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    args = parser.parse_args()
    max_seq = args.repeat + 16

    qfast = QFastFile(ROOT / args.pack)
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    qpack = QPackFile(qpack_path)
    hidden = [math.sin(i * 0.007) for i in range(HIDDEN_SIZE)]
    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as runtime:
        prefix = f"model.language_model.layers.{args.layer}"
        attn_prefix = f"{prefix}.self_attn"
        input_norm = runtime.vector(f"{prefix}.input_layernorm.weight", HIDDEN_SIZE)
        post_norm = runtime.vector(f"{prefix}.post_attention_layernorm.weight", HIDDEN_SIZE)
        q_norm = runtime.vector(f"{attn_prefix}.q_norm.weight", FULL_HEAD_DIM)
        k_norm = runtime.vector(f"{attn_prefix}.k_norm.weight", FULL_HEAD_DIM)

    lib = load_lib()
    ptrs = []
    seconds = 0.0
    try:
        def keep(ptr):
            ptrs.append(ptr)
            return ptr

        ap = f"model.language_model.layers.{args.layer}.self_attn"
        mp = f"model.language_model.layers.{args.layer}.mlp"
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
        dev_out = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        seq = ctypes.c_int(0)

        common = (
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
            dev_out,
            ctypes.byref(seq),
            max_seq,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
        )
        code = lib.qfast_full_layer_bf16_attn_int4_mlp_f32(*common, 8, 0, 0)
        if code != 0:
            raise RuntimeError(f"warmup failed: {code}")
        start = time.perf_counter()
        code = lib.qfast_full_layer_bf16_attn_int4_mlp_f32(*common, args.repeat, 0, 0)
        seconds = time.perf_counter() - start
        if code != 0:
            raise RuntimeError(f"bench failed: {code}")
    finally:
        for ptr in reversed(ptrs):
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-real-full-layer-bench")
    print("layer:", args.layer)
    print("repeat:", args.repeat)
    print("seq_after:", seq.value)
    print("seconds:", round(seconds, 6))
    print("ms_per_layer_avg:", round(seconds * 1000 / args.repeat, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
