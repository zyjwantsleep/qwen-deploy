#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LINEAR_CHANNELS,
    LINEAR_CONV_KERNEL,
    LINEAR_KEY_DIM,
    LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS,
)
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_linear_layer_chunk_int4_tile8x64_f32.argtypes = [ctypes.c_void_p] * 31 + [
        ctypes.c_int,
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
    lib.qfast_linear_layer_chunk_int4_tile8x64_f32.restype = ctypes.c_int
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


def malloc_zero(lib, count: int):
    ptr = lib.qfast_cuda_malloc_bytes(count * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_memset_zero(ptr, count * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"memset failed: {code}")
    return ptr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "models" / "Qwen3.5-4B" / "config.json").read_text(encoding="utf-8"))
    eps = float(cfg.get("rms_norm_eps", cfg.get("text_config", {})["rms_norm_eps"]))
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    lib = setup_lib()
    ptrs = []
    try:
        base = f"model.language_model.layers.{args.layer}"
        lp = f"{base}.linear_attn"
        mp = f"{base}.mlp"
        with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", ROOT / "qwen35" / "qpack.int4.qpack") as runtime:
            weights = [
                copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_qkv.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_a.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_b.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_z.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.out_proj.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{mp}.gate_proj.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{mp}.up_proj.weight")),
                copy_bytes(lib, qfast.read_tensor_bytes(f"{mp}.down_proj.weight")),
                copy_floats(lib, runtime.vector(f"{base}.input_layernorm.weight", HIDDEN_SIZE)),
                copy_floats(lib, runtime.vector(f"{base}.post_attention_layernorm.weight", HIDDEN_SIZE)),
                copy_floats(lib, runtime.conv_weight(f"{lp}.conv1d.weight", LINEAR_CHANNELS, LINEAR_CONV_KERNEL)),
                copy_floats(lib, runtime.vector(f"{lp}.A_log", LINEAR_VALUE_HEADS)),
                copy_floats(lib, runtime.vector(f"{lp}.dt_bias", LINEAR_VALUE_HEADS)),
                copy_floats(lib, runtime.vector(f"{lp}.norm.weight", LINEAR_VALUE_DIM)),
            ]
        ptrs.extend(weights)
        x_values = [math.sin(i * 0.011 + token * 0.23) for token in range(args.batch) for i in range(HIDDEN_SIZE)]
        x = copy_floats(lib, x_values)
        conv_state = malloc_zero(lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL)
        recurrent_state = malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM)
        scratch = [
            malloc_zero(lib, args.batch * HIDDEN_SIZE),
            malloc_zero(lib, args.batch * 8),
            malloc_zero(lib, args.batch * LINEAR_CHANNELS),
            malloc_zero(lib, args.batch * LINEAR_VALUE_HEADS),
            malloc_zero(lib, args.batch * LINEAR_VALUE_HEADS),
            malloc_zero(lib, args.batch * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM),
            malloc_zero(lib, args.batch * LINEAR_CHANNELS),
            malloc_zero(lib, args.batch * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM),
            malloc_zero(lib, args.batch * HIDDEN_SIZE),
            malloc_zero(lib, args.batch * HIDDEN_SIZE),
            malloc_zero(lib, args.batch * HIDDEN_SIZE),
            malloc_zero(lib, args.batch * INTERMEDIATE_SIZE),
            malloc_zero(lib, args.batch * HIDDEN_SIZE),
        ]
        out = malloc_zero(lib, args.batch * HIDDEN_SIZE)
        ptrs.extend([x, conv_state, recurrent_state, out])
        ptrs.extend(scratch)

        def run(repeat: int) -> None:
            code = lib.qfast_linear_layer_chunk_int4_tile8x64_f32(
                weights[0],
                weights[1],
                weights[2],
                weights[3],
                weights[4],
                weights[5],
                weights[6],
                weights[7],
                x,
                weights[8],
                weights[9],
                weights[10],
                weights[11],
                weights[12],
                weights[13],
                conv_state,
                recurrent_state,
                scratch[0],
                scratch[1],
                scratch[2],
                scratch[3],
                scratch[4],
                scratch[5],
                scratch[6],
                scratch[7],
                scratch[8],
                scratch[9],
                scratch[10],
                scratch[11],
                scratch[12],
                out,
                args.batch,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                LINEAR_CHANNELS,
                LINEAR_VALUE_HEADS,
                LINEAR_KEY_DIM,
                LINEAR_VALUE_DIM,
                LINEAR_CONV_KERNEL,
                eps,
                8,
                repeat,
            )
            if code != 0:
                raise RuntimeError(f"chunk layer failed: {code}")

        run(5)
        start = time.perf_counter()
        run(args.repeat)
        seconds = time.perf_counter() - start
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    print("mode: qfast-linear-layer-chunk-bench")
    print("layer:", args.layer)
    print("batch:", args.batch)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_batch_layer:", round(seconds * 1000 / args.repeat, 6))
    print("ms_per_token_layer:", round(seconds * 1000 / (args.repeat * args.batch), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
