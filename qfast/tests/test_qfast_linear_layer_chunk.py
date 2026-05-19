from __future__ import annotations

import ctypes
import json
import math
import sys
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
    lib.qfast_linear_layer_int4_tile8x64_f32.argtypes = [ctypes.c_void_p] * 33 + [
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
    lib.qfast_linear_layer_int4_tile8x64_f32.restype = ctypes.c_int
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


def copy_out(lib, ptr, count: int) -> list[float]:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy out failed: {code}")
    return [float(arr[i]) for i in range(count)]


def make_scratch(lib, batch: int, include_single_extra: bool = False):
    sizes = {
        "norm": batch * HIDDEN_SIZE,
        "partial": batch * 8,
        "mixed": batch * LINEAR_CHANNELS,
        "a": batch * LINEAR_VALUE_HEADS,
        "b": batch * LINEAR_VALUE_HEADS,
        "z": batch * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
        "conv_out": batch * LINEAR_CHANNELS,
        "core": batch * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
        "attn_out": batch * HIDDEN_SIZE,
        "residual": batch * HIDDEN_SIZE,
        "post": batch * HIDDEN_SIZE,
        "mid": batch * INTERMEDIATE_SIZE,
        "mlp": batch * HIDDEN_SIZE,
    }
    if include_single_extra:
        sizes["gate_buf"] = INTERMEDIATE_SIZE
        sizes["up_buf"] = INTERMEDIATE_SIZE
    return {name: malloc_zero(lib, count) for name, count in sizes.items()}


def main() -> int:
    batch = 3
    layer = 0
    cfg = json.loads((ROOT / "models" / "Qwen3.5-4B" / "config.json").read_text(encoding="utf-8"))
    eps = float(cfg.get("rms_norm_eps", cfg.get("text_config", {})["rms_norm_eps"]))
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    lib = load_lib()
    ptrs = []
    try:
        base = f"model.language_model.layers.{layer}"
        lp = f"{base}.linear_attn"
        mp = f"{base}.mlp"
        with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", ROOT / "qwen35" / "qpack.int4.qpack") as runtime:
            weights = {
                "qkv": copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_qkv.weight")),
                "a_proj": copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_a.weight")),
                "b_proj": copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_b.weight")),
                "z_proj": copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_z.weight")),
                "attn_out": copy_bytes(lib, qfast.read_tensor_bytes(f"{lp}.out_proj.weight")),
                "gate": copy_bytes(lib, qfast.read_tensor_bytes(f"{mp}.gate_proj.weight")),
                "up": copy_bytes(lib, qfast.read_tensor_bytes(f"{mp}.up_proj.weight")),
                "down": copy_bytes(lib, qfast.read_tensor_bytes(f"{mp}.down_proj.weight")),
                "input_norm": copy_floats(lib, runtime.vector(f"{base}.input_layernorm.weight", HIDDEN_SIZE)),
                "post_norm": copy_floats(lib, runtime.vector(f"{base}.post_attention_layernorm.weight", HIDDEN_SIZE)),
                "conv_weight": copy_floats(lib, runtime.conv_weight(f"{lp}.conv1d.weight", LINEAR_CHANNELS, LINEAR_CONV_KERNEL)),
                "a_log": copy_floats(lib, runtime.vector(f"{lp}.A_log", LINEAR_VALUE_HEADS)),
                "dt_bias": copy_floats(lib, runtime.vector(f"{lp}.dt_bias", LINEAR_VALUE_HEADS)),
                "linear_norm": copy_floats(lib, runtime.vector(f"{lp}.norm.weight", LINEAR_VALUE_DIM)),
            }
        ptrs.extend(weights.values())
        x_values = [math.sin(i * 0.011 + token * 0.23) for token in range(batch) for i in range(HIDDEN_SIZE)]
        x_batch = copy_floats(lib, x_values)
        out_batch = malloc_zero(lib, batch * HIDDEN_SIZE)
        conv_state_batch = malloc_zero(lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL)
        recurrent_state_batch = malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM)
        scratch_batch = make_scratch(lib, batch)
        ptrs.extend([x_batch, out_batch, conv_state_batch, recurrent_state_batch])
        ptrs.extend(scratch_batch.values())
        code = lib.qfast_linear_layer_chunk_int4_tile8x64_f32(
            weights["qkv"],
            weights["a_proj"],
            weights["b_proj"],
            weights["z_proj"],
            weights["attn_out"],
            weights["gate"],
            weights["up"],
            weights["down"],
            x_batch,
            weights["input_norm"],
            weights["post_norm"],
            weights["conv_weight"],
            weights["a_log"],
            weights["dt_bias"],
            weights["linear_norm"],
            conv_state_batch,
            recurrent_state_batch,
            scratch_batch["norm"],
            scratch_batch["partial"],
            scratch_batch["mixed"],
            scratch_batch["a"],
            scratch_batch["b"],
            scratch_batch["z"],
            scratch_batch["conv_out"],
            scratch_batch["core"],
            scratch_batch["attn_out"],
            scratch_batch["residual"],
            scratch_batch["post"],
            scratch_batch["mid"],
            scratch_batch["mlp"],
            out_batch,
            batch,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            eps,
            8,
            1,
        )
        if code != 0:
            raise RuntimeError(f"chunk layer failed: {code}")

        x_seq = copy_floats(lib, x_values)
        out_seq = malloc_zero(lib, batch * HIDDEN_SIZE)
        conv_state_seq = malloc_zero(lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL)
        recurrent_state_seq = malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM)
        scratch_seq = make_scratch(lib, 1, include_single_extra=True)
        ptrs.extend([x_seq, out_seq, conv_state_seq, recurrent_state_seq])
        ptrs.extend(scratch_seq.values())
        for token in range(batch):
            code = lib.qfast_linear_layer_int4_tile8x64_f32(
                weights["qkv"],
                weights["a_proj"],
                weights["b_proj"],
                weights["z_proj"],
                weights["attn_out"],
                weights["gate"],
                weights["up"],
                weights["down"],
                x_seq + token * HIDDEN_SIZE * 4,
                weights["input_norm"],
                weights["post_norm"],
                weights["conv_weight"],
                weights["a_log"],
                weights["dt_bias"],
                weights["linear_norm"],
                conv_state_seq,
                recurrent_state_seq,
                scratch_seq["norm"],
                scratch_seq["partial"],
                scratch_seq["mixed"],
                scratch_seq["a"],
                scratch_seq["b"],
                scratch_seq["z"],
                scratch_seq["conv_out"],
                scratch_seq["core"],
                scratch_seq["attn_out"],
                scratch_seq["residual"],
                scratch_seq["post"],
                scratch_seq["gate_buf"],
                scratch_seq["up_buf"],
                scratch_seq["mid"],
                scratch_seq["mlp"],
                out_seq + token * HIDDEN_SIZE * 4,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                LINEAR_CHANNELS,
                LINEAR_VALUE_HEADS,
                LINEAR_KEY_DIM,
                LINEAR_VALUE_DIM,
                LINEAR_CONV_KERNEL,
                eps,
                0,
                1,
            )
            if code != 0:
                raise RuntimeError(f"single layer token {token} failed: {code}")
        got = copy_out(lib, out_batch, batch * HIDDEN_SIZE)
        ref = copy_out(lib, out_seq, batch * HIDDEN_SIZE)
        err = max(abs(a - b) for a, b in zip(ref, got))
        print("mode: qfast-linear-layer-chunk-test")
        print("batch:", batch)
        print("max_abs_err:", err)
        if err > 2e-4:
            raise SystemExit("linear layer chunk mismatch")
        return 0
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)


if __name__ == "__main__":
    raise SystemExit(main())
