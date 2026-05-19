from __future__ import annotations

import ctypes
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
    RMS_NORM_EPS,
)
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
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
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
    arr = (ctypes.c_float * len(values))(*(float(v) for v in values))
    ptr = lib.qfast_cuda_malloc_bytes(len(values) * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy floats failed: {code}")
    return ptr


def malloc_zero(lib, bytes_count: int):
    ptr = lib.qfast_cuda_malloc_bytes(bytes_count)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_memset_zero(ptr, bytes_count)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"cuda memset failed: {code}")
    return ptr


def main() -> int:
    layer = 0
    qfast = QFastFile(ROOT / "qfast" / "qwen35_4b.qfast")
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    hidden = [math.sin(i * 0.011) for i in range(HIDDEN_SIZE)]

    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as runtime:
        expected = runtime.run_linear_layer(layer, hidden)
        prefix = f"model.language_model.layers.{layer}"
        linear_prefix = f"{prefix}.linear_attn"
        input_norm = runtime.vector(f"{prefix}.input_layernorm.weight", HIDDEN_SIZE)
        post_norm = runtime.vector(f"{prefix}.post_attention_layernorm.weight", HIDDEN_SIZE)
        conv_weight = runtime.conv_weight(f"{linear_prefix}.conv1d.weight", LINEAR_CHANNELS, LINEAR_CONV_KERNEL)
        a_log = runtime.vector(f"{linear_prefix}.A_log", LINEAR_VALUE_HEADS)
        dt_bias = runtime.vector(f"{linear_prefix}.dt_bias", LINEAR_VALUE_HEADS)
        linear_norm = runtime.vector(f"{linear_prefix}.norm.weight", LINEAR_VALUE_DIM)

    lib = load_lib()
    ptrs = []
    try:
        def keep(ptr):
            ptrs.append(ptr)
            return ptr

        lp = f"model.language_model.layers.{layer}.linear_attn"
        mp = f"model.language_model.layers.{layer}.mlp"
        qkv = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_qkv.weight")))
        a_proj = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_a.weight")))
        b_proj = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_b.weight")))
        z_proj = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{lp}.in_proj_z.weight")))
        attn_out = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{lp}.out_proj.weight")))
        gate = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.gate_proj.weight")))
        up = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.up_proj.weight")))
        down = keep(copy_bytes_to_device(lib, qfast.read_tensor_bytes(f"{mp}.down_proj.weight")))

        dev_x = keep(copy_floats_to_device(lib, hidden))
        dev_input_norm = keep(copy_floats_to_device(lib, input_norm))
        dev_post_norm = keep(copy_floats_to_device(lib, post_norm))
        dev_conv_weight = keep(copy_floats_to_device(lib, conv_weight))
        dev_a_log = keep(copy_floats_to_device(lib, a_log))
        dev_dt_bias = keep(copy_floats_to_device(lib, dt_bias))
        dev_linear_norm = keep(copy_floats_to_device(lib, linear_norm))

        conv_state = keep(malloc_zero(lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL * 4))
        recurrent_state = keep(malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM * 4))
        norm = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        partial = keep(malloc_zero(lib, 8 * 4))
        mixed = keep(malloc_zero(lib, LINEAR_CHANNELS * 4))
        a_buf = keep(malloc_zero(lib, LINEAR_VALUE_HEADS * 4))
        b_buf = keep(malloc_zero(lib, LINEAR_VALUE_HEADS * 4))
        z_buf = keep(malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM * 4))
        conv_out = keep(malloc_zero(lib, LINEAR_CHANNELS * 4))
        core = keep(malloc_zero(lib, LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM * 4))
        scratch_attn_out = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        residual = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        post = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        scratch_gate = keep(malloc_zero(lib, INTERMEDIATE_SIZE * 4))
        scratch_up = keep(malloc_zero(lib, INTERMEDIATE_SIZE * 4))
        mid = keep(malloc_zero(lib, INTERMEDIATE_SIZE * 4))
        mlp = keep(malloc_zero(lib, HIDDEN_SIZE * 4))
        dev_out = keep(malloc_zero(lib, HIDDEN_SIZE * 4))

        code = lib.qfast_linear_layer_int4_tile8x64_f32(
            qkv,
            a_proj,
            b_proj,
            z_proj,
            attn_out,
            gate,
            up,
            down,
            dev_x,
            dev_input_norm,
            dev_post_norm,
            dev_conv_weight,
            dev_a_log,
            dev_dt_bias,
            dev_linear_norm,
            conv_state,
            recurrent_state,
            norm,
            partial,
            mixed,
            a_buf,
            b_buf,
            z_buf,
            conv_out,
            core,
            scratch_attn_out,
            residual,
            post,
            scratch_gate,
            scratch_up,
            mid,
            mlp,
            dev_out,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            RMS_NORM_EPS,
            0,
            1,
        )
        if code != 0:
            raise RuntimeError(f"qfast linear layer failed: {code}")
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
    print("mode: qfast-real-linear-layer-test")
    print("layer:", layer)
    print("max_abs_err:", max_abs)
    if max_abs > 5e-4:
        raise SystemExit("qfast real linear layer mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
