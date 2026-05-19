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
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, INTERMEDIATE_SIZE


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_warpgroup_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_warpgroup_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32.restype = ctypes.c_int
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


def alloc_f32(lib, count: int):
    ptr = lib.qfast_cuda_malloc_bytes(count * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    return ptr


def bench_call(name: str, warmup: int, repeat: int, fn):
    if warmup > 0:
        code = fn(warmup)
        if code != 0:
            raise RuntimeError(f"{name} warmup failed: {code}")
    start = time.perf_counter()
    code = fn(repeat)
    seconds = time.perf_counter() - start
    if code != 0:
        raise RuntimeError(f"{name} failed: {code}")
    return seconds * 1000.0 / repeat


def make_hidden_x():
    return [math.sin(i * 0.017) for i in range(HIDDEN_SIZE)]


def load_weight(lib, qfast, prefix: str, suffix: str):
    return copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.{suffix}"))


def report_single(op: str, layer: int, warmup: int, repeat: int, rows: int, cols: int, ms: float, variant: str) -> None:
    print("mode: qfast-decode-mlp-gemv-bench")
    print("op:", op)
    print("layer:", layer)
    print("variant:", variant)
    print("warmup:", warmup)
    print("repeat:", repeat)
    print("rows:", rows)
    print("cols:", cols)
    print("ms_per_op:", round(ms, 6))


def choose_gemv(lib, variant: str):
    if variant == "baseline":
        return lib.qfast_int4_tile8x64_gemv_f32
    if variant == "warpgroup":
        return lib.qfast_int4_tile8x64_gemv_warpgroup_f32
    raise ValueError(f"unknown variant: {variant}")


def run_gate(lib, qfast, layer: int, warmup: int, repeat: int, variant: str) -> None:
    prefix = f"model.language_model.layers.{layer}.mlp"
    gate = x = out = None
    try:
        gate = load_weight(lib, qfast, prefix, "gate_proj.weight")
        x_arr = (ctypes.c_float * HIDDEN_SIZE)(*make_hidden_x())
        x = alloc_f32(lib, HIDDEN_SIZE)
        out = alloc_f32(lib, INTERMEDIATE_SIZE)
        code = lib.qfast_cuda_copy_host_to_device(x, x_arr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        gemv = choose_gemv(lib, variant)
        ms = bench_call("gate", warmup, repeat, lambda r: gemv(gate, x, out, INTERMEDIATE_SIZE, HIDDEN_SIZE, r))
        report_single("gate", layer, warmup, repeat, INTERMEDIATE_SIZE, HIDDEN_SIZE, ms, variant)
    finally:
        for ptr in [gate, x, out]:
            if ptr:
                lib.qfast_cuda_free(ptr)


def run_down(lib, qfast, layer: int, warmup: int, repeat: int, variant: str) -> None:
    prefix = f"model.language_model.layers.{layer}.mlp"
    down = x = out = None
    try:
        down = load_weight(lib, qfast, prefix, "down_proj.weight")
        x_arr = (ctypes.c_float * INTERMEDIATE_SIZE)(*(math.sin(i * 0.019) for i in range(INTERMEDIATE_SIZE)))
        x = alloc_f32(lib, INTERMEDIATE_SIZE)
        out = alloc_f32(lib, HIDDEN_SIZE)
        code = lib.qfast_cuda_copy_host_to_device(x, x_arr, INTERMEDIATE_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        gemv = choose_gemv(lib, variant)
        ms = bench_call("down", warmup, repeat, lambda r: gemv(down, x, out, HIDDEN_SIZE, INTERMEDIATE_SIZE, r))
        report_single("down", layer, warmup, repeat, HIDDEN_SIZE, INTERMEDIATE_SIZE, ms, variant)
    finally:
        for ptr in [down, x, out]:
            if ptr:
                lib.qfast_cuda_free(ptr)


def run_gate_up_silu(lib, qfast, layer: int, warmup: int, repeat: int, variant: str) -> None:
    prefix = f"model.language_model.layers.{layer}.mlp"
    gate = up = x = out = None
    try:
        gate = load_weight(lib, qfast, prefix, "gate_proj.weight")
        up = load_weight(lib, qfast, prefix, "up_proj.weight")
        x_arr = (ctypes.c_float * HIDDEN_SIZE)(*make_hidden_x())
        x = alloc_f32(lib, HIDDEN_SIZE)
        out = alloc_f32(lib, INTERMEDIATE_SIZE)
        code = lib.qfast_cuda_copy_host_to_device(x, x_arr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        ms = bench_call(
            "gate_up_silu",
            warmup,
            repeat,
            lambda r: lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32(
                gate, up, x, out, 1, INTERMEDIATE_SIZE, HIDDEN_SIZE, r
            ),
        )
        report_single("gate_up_silu", layer, warmup, repeat, INTERMEDIATE_SIZE, HIDDEN_SIZE, ms, variant)
    finally:
        for ptr in [gate, up, x, out]:
            if ptr:
                lib.qfast_cuda_free(ptr)


def run_mlp_total(lib, qfast, layer: int, warmup: int, repeat: int, variant: str) -> None:
    prefix = f"model.language_model.layers.{layer}.mlp"
    gate = up = down = x = gate_out = up_out = mid = out = None
    try:
        gate = load_weight(lib, qfast, prefix, "gate_proj.weight")
        up = load_weight(lib, qfast, prefix, "up_proj.weight")
        down = load_weight(lib, qfast, prefix, "down_proj.weight")
        x_arr = (ctypes.c_float * HIDDEN_SIZE)(*make_hidden_x())
        x = alloc_f32(lib, HIDDEN_SIZE)
        gate_out = alloc_f32(lib, INTERMEDIATE_SIZE)
        up_out = alloc_f32(lib, INTERMEDIATE_SIZE)
        mid = alloc_f32(lib, INTERMEDIATE_SIZE)
        out = alloc_f32(lib, HIDDEN_SIZE)
        code = lib.qfast_cuda_copy_host_to_device(x, x_arr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")
        ms = bench_call(
            "mlp_total",
            warmup,
            repeat,
            lambda r: lib.qfast_int4_tile8x64_mlp_f32(
                gate, up, down, x, gate_out, up_out, mid, out, HIDDEN_SIZE, INTERMEDIATE_SIZE, r
            ),
        )
        report_single("mlp_total", layer, warmup, repeat, HIDDEN_SIZE, INTERMEDIATE_SIZE, ms, variant)
    finally:
        for ptr in [gate, up, down, x, gate_out, up_out, mid, out]:
            if ptr:
                lib.qfast_cuda_free(ptr)


def run_summary(lib, qfast, layer: int, warmup: int, repeat: int, variant: str) -> None:
    prefix = f"model.language_model.layers.{layer}.mlp"
    gate = up = down = x = gate_out = up_out = mid = out = None
    try:
        gate = load_weight(lib, qfast, prefix, "gate_proj.weight")
        up = load_weight(lib, qfast, prefix, "up_proj.weight")
        down = load_weight(lib, qfast, prefix, "down_proj.weight")
        x_arr = (ctypes.c_float * HIDDEN_SIZE)(*make_hidden_x())
        x = alloc_f32(lib, HIDDEN_SIZE)
        gate_out = alloc_f32(lib, INTERMEDIATE_SIZE)
        up_out = alloc_f32(lib, INTERMEDIATE_SIZE)
        mid = alloc_f32(lib, INTERMEDIATE_SIZE)
        out = alloc_f32(lib, HIDDEN_SIZE)
        code = lib.qfast_cuda_copy_host_to_device(x, x_arr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy x failed: {code}")

        gemv = choose_gemv(lib, variant)
        gate_ms = bench_call("gate_gemv", warmup, repeat, lambda r: gemv(gate, x, gate_out, INTERMEDIATE_SIZE, HIDDEN_SIZE, r))
        up_ms = bench_call("up_gemv", warmup, repeat, lambda r: gemv(up, x, up_out, INTERMEDIATE_SIZE, HIDDEN_SIZE, r))
        down_ms = bench_call("down_gemv", warmup, repeat, lambda r: gemv(down, mid, out, HIDDEN_SIZE, INTERMEDIATE_SIZE, r))
        gate_up_silu_ms = bench_call(
            "gate_up_silu",
            warmup,
            repeat,
            lambda r: lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32(
                gate, up, x, mid, 1, INTERMEDIATE_SIZE, HIDDEN_SIZE, r
            ),
        )
        mlp_ms = bench_call(
            "mlp_total",
            warmup,
            repeat,
            lambda r: lib.qfast_int4_tile8x64_mlp_f32(
                gate, up, down, x, gate_out, up_out, mid, out, HIDDEN_SIZE, INTERMEDIATE_SIZE, r
            ),
        )

        print("mode: qfast-decode-mlp-gemv-bench")
        print("layer:", layer)
        print("variant:", variant)
        print("warmup:", warmup)
        print("repeat:", repeat)
        print("hidden:", HIDDEN_SIZE)
        print("intermediate:", INTERMEDIATE_SIZE)
        print("baseline_gate_ms:", round(gate_ms, 6))
        print("baseline_up_ms:", round(up_ms, 6))
        print("baseline_down_ms:", round(down_ms, 6))
        print("baseline_gate_plus_up_plus_down_ms:", round(gate_ms + up_ms + down_ms, 6))
        print("baseline_gate_up_silu_ms:", round(gate_up_silu_ms, 6))
        print("baseline_gate_up_silu_plus_down_ms:", round(gate_up_silu_ms + down_ms, 6))
        print("baseline_mlp_total_ms:", round(mlp_ms, 6))
    finally:
        for ptr in [gate, up, down, x, gate_out, up_out, mid, out]:
            if ptr:
                lib.qfast_cuda_free(ptr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--variant", choices=["baseline", "warpgroup"], default="baseline")
    parser.add_argument("--op", choices=["gate", "down", "gate_up_silu", "mlp_total"])
    args = parser.parse_args()

    qfast = QFastFile(ROOT / args.pack)
    lib = setup_lib()

    if args.op == "gate":
        run_gate(lib, qfast, args.layer, args.warmup, args.repeat, args.variant)
    elif args.op == "down":
        run_down(lib, qfast, args.layer, args.warmup, args.repeat, args.variant)
    elif args.op == "gate_up_silu":
        run_gate_up_silu(lib, qfast, args.layer, args.warmup, args.repeat, args.variant)
    elif args.op == "mlp_total":
        run_mlp_total(lib, qfast, args.layer, args.warmup, args.repeat, args.variant)
    else:
        run_summary(lib, qfast, args.layer, args.warmup, args.repeat, args.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
