#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import (
    FULL_HEAD_DIM,
    FULL_NUM_HEADS,
    FULL_NUM_KV_HEADS,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LINEAR_CHANNELS,
    LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS,
)


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    gemv_args = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_batch_f32.argtypes = gemv_args
    lib.qfast_int4_tile8x64_gemv_batch_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_batch4_f32.argtypes = gemv_args
    lib.qfast_int4_tile8x64_gemv_batch4_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_batch8_f32.argtypes = gemv_args
    lib.qfast_int4_tile8x64_gemv_batch8_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32.argtypes = (
        lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.argtypes
    )
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch8_f32.argtypes = (
        lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.argtypes
    )
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch8_f32.restype = ctypes.c_int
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


def make_input(lib, batch: int, cols: int):
    values = [math.sin(i * 0.017 + token * 0.13) for token in range(batch) for i in range(cols)]
    arr = (ctypes.c_float * len(values))(*values)
    ptr = lib.qfast_cuda_malloc_bytes(len(values) * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy input failed: {code}")
    return ptr


def time_call(fn, repeat: int) -> float:
    fn(5)
    start = time.perf_counter()
    fn(repeat)
    return time.perf_counter() - start


def bench_single(lib, weight, batch: int, rows: int, cols: int, repeat: int, name: str) -> list[dict[str, Any]]:
    x = out = None
    rows_out: list[dict[str, Any]] = []
    try:
        x = make_input(lib, batch, cols)
        out = lib.qfast_cuda_malloc_bytes(batch * rows * 4)
        if not out:
            raise RuntimeError("cuda malloc failed")

        def run_v1(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_batch_f32(weight, x, out, batch, rows, cols, rep)
            if code != 0:
                raise RuntimeError(f"{name} v1 failed: {code}")

        def run_batch4(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_batch4_f32(weight, x, out, batch, rows, cols, rep)
            if code != 0:
                raise RuntimeError(f"{name} batch4 failed: {code}")

        def run_batch8(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_batch8_f32(weight, x, out, batch, rows, cols, rep)
            if code != 0:
                raise RuntimeError(f"{name} batch8 failed: {code}")

        for kernel, runner in (
            ("v1_token_gemv", run_v1),
            ("batch4_weight_reuse", run_batch4),
            ("batch8_weight_reuse", run_batch8),
        ):
            seconds = time_call(runner, repeat)
            rows_out.append(
                {
                    "projection": name,
                    "kernel": kernel,
                    "batch": batch,
                    "rows": rows,
                    "cols": cols,
                    "repeat": repeat,
                    "seconds": seconds,
                    "ms_per_call": seconds * 1000 / repeat,
                    "ms_per_token": seconds * 1000 / (repeat * batch),
                }
            )
    finally:
        for ptr in (x, out):
            if ptr:
                lib.qfast_cuda_free(ptr)
    return rows_out


def bench_gate_up(lib, gate, up, batch: int, repeat: int) -> list[dict[str, Any]]:
    x = out = None
    rows = INTERMEDIATE_SIZE
    cols = HIDDEN_SIZE
    try:
        x = make_input(lib, batch, cols)
        out = lib.qfast_cuda_malloc_bytes(batch * rows * 4)
        if not out:
            raise RuntimeError("cuda malloc failed")

        def run_v1(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32(
                gate, up, x, out, batch, rows, cols, rep
            )
            if code != 0:
                raise RuntimeError(f"gate_up_silu v1 failed: {code}")

        def run_batch4(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32(
                gate, up, x, out, batch, rows, cols, rep
            )
            if code != 0:
                raise RuntimeError(f"gate_up_silu batch4 failed: {code}")

        def run_batch8(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_dual_gemv_silu_batch8_f32(
                gate, up, x, out, batch, rows, cols, rep
            )
            if code != 0:
                raise RuntimeError(f"gate_up_silu batch8 failed: {code}")

        out_rows = []
        for kernel, runner in (
            ("v1_token_gemv", run_v1),
            ("batch4_weight_reuse", run_batch4),
            ("batch8_weight_reuse", run_batch8),
        ):
            seconds = time_call(runner, repeat)
            out_rows.append(
                {
                    "projection": "mlp_gate_up_silu",
                    "kernel": kernel,
                    "batch": batch,
                    "rows": rows,
                    "cols": cols,
                    "repeat": repeat,
                    "seconds": seconds,
                    "ms_per_call": seconds * 1000 / repeat,
                    "ms_per_token": seconds * 1000 / (repeat * batch),
                }
            )
        return out_rows
    finally:
        for ptr in (x, out):
            if ptr:
                lib.qfast_cuda_free(ptr)


def bench_mlp_v1(lib, gate, up, down, batch: int, repeat: int) -> dict[str, Any]:
    x = mid = out = None
    try:
        x = make_input(lib, batch, HIDDEN_SIZE)
        mid = lib.qfast_cuda_malloc_bytes(batch * INTERMEDIATE_SIZE * 4)
        out = lib.qfast_cuda_malloc_bytes(batch * HIDDEN_SIZE * 4)
        if not all((mid, out)):
            raise RuntimeError("cuda malloc failed")

        def run(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_mlp_batch_f32(
                gate, up, down, x, mid, out, batch, HIDDEN_SIZE, INTERMEDIATE_SIZE, rep
            )
            if code != 0:
                raise RuntimeError(f"mlp v1 failed: {code}")

        seconds = time_call(run, repeat)
        return {
            "projection": "mlp_gate_up_down",
            "kernel": "v1_token_gemv",
            "batch": batch,
            "rows": None,
            "cols": None,
            "repeat": repeat,
            "seconds": seconds,
            "ms_per_call": seconds * 1000 / repeat,
            "ms_per_token": seconds * 1000 / (repeat * batch),
        }
    finally:
        for ptr in (x, mid, out):
            if ptr:
                lib.qfast_cuda_free(ptr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Microbenchmark INT4_TILE8X64 projection kernels for decode vs prefill batch.")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batches", default="1,2,4,8,16,32,64")
    parser.add_argument("--repeat", type=int, default=80)
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--include-full-attention", action="store_true")
    parser.add_argument("--only-full-attention", action="store_true")
    parser.add_argument("--out", default="qfast/profiles/int4_projection_microbench_latest.json")
    args = parser.parse_args()

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    qfast = QFastFile(ROOT / args.pack)
    layer = args.layer
    lib = setup_lib()
    ptrs = []
    rows: list[dict[str, Any]] = []
    try:
        prefix = f"model.language_model.layers.{layer}"
        gate = up = down = qkv = o_proj = None
        if not args.only_full_attention:
            gate = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.mlp.gate_proj.weight"))
            up = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.mlp.up_proj.weight"))
            down = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.mlp.down_proj.weight"))
            qkv = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.linear_attn.in_proj_qkv.weight"))
            o_proj = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.linear_attn.out_proj.weight"))
            ptrs = [gate, up, down, qkv, o_proj]
        full_ptrs: dict[str, int] = {}
        full_prefix = f"{prefix}.self_attn"
        full_specs = {
            "full_q": (f"{full_prefix}.q_proj.weight", FULL_NUM_HEADS * FULL_HEAD_DIM * 2, HIDDEN_SIZE),
            "full_k": (f"{full_prefix}.k_proj.weight", FULL_NUM_KV_HEADS * FULL_HEAD_DIM, HIDDEN_SIZE),
            "full_v": (f"{full_prefix}.v_proj.weight", FULL_NUM_KV_HEADS * FULL_HEAD_DIM, HIDDEN_SIZE),
            "full_o": (f"{full_prefix}.o_proj.weight", HIDDEN_SIZE, FULL_NUM_HEADS * FULL_HEAD_DIM),
        }
        missing_full = []
        if args.include_full_attention:
            for _, (tensor_name, _, _) in full_specs.items():
                if tensor_name not in qfast._by_name:
                    missing_full.append(tensor_name)
            if not missing_full:
                for proj_name, (tensor_name, _, _) in full_specs.items():
                    full_ptrs[proj_name] = copy_bytes(lib, qfast.read_tensor_bytes(tensor_name))
                ptrs.extend(full_ptrs.values())

        for batch in batches:
            if not args.only_full_attention:
                rows.extend(bench_gate_up(lib, gate, up, batch, args.repeat))
                rows.extend(bench_single(lib, down, batch, HIDDEN_SIZE, INTERMEDIATE_SIZE, args.repeat, "mlp_down"))
                rows.extend(bench_single(lib, qkv, batch, LINEAR_CHANNELS, HIDDEN_SIZE, args.repeat, "linear_qkv"))
                rows.extend(
                    bench_single(
                        lib,
                        o_proj,
                        batch,
                        HIDDEN_SIZE,
                        LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
                        args.repeat,
                        "linear_o",
                    )
                )
            if args.include_full_attention and not missing_full:
                for proj_name, (_, proj_rows, proj_cols) in full_specs.items():
                    rows.extend(bench_single(lib, full_ptrs[proj_name], batch, proj_rows, proj_cols, args.repeat, proj_name))
            if not args.only_full_attention:
                rows.append(bench_mlp_v1(lib, gate, up, down, batch, args.repeat))
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    by_projection: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        by_projection.setdefault(row["projection"], {}).setdefault(row["kernel"], []).append(row)

    comparisons: list[dict[str, Any]] = []
    for projection, kernels in by_projection.items():
        v1 = {row["batch"]: row for row in kernels.get("v1_token_gemv", [])}
        b4 = {row["batch"]: row for row in kernels.get("batch4_weight_reuse", [])}
        b8 = {row["batch"]: row for row in kernels.get("batch8_weight_reuse", [])}
        for batch in sorted(set(v1) & set(b4)):
            comparisons.append(
                {
                    "projection": projection,
                    "batch": batch,
                    "v1_ms_per_token": v1[batch]["ms_per_token"],
                    "batch4_ms_per_token": b4[batch]["ms_per_token"],
                    "batch8_ms_per_token": b8.get(batch, {}).get("ms_per_token"),
                    "batch4_speedup": v1[batch]["ms_per_token"] / b4[batch]["ms_per_token"]
                    if b4[batch]["ms_per_token"] > 0
                    else None,
                    "batch8_vs_v1_speedup": v1[batch]["ms_per_token"] / b8[batch]["ms_per_token"]
                    if batch in b8 and b8[batch]["ms_per_token"] > 0
                    else None,
                    "batch8_vs_batch4_speedup": b4[batch]["ms_per_token"] / b8[batch]["ms_per_token"]
                    if batch in b8 and b8[batch]["ms_per_token"] > 0
                    else None,
                }
            )

    result = {
        "mode": "qfast-int4-projection-microbench",
        "layer": layer,
        "repeat": args.repeat,
        "batches": batches,
        "include_full_attention": bool(args.include_full_attention),
        "only_full_attention": bool(args.only_full_attention),
        "missing_full_attention_tensors": missing_full if args.include_full_attention else [],
        "rows": rows,
        "comparisons": comparisons,
        "interpretation": {
            "current_v1_shape": "grid(row_tile, token): weight is reread independently for each token, decode-friendly but prefill-batch unfriendly",
            "batch4_shape": "grid(row_tile, token_group_of_4): reuses each INT4 weight tile across four tokens",
            "batch8_shape": "grid(row_tile, token_group_of_8): reuses each INT4 weight tile across eight tokens with higher register pressure",
            "decision_rule": "if batch8 beats batch4 for batch>=16 projections, use it in prefill; otherwise keep batch4 and turn to attention/scan/BF16 full QKV",
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("layer:", layer)
    print("repeat:", args.repeat)
    for item in comparisons:
        if item["batch"] in (1, 4, 16, 64):
            print(
                "compare:",
                item["projection"],
                "batch:",
                item["batch"],
                "v1_ms_tok:",
                round(item["v1_ms_per_token"], 6),
                "batch4_ms_tok:",
                round(item["batch4_ms_per_token"], 6),
                "batch8_ms_tok:",
                round(item["batch8_ms_per_token"], 6) if item["batch8_ms_per_token"] is not None else None,
                "speedup:",
                round(item["batch4_speedup"], 6),
                "batch8_vs_batch4:",
                round(item["batch8_vs_batch4_speedup"], 6)
                if item["batch8_vs_batch4_speedup"] is not None
                else None,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
