#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qfast.pack.layouts import interleave_qkv_z_tile8x64
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, LINEAR_CHANNELS, LINEAR_VALUE_DIM, LINEAR_VALUE_HEADS


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int

    qkvz_args = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_qkv_z_proj_batch_baseline_f32.argtypes = qkvz_args
    lib.qfast_int4_qkv_z_proj_batch_baseline_f32.restype = ctypes.c_int
    lib.qfast_int4_qkv_z_proj_batch_grouped_v1_f32.argtypes = qkvz_args
    lib.qfast_int4_qkv_z_proj_batch_grouped_v1_f32.restype = ctypes.c_int
    lib.qfast_int4_qkv_z_proj_batch_grouped_v2_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_qkv_z_proj_batch_grouped_v2_f32.restype = ctypes.c_int
    return lib


def copy_bytes(lib, payload: bytes | bytearray):
    arr = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    ptr = lib.qfast_cuda_malloc_bytes(len(payload))
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(payload))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy bytes failed: {code}")
    return ptr


def make_input(lib, batch: int, hidden: int):
    values = [math.sin(i * 0.013 + token * 0.17) for token in range(batch) for i in range(hidden)]
    arr = (ctypes.c_float * len(values))(*values)
    ptr = lib.qfast_cuda_malloc_bytes(len(values) * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy input failed: {code}")
    return ptr


def copy_float_array_from_device(lib, ptr, count: int) -> np.ndarray:
    arr = (ctypes.c_float * count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, count * 4)
    if code != 0:
        raise RuntimeError(f"copy output failed: {code}")
    return np.ctypeslib.as_array(arr).copy()


def interleave_qkv_z_layout(qkv_payload: bytes, z_payload: bytes, channels: int, v_flat: int, hidden: int) -> bytearray:
    return bytearray(
        interleave_qkv_z_tile8x64(
            qkv_payload,
            z_payload,
            qkv_rows=channels,
            z_rows=v_flat,
            cols=hidden,
        )
    )


def parse_batches(value: str) -> list[int]:
    batches = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not batches or any(batch <= 0 for batch in batches):
        raise argparse.ArgumentTypeError("batches must be a comma-separated list of positive integers")
    return batches


def print_ncu_commands(args, batches: list[int]) -> None:
    script = "qfast/bench/bench_qkv_z_grouped_projection.py"
    sections = "--section SpeedOfLight --section SchedulerStats --section MemoryWorkloadAnalysis"
    metrics = (
        "gpu__time_duration.sum,"
        "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
        "smsp__pcsamp_warps_issue_stalled_long_scoreboard.sum,"
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,"
        "lts__t_sector_hit_rate.pct"
    )
    print("ncu_commands:")
    for variant in ("baseline", "v1", "v2"):
        for batch in batches:
            print(
                "  "
                f"ncu --target-processes all {sections} --metrics {metrics} "
                f"--kernel-name regex:qfast_int4_tile8x64_.* "
                f"{sys.executable} {script} --variant {variant} --batches {batch} "
                f"--repeat {args.repeat} --warmup {args.warmup} --layer {args.layer} --pack {args.pack}"
            )


def run_variant(lib, variant: str, qkv_ptr, z_ptr, grouped_ptr, x_ptr, out_qkv, out_z, batch: int, repeat: int):
    if variant == "baseline":
        return lib.qfast_int4_qkv_z_proj_batch_baseline_f32(
            qkv_ptr, z_ptr, x_ptr, out_qkv, out_z, batch, HIDDEN_SIZE, LINEAR_CHANNELS, V_FLAT, repeat
        )
    if variant == "v1":
        return lib.qfast_int4_qkv_z_proj_batch_grouped_v1_f32(
            qkv_ptr, z_ptr, x_ptr, out_qkv, out_z, batch, HIDDEN_SIZE, LINEAR_CHANNELS, V_FLAT, repeat
        )
    if variant == "v2":
        return lib.qfast_int4_qkv_z_proj_batch_grouped_v2_f32(
            grouped_ptr, x_ptr, out_qkv, out_z, batch, HIDDEN_SIZE, LINEAR_CHANNELS, V_FLAT, repeat
        )
    raise ValueError(f"unknown variant: {variant}")


def variant_label(variant: str) -> str:
    return {
        "baseline": "baseline_current_two_gemv",
        "v1": "grouped_v1_same_pack_tilepair",
        "v2": "grouped_v2_interleaved_tile_layout",
    }[variant]


V_FLAT = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batches", type=parse_batches, default=parse_batches("1,4,8"))
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--variant", choices=["all", "baseline", "v1", "v2"], default="all")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--print-ncu", action="store_true")
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    args = parser.parse_args()
    if args.print_ncu:
        print_ncu_commands(args, args.batches)
        return 0

    qfast = QFastFile(ROOT / args.pack)
    prefix = f"model.language_model.layers.{args.layer}.linear_attn"
    qkv_payload = qfast.read_tensor_bytes(f"{prefix}.in_proj_qkv.weight")
    z_payload = qfast.read_tensor_bytes(f"{prefix}.in_proj_z.weight")
    grouped_payload = interleave_qkv_z_layout(qkv_payload, z_payload, LINEAR_CHANNELS, V_FLAT, HIDDEN_SIZE)

    variants = ["baseline", "v1", "v2"] if args.variant == "all" else [args.variant]
    lib = setup_lib()
    qkv_ptr = z_ptr = grouped_ptr = None
    try:
        qkv_ptr = copy_bytes(lib, qkv_payload)
        z_ptr = copy_bytes(lib, z_payload)
        grouped_ptr = copy_bytes(lib, grouped_payload)
        print("mode: qkv-z-grouped-projection-microbench")
        print("layer:", args.layer)
        print("hidden:", HIDDEN_SIZE)
        print("channels:", LINEAR_CHANNELS)
        print("v_flat:", V_FLAT)
        print("qkv_bytes:", len(qkv_payload))
        print("z_bytes:", len(z_payload))
        print("grouped_v2_bytes:", len(grouped_payload))
        for batch in args.batches:
            x_ptr = out_qkv = out_z = base_qkv = base_z = None
            try:
                x_ptr = make_input(lib, batch, HIDDEN_SIZE)
                out_qkv = lib.qfast_cuda_malloc_bytes(batch * LINEAR_CHANNELS * 4)
                out_z = lib.qfast_cuda_malloc_bytes(batch * V_FLAT * 4)
                if not out_qkv or not out_z:
                    raise RuntimeError("cuda malloc failed")

                if args.check and any(variant != "baseline" for variant in variants):
                    code = run_variant(lib, "baseline", qkv_ptr, z_ptr, grouped_ptr, x_ptr, out_qkv, out_z, batch, 1)
                    if code != 0:
                        raise RuntimeError(f"baseline correctness run failed: {code}")
                    base_qkv = copy_float_array_from_device(lib, out_qkv, batch * LINEAR_CHANNELS)
                    base_z = copy_float_array_from_device(lib, out_z, batch * V_FLAT)

                for variant in variants:
                    code = run_variant(
                        lib, variant, qkv_ptr, z_ptr, grouped_ptr, x_ptr, out_qkv, out_z, batch, args.warmup
                    )
                    if code != 0:
                        raise RuntimeError(f"{variant} warmup failed: {code}")
                    start = time.perf_counter()
                    code = run_variant(
                        lib, variant, qkv_ptr, z_ptr, grouped_ptr, x_ptr, out_qkv, out_z, batch, args.repeat
                    )
                    seconds = time.perf_counter() - start
                    if code != 0:
                        raise RuntimeError(f"{variant} bench failed: {code}")
                    qkv_err = z_err = 0.0
                    if args.check and variant != "baseline":
                        got_qkv = copy_float_array_from_device(lib, out_qkv, batch * LINEAR_CHANNELS)
                        got_z = copy_float_array_from_device(lib, out_z, batch * V_FLAT)
                        qkv_err = float(np.max(np.abs(got_qkv - base_qkv)))
                        z_err = float(np.max(np.abs(got_z - base_z)))
                    print(
                        "result:"
                        f" variant={variant_label(variant)}"
                        f" batch={batch}"
                        f" repeat={args.repeat}"
                        f" seconds={seconds:.6f}"
                        f" ms_per_call={seconds * 1000 / args.repeat:.6f}"
                        f" ms_per_token={seconds * 1000 / (args.repeat * batch):.6f}"
                        f" qkv_max_abs_err={qkv_err:.9g}"
                        f" z_max_abs_err={z_err:.9g}"
                    )
            finally:
                for ptr in (x_ptr, out_qkv, out_z):
                    if ptr:
                        lib.qfast_cuda_free(ptr)
    finally:
        for ptr in (qkv_ptr, z_ptr, grouped_ptr):
            if ptr:
                lib.qfast_cuda_free(ptr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
