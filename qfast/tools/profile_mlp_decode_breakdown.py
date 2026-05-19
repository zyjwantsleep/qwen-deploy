#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_LAYERS


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def parse_layers(text: str) -> list[int]:
    text = text.strip()
    if text == "all":
        return list(range(NUM_LAYERS))
    layers = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not layers or any(layer < 0 or layer >= NUM_LAYERS for layer in layers):
        raise argparse.ArgumentTypeError(f"expected comma-separated layers in [0,{NUM_LAYERS - 1}] or all")
    return layers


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
    ]
    lib.qfast_int4_tile8x64_gemv_f32.argtypes = gemv_args
    lib.qfast_int4_tile8x64_gemv_f32.restype = ctypes.c_int
    lib.qfast_silu_mul_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_silu_mul_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_dual_gemv_f32.restype = ctypes.c_int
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


def copy_bytes(lib, payload: bytes) -> int:
    arr = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    ptr = int(lib.qfast_cuda_malloc_bytes(len(payload)) or 0)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(payload))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy bytes failed: {code}")
    return ptr


def make_input(lib, seed: int) -> int:
    values = [math.sin(seed * 0.071 + i * 0.017) for i in range(HIDDEN_SIZE)]
    arr = (ctypes.c_float * len(values))(*values)
    ptr = int(lib.qfast_cuda_malloc_bytes(len(values) * 4) or 0)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy input failed: {code}")
    return ptr


def malloc(lib, floats: int) -> int:
    ptr = int(lib.qfast_cuda_malloc_bytes(int(floats) * 4) or 0)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    return ptr


def time_kernel(name: str, repeat: int, runner: Callable[[int], None]) -> dict[str, Any]:
    runner(max(1, min(5, repeat)))
    start = time.perf_counter()
    runner(repeat)
    seconds = time.perf_counter() - start
    return {
        "component": name,
        "repeat": repeat,
        "seconds": seconds,
        "ms": seconds * 1000 / repeat,
    }


def profile_layer(lib, qfast: QFastFile, layer: int, repeat: int) -> dict[str, Any]:
    prefix = f"model.language_model.layers.{layer}.mlp"
    ptrs: list[int] = []
    try:
        gate = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.gate_proj.weight"))
        up = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.up_proj.weight"))
        down = copy_bytes(lib, qfast.read_tensor_bytes(f"{prefix}.down_proj.weight"))
        x = make_input(lib, layer)
        gate_out = malloc(lib, INTERMEDIATE_SIZE)
        up_out = malloc(lib, INTERMEDIATE_SIZE)
        mid = malloc(lib, INTERMEDIATE_SIZE)
        out = malloc(lib, HIDDEN_SIZE)
        ptrs.extend([gate, up, down, x, gate_out, up_out, mid, out])

        def run_gate(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_f32(gate, x, gate_out, INTERMEDIATE_SIZE, HIDDEN_SIZE, rep)
            if code != 0:
                raise RuntimeError(f"gate_proj failed: {code}")

        def run_up(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_f32(up, x, up_out, INTERMEDIATE_SIZE, HIDDEN_SIZE, rep)
            if code != 0:
                raise RuntimeError(f"up_proj failed: {code}")

        def run_activation(rep: int) -> None:
            code = lib.qfast_silu_mul_f32(gate_out, up_out, mid, INTERMEDIATE_SIZE, rep)
            if code != 0:
                raise RuntimeError(f"activation failed: {code}")

        def run_down(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_gemv_f32(down, mid, out, HIDDEN_SIZE, INTERMEDIATE_SIZE, rep)
            if code != 0:
                raise RuntimeError(f"down_proj failed: {code}")

        def run_dual_gate_up(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_dual_gemv_f32(
                gate, up, x, gate_out, up_out, INTERMEDIATE_SIZE, HIDDEN_SIZE, rep
            )
            if code != 0:
                raise RuntimeError(f"dual_gate_up failed: {code}")

        def run_fused_gate_up_silu(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32(
                gate, up, x, mid, 1, INTERMEDIATE_SIZE, HIDDEN_SIZE, rep
            )
            if code != 0:
                raise RuntimeError(f"fused_gate_up_silu failed: {code}")

        def run_split_mlp_total(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_mlp_f32(
                gate, up, down, x, gate_out, up_out, mid, out, HIDDEN_SIZE, INTERMEDIATE_SIZE, rep
            )
            if code != 0:
                raise RuntimeError(f"split_mlp_total failed: {code}")

        def run_fused_mlp_total(rep: int) -> None:
            code = lib.qfast_int4_tile8x64_mlp_batch_f32(
                gate, up, down, x, mid, out, 1, HIDDEN_SIZE, INTERMEDIATE_SIZE, rep
            )
            if code != 0:
                raise RuntimeError(f"fused_mlp_total failed: {code}")

        rows = [
            time_kernel("gate_proj", repeat, run_gate),
            time_kernel("up_proj", repeat, run_up),
            time_kernel("activation_silu_mul", repeat, run_activation),
            time_kernel("down_proj", repeat, run_down),
            time_kernel("dual_gate_up_no_activation", repeat, run_dual_gate_up),
            time_kernel("fused_gate_up_silu", repeat, run_fused_gate_up_silu),
            time_kernel("split_mlp_total", repeat, run_split_mlp_total),
            time_kernel("fused_mlp_total", repeat, run_fused_mlp_total),
        ]
    finally:
        for ptr in ptrs:
            if ptr:
                lib.qfast_cuda_free(ptr)

    by_name = {row["component"]: row for row in rows}
    split_sum = sum(
        by_name[name]["ms"] for name in ("gate_proj", "up_proj", "activation_silu_mul", "down_proj")
    )
    gate_up_sum = by_name["gate_proj"]["ms"] + by_name["up_proj"]["ms"]
    return {
        "layer": layer,
        "rows": rows,
        "derived": {
            "split_components_sum_ms": split_sum,
            "separate_gate_up_sum_ms": gate_up_sum,
            "dual_gate_up_speedup_vs_separate": gate_up_sum / by_name["dual_gate_up_no_activation"]["ms"],
            "fused_gate_up_silu_speedup_vs_gate_up_plus_activation": (
                gate_up_sum + by_name["activation_silu_mul"]["ms"]
            )
            / by_name["fused_gate_up_silu"]["ms"],
            "fused_mlp_speedup_vs_split_components": split_sum / by_name["fused_mlp_total"]["ms"],
            "down_share_of_split_sum": by_name["down_proj"]["ms"] / split_sum,
            "gate_up_silu_share_of_fused_mlp": by_name["fused_gate_up_silu"]["ms"]
            / by_name["fused_mlp_total"]["ms"],
        },
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_component: dict[str, list[float]] = {}
    for layer_row in rows:
        for row in layer_row["rows"]:
            by_component.setdefault(row["component"], []).append(float(row["ms"]))
    return [
        {
            "component": component,
            "layers": len(values),
            "ms_mean": mean(values),
            "ms_min": min(values),
            "ms_max": max(values),
        }
        for component, values in sorted(by_component.items())
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile single-token INT4 MLP decode breakdown.")
    parser.add_argument("--layers", type=parse_layers, default=parse_layers("0,1,3,7"))
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--out", default="qfast/profiles/mlp_decode_breakdown_latest.json")
    args = parser.parse_args()

    if args.repeat <= 0:
        raise SystemExit("--repeat must be positive")

    lib = setup_lib()
    qfast = QFastFile(ROOT / args.pack)
    layer_rows = [profile_layer(lib, qfast, layer, args.repeat) for layer in args.layers]
    summary = aggregate(layer_rows)
    result = {
        "mode": "qfast-mlp-decode-breakdown",
        "repeat": args.repeat,
        "layers": args.layers,
        "pack": args.pack,
        "summary": summary,
        "layers_detail": layer_rows,
        "notes": [
            "gate_proj/up_proj/activation/down_proj are separate baseline timings.",
            "fused_gate_up_silu is the current grouped gate/up decode direction.",
            "fused_mlp_total uses the existing batch=1 MLP path and is closest to current fused gate/up+silu plus down microbench behavior.",
        ],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("repeat:", args.repeat)
    print("layers:", ",".join(str(x) for x in args.layers))
    for row in summary:
        print(
            f"  {row['component']}: mean={row['ms_mean']:.6f}ms "
            f"min={row['ms_min']:.6f} max={row['ms_max']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
