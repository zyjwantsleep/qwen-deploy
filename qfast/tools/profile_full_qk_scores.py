#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, HIDDEN_SIZE


LIB = ROOT / "qfast" / "libqfast_kernels.so"


def setup_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_full_qk_scores_profile_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_full_qk_scores_profile_f32.restype = ctypes.c_int
    lib.qfast_full_qk_scores_profile_chunk_f32.argtypes = lib.qfast_full_qk_scores_profile_f32.argtypes
    lib.qfast_full_qk_scores_profile_chunk_f32.restype = ctypes.c_int
    return lib


def copy_floats(lib, count: int, phase: float):
    values = [math.sin(i * 0.017 + phase) for i in range(count)]
    arr = (ctypes.c_float * count)(*values)
    ptr = lib.qfast_cuda_malloc_bytes(count * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, count * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy failed: {code}")
    return ptr


def bench_case(
    lib,
    *,
    seq_len: int,
    chunk: int,
    num_heads: int,
    head_dim: int,
    repeat: int,
    kernel: str,
) -> dict[str, Any]:
    query = cache = scratch = None
    flat = num_heads * head_dim
    try:
        query = copy_floats(lib, chunk * flat, 0.11)
        cache = copy_floats(lib, (seq_len + chunk) * flat, 0.23)
        scratch_rows = chunk if kernel == "chunk_launch" else 1
        scratch = lib.qfast_cuda_malloc_bytes(scratch_rows * num_heads * (seq_len + chunk) * 4)
        if not scratch:
            raise RuntimeError("cuda malloc failed")
        fn = (
            lib.qfast_full_qk_scores_profile_chunk_f32
            if kernel == "chunk_launch"
            else lib.qfast_full_qk_scores_profile_f32
        )
        warm = fn(query, cache, scratch, chunk, seq_len, num_heads, head_dim, 3)
        if warm != 0:
            raise RuntimeError(f"warmup failed: {warm}")
        start = time.perf_counter()
        code = fn(query, cache, scratch, chunk, seq_len, num_heads, head_dim, repeat)
        seconds = time.perf_counter() - start
        if code != 0:
            raise RuntimeError(f"qk scores failed: {code}")
    finally:
        for ptr in (query, cache, scratch):
            if ptr:
                lib.qfast_cuda_free(ptr)
    score_ops = repeat * chunk * num_heads * (seq_len + (chunk + 1) / 2) * head_dim * 2
    bytes_read = repeat * chunk * num_heads * (seq_len + (chunk + 1) / 2) * head_dim * 4
    return {
        "seq_len": seq_len,
        "chunk": chunk,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "kernel": kernel,
        "repeat": repeat,
        "seconds": seconds,
        "ms_per_chunk": seconds * 1000 / repeat,
        "ms_per_token": seconds * 1000 / (repeat * chunk),
        "score_gop_per_s": score_ops / seconds / 1.0e9,
        "estimated_read_gb_per_s": bytes_read / seconds / 1.0e9,
    }


def run_ncu(args: argparse.Namespace) -> dict[str, Any]:
    ncu = shutil.which("ncu")
    if not ncu:
        return {"available": False, "reason": "ncu not found"}
    cmd = [
        ncu,
        "--target-processes",
        "all",
        "--kernel-name",
        "qfast_full_attention_profile_qk_scores_kernel",
        "--metrics",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sectors.avg.pct_of_peak_sustained_elapsed,smsp__warps_active.avg.pct_of_peak_sustained_active",
        sys.executable,
        str(Path(__file__).resolve()),
        "--seq-lens",
        str(args.ncu_seq),
        "--chunks",
        str(args.ncu_chunk),
        "--head-dims",
        str(args.ncu_head_dim),
        "--repeat",
        str(args.ncu_repeat),
        "--out",
        str(ROOT / "qfast/profiles/full_qk_scores_ncu_inner.json"),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"available": True, "returncode": proc.returncode, "stdout_tail": proc.stdout[-8000:]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Microbenchmark qfast full-attention QK score kernel.")
    parser.add_argument("--seq-lens", default="128,256,512,1024,2048")
    parser.add_argument("--chunks", default="1,8,16,32,64")
    parser.add_argument("--head-dims", default=str(FULL_HEAD_DIM))
    parser.add_argument("--heads", type=int, default=FULL_NUM_HEADS)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--kernels", default="token_launch,chunk_launch")
    parser.add_argument("--ncu", action="store_true")
    parser.add_argument("--ncu-seq", type=int, default=1024)
    parser.add_argument("--ncu-chunk", type=int, default=64)
    parser.add_argument("--ncu-head-dim", type=int, default=FULL_HEAD_DIM)
    parser.add_argument("--ncu-repeat", type=int, default=5)
    parser.add_argument("--out", default="qfast/profiles/full_qk_scores_latest.json")
    args = parser.parse_args()

    seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
    chunks = [int(x) for x in args.chunks.split(",") if x.strip()]
    head_dims = [int(x) for x in args.head_dims.split(",") if x.strip()]
    kernels = [x.strip() for x in args.kernels.split(",") if x.strip()]
    lib = setup_lib()
    rows = []
    for kernel in kernels:
        for head_dim in head_dims:
            for seq_len in seq_lens:
                for chunk in chunks:
                    rows.append(
                        bench_case(
                            lib,
                            seq_len=seq_len,
                            chunk=chunk,
                            num_heads=args.heads,
                            head_dim=head_dim,
                            repeat=args.repeat,
                            kernel=kernel,
                        )
                    )

    comparisons = []
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    for row in rows:
        key = (int(row["seq_len"]), int(row["chunk"]), int(row["head_dim"]))
        grouped.setdefault(key, {})[str(row["kernel"])] = row
    for (seq_len, chunk, head_dim), items in sorted(grouped.items()):
        base = items.get("token_launch")
        tiled = items.get("chunk_launch")
        if base and tiled:
            comparisons.append(
                {
                    "seq_len": seq_len,
                    "chunk": chunk,
                    "head_dim": head_dim,
                    "token_launch_ms_per_token": base["ms_per_token"],
                    "chunk_launch_ms_per_token": tiled["ms_per_token"],
                    "chunk_launch_speedup": base["ms_per_token"] / tiled["ms_per_token"]
                    if tiled["ms_per_token"] > 0
                    else None,
                }
            )

    result = {
        "mode": "qfast-full-qk-scores-profile",
        "heads": args.heads,
        "hidden_size_reference": HIDDEN_SIZE,
        "rows": rows,
        "comparisons": comparisons,
        "interpretation": {
            "kernel_shape": "one block per head, one launch per token; QK scores loop over seq inside each block",
            "chunk_launch_shape": "one launch per chunk with grid(head, token); still scans seq inside each block, but removes per-token launch overhead",
            "what_to_check": "linear seq scaling indicates historical KV scan; low estimated bandwidth and low GOP/s indicates naive launch/block shape rather than saturating memory or compute",
        },
    }
    if args.ncu:
        result["ncu"] = run_ncu(args)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    for row in rows:
        if row["seq_len"] in (128, 1024, 2048) and row["chunk"] in (1, 64):
            print(
                "case:",
                row["kernel"],
                "seq", row["seq_len"],
                "chunk", row["chunk"],
                "head_dim", row["head_dim"],
                "ms_tok", round(row["ms_per_token"], 6),
                "gops", round(row["score_gop_per_s"], 3),
                "read_gbs", round(row["estimated_read_gb_per_s"], 3),
            )
    for item in comparisons:
        if item["seq_len"] in (1024, 2048) and item["chunk"] == 64:
            print(
                "compare:",
                "seq", item["seq_len"],
                "chunk", item["chunk"],
                "head_dim", item["head_dim"],
                "token_ms", round(item["token_launch_ms_per_token"], 6),
                "chunk_ms", round(item["chunk_launch_ms_per_token"], 6),
                "speedup", round(item["chunk_launch_speedup"], 6),
            )
    if args.ncu:
        print("ncu:", json.dumps(result.get("ncu", {}), sort_keys=True)[:1000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
