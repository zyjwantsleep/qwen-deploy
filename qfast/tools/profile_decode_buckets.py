#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


KERNELS_PER_RECORD = {
    "decode_final_norm": 2,
    "lm_head": 1,
    "sampling_argmax": 2,
    "token_embedding": 1,
    "input_norm": 2,
    "int4_qkv_z_projection": 1,
    "int4_a_b_projection": 1,
    "linear_attention_scan": 2,
    "int4_o_projection": 1,
    "residual_norm": 3,
    "int4_gate_up_silu": 1,
    "int4_down": 1,
    "down_residual": 1,
    "full_qkv_projection": 3,
    "rope_kv_write_attention": 1,
    "full_int4_o_projection": 1,
    "int4_qkv_only_projection": 1,
    "int4_z_only_projection": 1,
    "int4_a_only_projection": 1,
    "int4_b_only_projection": 1,
}

BUCKET_NOTES = {
    "full_attention_rope_kv_scan_fused": (
        "Fused full-attention decode kernel event. Includes Q/K norm/RoPE-like work, current KV write, "
        "historical KV load/scan, softmax/value mix, and splitseq tile+merge work when enabled."
    ),
    "wall_event_gap": (
        "Outer wall time minus CUDA-event-visible operator time. In this profiling mode it includes "
        "Python/C++ dispatch, launch/synchronization overhead, and profiler event overhead."
    ),
}


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def bucket_for(row: dict[str, Any]) -> str:
    op = str(row["op_name"])
    layer_type = str(row["layer_type_name"])
    if op == "rope_kv_write_attention":
        return "full_attention_rope_kv_scan_fused"
    if op in {"full_qkv_projection", "full_int4_o_projection"}:
        return "full_attention_qkv_o_projection"
    if op in {
        "int4_qkv_z_projection",
        "int4_a_b_projection",
        "int4_o_projection",
        "int4_qkv_only_projection",
        "int4_z_only_projection",
        "int4_a_only_projection",
        "int4_b_only_projection",
    }:
        return "linear_attention_projection"
    if op == "linear_attention_scan":
        return "linear_attention_scan"
    if op in {"int4_gate_up_silu", "int4_down"}:
        return "mlp_int4"
    if op in {"input_norm", "residual_norm", "down_residual", "decode_final_norm"}:
        return "norm_residual"
    if op == "lm_head":
        return "lm_head"
    if op == "sampling_argmax":
        return "sampling"
    if op == "token_embedding":
        return "token_embedding"
    if layer_type == "full_attention":
        return "full_attention_other"
    if layer_type == "linear_attention":
        return "linear_attention_other"
    return "other"


def profile_env(disable_splitseq: bool) -> dict[str, str]:
    env = os.environ.copy()
    if disable_splitseq:
        env["QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"] = "0"
    else:
        env.pop("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ", None)
        env.pop("QFAST_FULL_ATTN_SPLITSEQ_TILE", None)
    return env


def run_decode_profile(
    *,
    python: str,
    model_dir: str,
    qfast_path: str,
    prompt_tokens: int,
    new_tokens: int,
    max_seq_margin: int,
    out_rel: str,
    disable_splitseq: bool,
) -> dict[str, Any]:
    max_seq = prompt_tokens + new_tokens + max_seq_margin
    command = [
        python,
        "qfast/tools/profile_decode_events.py",
        "--model-dir",
        model_dir,
        "--qfast-path",
        qfast_path,
        "--prompt-tokens",
        str(prompt_tokens),
        "--new-tokens",
        str(new_tokens),
        "--max-seq",
        str(max_seq),
        "--out",
        out_rel,
    ]
    start = time.perf_counter()
    proc = subprocess.run(
        command,
        cwd=ROOT,
        env=profile_env(disable_splitseq),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return {
        "command": command,
        "returncode": proc.returncode,
        "seconds": time.perf_counter() - start,
        "output": proc.stdout,
        "ok": proc.returncode == 0,
        "profile_path": out_rel,
    }


def summarize_profile(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = [
        row
        for row in data["records"]
        if row["op_name"] not in {"layer_total", "decode_layers_total"}
    ]
    steps = int(data["new_tokens"])
    wall_ms = float(data["decode_wall_seconds"]) * 1000.0
    measured_ms = sum(float(row["ms"]) for row in records)
    gap_ms = wall_ms - measured_ms

    by_bucket: dict[str, float] = defaultdict(float)
    by_bucket_op: dict[str, float] = defaultdict(float)
    by_layer_type_bucket: dict[str, float] = defaultdict(float)
    launch_estimate_by_bucket: dict[str, int] = defaultdict(int)
    record_count_by_bucket: dict[str, int] = defaultdict(int)

    for row in records:
        bucket = bucket_for(row)
        op = str(row["op_name"])
        ms = float(row["ms"])
        by_bucket[bucket] += ms
        by_bucket_op[f"{bucket}::{op}"] += ms
        by_layer_type_bucket[f"{row['layer_type_name']}::{bucket}"] += ms
        launch_estimate_by_bucket[bucket] += KERNELS_PER_RECORD.get(op, 1)
        record_count_by_bucket[bucket] += 1

    def rows_from(mapping: dict[str, float], total: float) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "ms": ms,
                "ms_per_token": ms / steps if steps > 0 else 0.0,
                "event_share": ms / total if total > 0 else 0.0,
                "wall_share": ms / wall_ms if wall_ms > 0 else 0.0,
            }
            for name, ms in sorted(mapping.items(), key=lambda item: item[1], reverse=True)
        ]

    bucket_rows = rows_from(by_bucket, measured_ms)
    gap_row = {
        "name": "wall_event_gap",
        "ms": gap_ms,
        "ms_per_token": gap_ms / steps if steps > 0 else 0.0,
        "event_share": None,
        "wall_share": gap_ms / wall_ms if wall_ms > 0 else 0.0,
    }
    launch_rows = [
        {
            "name": name,
            "launches": launches,
            "launches_per_token": launches / steps if steps > 0 else 0.0,
            "records": record_count_by_bucket.get(name, 0),
            "records_per_token": record_count_by_bucket.get(name, 0) / steps if steps > 0 else 0.0,
        }
        for name, launches in sorted(launch_estimate_by_bucket.items(), key=lambda item: item[1], reverse=True)
    ]

    top_event_bucket = bucket_rows[0]["name"] if bucket_rows else None
    top_wall_component = max(bucket_rows + [gap_row], key=lambda row: float(row["wall_share"] or 0.0))["name"]
    return {
        "profile_path": str(path.relative_to(ROOT)),
        "prompt_actual_tokens": data["prompt_actual_tokens"],
        "new_tokens": steps,
        "splitseq_hit_count": data.get("splitseq_hit_count", 0),
        "generated_tokens": data.get("generated_tokens", []),
        "wall_ms": wall_ms,
        "wall_ms_per_token": wall_ms / steps if steps > 0 else 0.0,
        "event_measured_ms": measured_ms,
        "event_measured_ms_per_token": measured_ms / steps if steps > 0 else 0.0,
        "wall_event_gap_ms": gap_ms,
        "wall_event_gap_ms_per_token": gap_ms / steps if steps > 0 else 0.0,
        "bucket_summary": bucket_rows,
        "wall_components": sorted(bucket_rows + [gap_row], key=lambda row: float(row["wall_share"] or 0.0), reverse=True),
        "bucket_op_summary": rows_from(by_bucket_op, measured_ms),
        "layer_type_bucket_summary": rows_from(by_layer_type_bucket, measured_ms),
        "launch_estimate_by_bucket": launch_rows,
        "top_event_bucket": top_event_bucket,
        "top_wall_component": top_wall_component,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Bucket qfast decode event profiles into bottleneck classes.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--lengths", type=parse_ints, default=parse_ints("128,512,2048,4096"))
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--run", action="store_true", help="Run profile_decode_events before summarizing.")
    parser.add_argument("--disable-splitseq", action="store_true")
    parser.add_argument("--input-template", default="qfast/profiles/decode_events_regression_len{length}_default.json")
    parser.add_argument("--out", default="qfast/profiles/decode_buckets_latest.json")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    if args.new_tokens <= 0:
        raise SystemExit("--new-tokens must be positive")

    runs: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    failures: list[str] = []

    for length in args.lengths:
        profile_rel = args.input_template.format(length=length)
        if args.run:
            profile_rel = f"qfast/profiles/decode_buckets_len{length}_nt{args.new_tokens}.json"
            run_row = run_decode_profile(
                python=args.python,
                model_dir=args.model_dir,
                qfast_path=args.qfast_path,
                prompt_tokens=length,
                new_tokens=args.new_tokens,
                max_seq_margin=args.max_seq_margin,
                out_rel=profile_rel,
                disable_splitseq=args.disable_splitseq,
            )
            runs.append(run_row)
            print(f"profile len={length}: {'PASS' if run_row['ok'] else 'FAIL'} ({run_row['seconds']:.2f}s)")
            if run_row["output"].strip():
                print(run_row["output"].strip())
            if not run_row["ok"]:
                failures.append(f"profile:{length}")
                if not args.keep_going:
                    break
                continue
        profile_path = ROOT / profile_rel
        if not profile_path.exists():
            failures.append(f"missing_profile:{profile_rel}")
            if not args.keep_going:
                break
            continue
        summary = summarize_profile(profile_path)
        summary["length_target"] = length
        summaries.append(summary)

    result = {
        "mode": "qfast-decode-bucket-profile",
        "gate_semantics": "Splitseq default gate is based on current full-attention KV length (kv_len), not generated-token count.",
        "bucket_notes": BUCKET_NOTES,
        "lengths": args.lengths,
        "new_tokens": args.new_tokens,
        "ran_profiles": bool(args.run),
        "disable_splitseq": bool(args.disable_splitseq),
        "runs": runs,
        "summaries": summaries,
        "failures": failures,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("summary_path:", out_path)
    print("bucket_summary:")
    for item in summaries:
        top = item["bucket_summary"][:5]
        top_text = ", ".join(f"{row['name']}={row['ms_per_token']:.3f}" for row in top)
        print(
            f"len={item['length_target']} hits={item['splitseq_hit_count']} "
            f"wall={item['wall_ms_per_token']:.3f} event={item['event_measured_ms_per_token']:.3f} "
            f"gap={item['wall_event_gap_ms_per_token']:.3f} top_event={item['top_event_bucket']} "
            f"top_wall={item['top_wall_component']} :: {top_text}"
        )
    if failures:
        print("failures:", ", ".join(failures))
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
