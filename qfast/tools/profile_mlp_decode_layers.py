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
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def run_profile(
    *,
    python: str,
    model_dir: str,
    qfast_path: str,
    prompt_tokens: int,
    new_tokens: int,
    max_seq_margin: int,
    mlp_down_mode: str,
    out_rel: str,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("QFAST_MLP_DECODE_MODE", None)
    if mlp_down_mode == "default":
        env.pop("QFAST_MLP_DOWN_MODE", None)
    else:
        env["QFAST_MLP_DOWN_MODE"] = mlp_down_mode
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
        str(prompt_tokens + new_tokens + max_seq_margin),
        "--mlp-down-mode",
        mlp_down_mode,
        "--out",
        out_rel,
    ]
    start = time.perf_counter()
    proc = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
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
    steps = int(data["new_tokens"])
    rows = data["records"]
    by_layer_op: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    layer_total: dict[int, float] = defaultdict(float)
    layer_type: dict[int, str] = {}
    for row in rows:
        layer = int(row["layer"])
        if layer < 0:
            continue
        op = str(row["op_name"])
        layer_type[layer] = str(row["layer_type_name"])
        ms = float(row["ms"])
        if op == "layer_total":
            layer_total[layer] += ms
        elif op != "decode_layers_total":
            by_layer_op[layer][op] += ms

    detail: list[dict[str, Any]] = []
    for layer in sorted(by_layer_op):
        ops = by_layer_op[layer]
        gate_up = ops.get("int4_gate_up_silu", 0.0)
        down = ops.get("int4_down", 0.0)
        residual = ops.get("down_residual", 0.0)
        mlp = gate_up + down + residual
        child_total = sum(ops.values())
        total = layer_total.get(layer, 0.0)
        detail.append(
            {
                "layer": layer,
                "layer_type": layer_type.get(layer, "unknown"),
                "gate_up_fused_ms_per_token": gate_up / steps,
                "down_proj_ms_per_token": down / steps,
                "residual_writeback_ms_per_token": residual / steps,
                "mlp_total_ms_per_token": mlp / steps,
                "layer_total_ms_per_token": total / steps if total else None,
                "layer_event_gap_ms_per_token": (total - child_total) / steps if total else None,
                "down_share_of_mlp": down / mlp if mlp > 0 else None,
                "gate_up_share_of_mlp": gate_up / mlp if mlp > 0 else None,
                "residual_share_of_mlp": residual / mlp if mlp > 0 else None,
                "mlp_launches_per_token_estimate": 3.0 if residual > 0 else 2.0,
                "ops_ms_per_token": {name: ms / steps for name, ms in sorted(ops.items())},
            }
        )

    def avg(key: str) -> float | None:
        values = [float(row[key]) for row in detail if row.get(key) is not None]
        return mean(values) if values else None

    return {
        "profile_path": str(path.relative_to(ROOT)),
        "prompt_actual_tokens": data["prompt_actual_tokens"],
        "new_tokens": steps,
        "decode_wall_ms_per_token": data["decode_wall_ms_per_token"],
        "decode_measured_ms_per_token": data["decode_measured_ms_per_token"],
        "splitseq_hit_count": data.get("splitseq_hit_count", 0),
        "mlp_decode_mode": data.get("mlp_decode_mode"),
        "mlp_down_mode": data.get("mlp_down_mode"),
        "layers": detail,
        "summary": {
            "gate_up_fused_ms_per_token_mean": avg("gate_up_fused_ms_per_token"),
            "down_proj_ms_per_token_mean": avg("down_proj_ms_per_token"),
            "residual_writeback_ms_per_token_mean": avg("residual_writeback_ms_per_token"),
            "mlp_total_ms_per_token_mean": avg("mlp_total_ms_per_token"),
            "down_share_of_mlp_mean": avg("down_share_of_mlp"),
            "gate_up_share_of_mlp_mean": avg("gate_up_share_of_mlp"),
            "residual_share_of_mlp_mean": avg("residual_share_of_mlp"),
            "layer_event_gap_ms_per_token_mean": avg("layer_event_gap_ms_per_token"),
        },
        "top_mlp_layers": sorted(detail, key=lambda row: row["mlp_total_ms_per_token"], reverse=True)[:8],
        "top_down_layers": sorted(detail, key=lambda row: row["down_proj_ms_per_token"], reverse=True)[:8],
    }


def build_comparison(fused: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    fused_layers = {int(row["layer"]): row for row in fused["layers"]}
    split_layers = {int(row["layer"]): row for row in split["layers"]}
    rows = []
    for layer in sorted(set(fused_layers) & set(split_layers)):
        f = fused_layers[layer]
        s = split_layers[layer]
        rows.append(
            {
                "layer": layer,
                "layer_type": f["layer_type"],
                "fused_down_plus_residual_ms_per_token": f["down_proj_ms_per_token"],
                "split_down_proj_ms_per_token": s["down_proj_ms_per_token"],
                "split_residual_writeback_ms_per_token": s["residual_writeback_ms_per_token"],
                "split_down_plus_residual_ms_per_token": s["down_proj_ms_per_token"]
                + s["residual_writeback_ms_per_token"],
                "split_over_fused_down_ratio": (
                    (s["down_proj_ms_per_token"] + s["residual_writeback_ms_per_token"])
                    / f["down_proj_ms_per_token"]
                    if f["down_proj_ms_per_token"] > 0
                    else None
                ),
                "split_down_share_of_mlp": s["down_share_of_mlp"],
                "split_gate_up_share_of_mlp": s["gate_up_share_of_mlp"],
            }
        )
    return {
        "layers": rows,
        "summary": {
            "fused_down_plus_residual_ms_per_token_mean": mean(
                row["fused_down_plus_residual_ms_per_token"] for row in rows
            )
            if rows
            else None,
            "split_down_proj_ms_per_token_mean": mean(row["split_down_proj_ms_per_token"] for row in rows)
            if rows
            else None,
            "split_residual_writeback_ms_per_token_mean": mean(
                row["split_residual_writeback_ms_per_token"] for row in rows
            )
            if rows
            else None,
            "split_down_plus_residual_ms_per_token_mean": mean(
                row["split_down_plus_residual_ms_per_token"] for row in rows
            )
            if rows
            else None,
            "split_over_fused_down_ratio_mean": mean(
                row["split_over_fused_down_ratio"] for row in rows if row["split_over_fused_down_ratio"] is not None
            )
            if rows
            else None,
            "split_down_share_of_mlp_mean": mean(row["split_down_share_of_mlp"] for row in rows)
            if rows
            else None,
            "split_gate_up_share_of_mlp_mean": mean(row["split_gate_up_share_of_mlp"] for row in rows)
            if rows
            else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile per-layer decode MLP components with optional split-down baseline.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--fused-profile", default="qfast/profiles/decode_mlp_layers_fused_down_events.json")
    parser.add_argument("--split-profile", default="qfast/profiles/decode_mlp_layers_split_down_events.json")
    parser.add_argument("--out", default="qfast/profiles/mlp_decode_layers_latest.json")
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    failures: list[str] = []
    if args.run:
        for mode, rel in (("fused", args.fused_profile), ("split", args.split_profile)):
            row = run_profile(
                python=args.python,
                model_dir=args.model_dir,
                qfast_path=args.qfast_path,
                prompt_tokens=args.prompt_tokens,
                new_tokens=args.new_tokens,
                max_seq_margin=args.max_seq_margin,
                mlp_down_mode=mode,
                out_rel=rel,
            )
            runs.append(row)
            print(f"profile down={mode}: {'PASS' if row['ok'] else 'FAIL'} ({row['seconds']:.2f}s)")
            if row["output"].strip():
                print(row["output"].strip())
            if not row["ok"]:
                failures.append(f"profile:{mode}")
                break

    fused_path = ROOT / args.fused_profile
    split_path = ROOT / args.split_profile
    if not fused_path.exists():
        failures.append(f"missing:{args.fused_profile}")
    if not split_path.exists():
        failures.append(f"missing:{args.split_profile}")

    fused = summarize_profile(fused_path) if fused_path.exists() else None
    split = summarize_profile(split_path) if split_path.exists() else None
    comparison = build_comparison(fused, split) if fused and split else None
    result = {
        "mode": "qfast-mlp-decode-layer-profile",
        "prompt_tokens": args.prompt_tokens,
        "new_tokens": args.new_tokens,
        "runs": runs,
        "fused_down_profile": fused,
        "split_down_profile": split,
        "comparison": comparison,
        "failures": failures,
        "notes": [
            "fused down profile records int4_down as down_proj plus residual writeback in one kernel.",
            "split down profile records int4_down as down_proj only and down_residual as residual writeback.",
            "layer_event_gap is CUDA-event layer_total minus visible child operator events; it is not pure CPU launch overhead.",
        ],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("summary_path:", out_path)
    if comparison:
        summary = comparison["summary"]
        print(
            "comparison:",
            "fused_down+residual_ms/token=",
            round(summary["fused_down_plus_residual_ms_per_token_mean"], 6),
            "split_down_ms/token=",
            round(summary["split_down_proj_ms_per_token_mean"], 6),
            "split_residual_ms/token=",
            round(summary["split_residual_writeback_ms_per_token_mean"], 6),
            "split/fused_ratio=",
            round(summary["split_over_fused_down_ratio_mean"], 6),
            "split_down_share=",
            round(summary["split_down_share_of_mlp_mean"], 6),
        )
        print("top split-down layers:")
        for row in split["top_down_layers"][:8]:
            print(
                f"  layer={row['layer']} type={row['layer_type']} "
                f"down={row['down_proj_ms_per_token']:.6f} "
                f"gate_up={row['gate_up_fused_ms_per_token']:.6f} "
                f"residual={row['residual_writeback_ms_per_token']:.6f} "
                f"down_share={row['down_share_of_mlp']:.6f}"
            )
    if failures:
        print("failures:", ", ".join(failures))
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
