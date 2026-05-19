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


def run_decode_profile(
    *,
    python: str,
    model_dir: str,
    qfast_path: str,
    prompt_tokens: int,
    new_tokens: int,
    max_seq_margin: int,
    qkvz_mode: str,
    linear_proj_profile: str,
    mlp_decode_mode: str,
    mlp_down_mode: str,
    out_rel: str,
) -> dict[str, Any]:
    env = os.environ.copy()
    if linear_proj_profile == "default":
        env.pop("QFAST_LINEAR_PROJ_DECODE_PROFILE", None)
    else:
        env["QFAST_LINEAR_PROJ_DECODE_PROFILE"] = linear_proj_profile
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
        "--qkvz-grouped-decode",
        qkvz_mode,
        "--mlp-decode-mode",
        mlp_decode_mode,
        "--mlp-down-mode",
        mlp_down_mode,
        "--linear-proj-profile",
        linear_proj_profile,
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
        "qkvz_grouped_decode": qkvz_mode,
        "linear_proj_profile": linear_proj_profile,
    }


def load_profile(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_profile(path: Path) -> dict[str, Any]:
    data = load_profile(path)
    steps = int(data["new_tokens"])
    rows = data["records"]
    by_layer_op: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    layer_total: dict[int, float] = defaultdict(float)
    for row in rows:
        if str(row["layer_type_name"]) != "linear_attention":
            continue
        layer = int(row["layer"])
        op = str(row["op_name"])
        ms = float(row["ms"])
        if op == "layer_total":
            layer_total[layer] += ms
        elif op != "decode_layers_total":
            by_layer_op[layer][op] += ms

    detail: list[dict[str, Any]] = []
    for layer in sorted(by_layer_op):
        ops = by_layer_op[layer]
        grouped_in = ops.get("int4_qkv_z_projection", 0.0)
        qkv = ops.get("int4_qkv_only_projection", 0.0)
        z = ops.get("int4_z_only_projection", 0.0)
        a = ops.get("int4_a_only_projection", 0.0)
        b = ops.get("int4_b_only_projection", 0.0)
        ab = ops.get("int4_a_b_projection", 0.0) or (a + b)
        input_projection = grouped_in or (qkv + z + a + b)
        o_proj = ops.get("int4_o_projection", 0.0)
        scan = ops.get("linear_attention_scan", 0.0)
        total = layer_total.get(layer, 0.0)
        child_total = sum(ops.values())
        detail.append(
            {
                "layer": layer,
                "input_projection_grouped_ms_per_token": grouped_in / steps,
                "qkv_projection_ms_per_token": qkv / steps,
                "z_projection_ms_per_token": z / steps,
                "a_projection_ms_per_token": a / steps,
                "b_projection_ms_per_token": b / steps,
                "a_b_projection_ms_per_token": ab / steps,
                "input_projection_total_ms_per_token": input_projection / steps,
                "o_projection_ms_per_token": o_proj / steps,
                "linear_scan_ms_per_token": scan / steps,
                "linear_projection_total_ms_per_token": (input_projection + o_proj) / steps,
                "linear_layer_total_ms_per_token": total / steps if total else None,
                "layer_event_gap_ms_per_token": (total - child_total) / steps if total else None,
                "ops_ms_per_token": {name: ms / steps for name, ms in sorted(ops.items())},
            }
        )

    def avg(key: str) -> float | None:
        values = [float(row[key]) for row in detail if row.get(key) is not None]
        return mean(values) if values else None

    by_op = {row["name"]: row for row in data["summary"]["by_op"]}
    return {
        "profile_path": str(path.relative_to(ROOT)),
        "prompt_actual_tokens": data["prompt_actual_tokens"],
        "new_tokens": steps,
        "decode_wall_ms_per_token": data["decode_wall_ms_per_token"],
        "decode_measured_ms_per_token": data["decode_measured_ms_per_token"],
        "generated_tokens": data.get("generated_tokens", []),
        "splitseq_hit_count": data.get("splitseq_hit_count", 0),
        "qkvz_grouped_decode": data.get("qkvz_grouped_decode"),
        "linear_proj_profile": data.get("linear_proj_profile"),
        "mlp_decode_mode": data.get("mlp_decode_mode"),
        "mlp_down_mode": data.get("mlp_down_mode"),
        "global_ops_ms_per_token": {
            name: float(by_op.get(name, {}).get("ms", 0.0)) / steps
            for name in (
                "int4_qkv_z_projection",
                "int4_qkv_only_projection",
                "int4_z_only_projection",
                "int4_a_only_projection",
                "int4_b_only_projection",
                "int4_o_projection",
                "linear_attention_scan",
                "int4_gate_up_silu",
                "int4_down",
            )
        },
        "layers": detail,
        "summary": {
            "linear_layers": len(detail),
            "input_projection_grouped_ms_per_token_mean": avg("input_projection_grouped_ms_per_token"),
            "qkv_projection_ms_per_token_mean": avg("qkv_projection_ms_per_token"),
            "z_projection_ms_per_token_mean": avg("z_projection_ms_per_token"),
            "a_projection_ms_per_token_mean": avg("a_projection_ms_per_token"),
            "b_projection_ms_per_token_mean": avg("b_projection_ms_per_token"),
            "a_b_projection_ms_per_token_mean": avg("a_b_projection_ms_per_token"),
            "input_projection_total_ms_per_token_mean": avg("input_projection_total_ms_per_token"),
            "o_projection_ms_per_token_mean": avg("o_projection_ms_per_token"),
            "linear_scan_ms_per_token_mean": avg("linear_scan_ms_per_token"),
            "linear_projection_total_ms_per_token_mean": avg("linear_projection_total_ms_per_token"),
            "linear_layer_total_ms_per_token_mean": avg("linear_layer_total_ms_per_token"),
            "layer_event_gap_ms_per_token_mean": avg("layer_event_gap_ms_per_token"),
        },
        "top_input_projection_layers": sorted(
            detail, key=lambda row: row["input_projection_total_ms_per_token"], reverse=True
        )[:8],
        "top_o_projection_layers": sorted(detail, key=lambda row: row["o_projection_ms_per_token"], reverse=True)[:8],
    }


def build_mode_comparison(profiles: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    baseline = profiles.get("off")
    baseline_wall = float(baseline["decode_wall_ms_per_token"]) if baseline else 0.0
    baseline_measured = float(baseline["decode_measured_ms_per_token"]) if baseline else 0.0
    for name, profile in profiles.items():
        wall = float(profile["decode_wall_ms_per_token"])
        measured = float(profile["decode_measured_ms_per_token"])
        rows.append(
            {
                "qkvz_grouped_decode": name,
                "decode_wall_ms_per_token": wall,
                "decode_measured_ms_per_token": measured,
                "wall_ratio_vs_off": wall / baseline_wall if baseline_wall > 0 else None,
                "measured_ratio_vs_off": measured / baseline_measured if baseline_measured > 0 else None,
                "input_projection_mean_ms_per_token": profile["summary"][
                    "input_projection_total_ms_per_token_mean"
                ],
                "o_projection_mean_ms_per_token": profile["summary"]["o_projection_ms_per_token_mean"],
                "linear_scan_mean_ms_per_token": profile["summary"]["linear_scan_ms_per_token_mean"],
            }
        )
    return sorted(rows, key=lambda row: row["decode_wall_ms_per_token"])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile decode linear-attention projection by layer/component and compare grouped modes."
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--mlp-decode-mode", choices=["default", "fused", "split"], default="fused")
    parser.add_argument("--mlp-down-mode", choices=["default", "fused", "split"], default="fused")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--out", default="qfast/profiles/linear_projection_decode_layers_latest.json")
    parser.add_argument("--profile-prefix", default="qfast/profiles/decode_linear_proj")
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    failures: list[str] = []
    grouped_paths = {
        mode: f"{args.profile_prefix}_{mode}_events.json"
        for mode in ("off", "v1", "v2")
    }
    split_path = f"{args.profile_prefix}_split_components_events.json"
    if args.run:
        for mode, rel in grouped_paths.items():
            row = run_decode_profile(
                python=args.python,
                model_dir=args.model_dir,
                qfast_path=args.qfast_path,
                prompt_tokens=args.prompt_tokens,
                new_tokens=args.new_tokens,
                max_seq_margin=args.max_seq_margin,
                qkvz_mode=mode,
                linear_proj_profile="default",
                mlp_decode_mode=args.mlp_decode_mode,
                mlp_down_mode=args.mlp_down_mode,
                out_rel=rel,
            )
            runs.append(row)
            print(f"profile qkvz={mode}: {'PASS' if row['ok'] else 'FAIL'} ({row['seconds']:.2f}s)")
            if row["output"].strip():
                print(row["output"].strip())
            if not row["ok"]:
                failures.append(f"profile:{mode}")
                break
        if not failures:
            row = run_decode_profile(
                python=args.python,
                model_dir=args.model_dir,
                qfast_path=args.qfast_path,
                prompt_tokens=args.prompt_tokens,
                new_tokens=args.new_tokens,
                max_seq_margin=args.max_seq_margin,
                qkvz_mode="off",
                linear_proj_profile="split",
                mlp_decode_mode=args.mlp_decode_mode,
                mlp_down_mode=args.mlp_down_mode,
                out_rel=split_path,
            )
            runs.append(row)
            print(f"profile linear_proj=split: {'PASS' if row['ok'] else 'FAIL'} ({row['seconds']:.2f}s)")
            if row["output"].strip():
                print(row["output"].strip())
            if not row["ok"]:
                failures.append("profile:split")

    grouped_profiles: dict[str, dict[str, Any]] = {}
    for mode, rel in grouped_paths.items():
        path = ROOT / rel
        if path.exists():
            grouped_profiles[mode] = summarize_profile(path)
        else:
            failures.append(f"missing:{rel}")
    split_summary = None
    if (ROOT / split_path).exists():
        split_summary = summarize_profile(ROOT / split_path)
    else:
        failures.append(f"missing:{split_path}")

    baseline_tokens = grouped_profiles.get("off", {}).get("generated_tokens")
    correctness = {
        "baseline_mode": "off",
        "all_grouped_modes_match_off_tokens": all(
            profile.get("generated_tokens") == baseline_tokens for profile in grouped_profiles.values()
        )
        if baseline_tokens is not None
        else None,
        "split_profile_matches_off_tokens": split_summary.get("generated_tokens") == baseline_tokens
        if split_summary is not None and baseline_tokens is not None
        else None,
    }
    result = {
        "mode": "qfast-linear-projection-decode-layer-profile",
        "prompt_tokens": args.prompt_tokens,
        "new_tokens": args.new_tokens,
        "runs": runs,
        "failures": failures,
        "correctness": correctness,
        "grouped_profiles": grouped_profiles,
        "split_component_profile": split_summary,
        "grouped_mode_comparison": build_mode_comparison(grouped_profiles) if grouped_profiles else [],
        "notes": {
            "split_component_profile": (
                "QFAST_LINEAR_PROJ_DECODE_PROFILE=split replaces the fused input-projection launch with separate "
                "qkv/z/a/b GEMVs so component timing is visible. It is a diagnostic path, not a default candidate."
            ),
            "default_path": "No env var preserves the current qkv/z/a/b fused launch path.",
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    if failures:
        print("failures:", ", ".join(failures))
    print("correctness:", json.dumps(correctness, sort_keys=True))
    print("grouped_mode_comparison:")
    for row in result["grouped_mode_comparison"]:
        print(
            "qkvz:",
            row["qkvz_grouped_decode"],
            "wall_ms/token:", round(row["decode_wall_ms_per_token"], 6),
            "measured_ms/token:", round(row["decode_measured_ms_per_token"], 6),
            "input_proj_mean_ms/token:", round(row["input_projection_mean_ms_per_token"], 6),
            "o_proj_mean_ms/token:", round(row["o_projection_mean_ms_per_token"], 6),
        )
    if split_summary:
        s = split_summary["summary"]
        print("split_component_means_ms_per_token:")
        for key in (
            "qkv_projection_ms_per_token_mean",
            "z_projection_ms_per_token_mean",
            "a_projection_ms_per_token_mean",
            "b_projection_ms_per_token_mean",
            "o_projection_ms_per_token_mean",
            "linear_scan_ms_per_token_mean",
        ):
            print(key + ":", round(s[key], 6) if s[key] is not None else None)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
