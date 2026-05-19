#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def parse_lengths(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def mode_env(mode: str) -> dict[str, str]:
    env = os.environ.copy()
    if mode == "fastsilu":
        env["QFAST_MLP_GATE_UP_DECODE_KERNEL"] = "fastsilu"
    else:
        env.pop("QFAST_MLP_GATE_UP_DECODE_KERNEL", None)
    return env


def run_command(command: list[str], *, env: dict[str, str]) -> dict[str, Any]:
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
    }


def run_event_profile(
    *,
    python: str,
    mode: str,
    repeat_index: int,
    length: int,
    new_tokens: int,
    max_seq_margin: int,
    out_rel: str,
) -> dict[str, Any]:
    command = [
        python,
        "qfast/tools/profile_decode_events.py",
        "--prompt-tokens",
        str(length),
        "--new-tokens",
        str(new_tokens),
        "--max-seq",
        str(length + new_tokens + max_seq_margin),
        "--out",
        out_rel,
    ]
    row = run_command(command, env=mode_env(mode))
    row.update({"kind": "event", "mode_name": mode, "repeat": repeat_index, "length": length, "profile_path": out_rel})
    return row


def run_length_sweep(
    *,
    python: str,
    mode: str,
    repeat_index: int,
    prompt_tokens: int,
    lengths: list[int],
    max_seq_margin: int,
    out_rel: str,
) -> dict[str, Any]:
    max_seq = prompt_tokens + max(lengths) + max_seq_margin
    command = [
        python,
        "qfast/tools/profile_decode_lengths.py",
        "--prompt-tokens",
        str(prompt_tokens),
        "--lengths",
        ",".join(str(length) for length in lengths),
        "--max-seq",
        str(max_seq),
        "--out",
        out_rel,
    ]
    row = run_command(command, env=mode_env(mode))
    row.update({"kind": "length", "mode_name": mode, "repeat": repeat_index, "profile_path": out_rel})
    return row


def event_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = int(data["new_tokens"])
    by_op: dict[str, float] = {}
    for row in data["summary"]["by_op"]:
        by_op[str(row["name"])] = float(row["ms"])
    mlp_total = by_op.get("int4_gate_up_silu", 0.0) + by_op.get("int4_down", 0.0) + by_op.get("down_residual", 0.0)
    return {
        "profile_path": str(path.relative_to(ROOT)),
        "prompt_actual_tokens": data["prompt_actual_tokens"],
        "new_tokens": steps,
        "decode_strategy": data.get("decode_strategy"),
        "generated_tokens": data.get("generated_tokens", []),
        "splitseq_hit_count": data.get("splitseq_hit_count", 0),
        "wall_ms_per_token": data["decode_wall_ms_per_token"],
        "event_ms_per_token": data["decode_measured_ms_per_token"],
        "gate_up_event_ms_per_token": by_op.get("int4_gate_up_silu", 0.0) / steps,
        "mlp_bucket_ms_per_token": mlp_total / steps,
        "int4_down_ms_per_token": by_op.get("int4_down", 0.0) / steps,
    }


def length_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "profile_path": str(path.relative_to(ROOT)),
        "prompt_actual_tokens": data["prompt_actual_tokens"],
        "decode_strategy": data.get("decode_strategy"),
        "rows": data["rows"],
    }


def avg(values: list[float]) -> float | None:
    return mean(values) if values else None


def sd(values: list[float]) -> float | None:
    return stdev(values) if len(values) > 1 else 0.0 if values else None


def aggregate_event(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "wall_ms_per_token",
        "event_ms_per_token",
        "gate_up_event_ms_per_token",
        "mlp_bucket_ms_per_token",
        "int4_down_ms_per_token",
    ]
    return {
        key: {
            "mean": avg([float(row[key]) for row in rows]),
            "stdev": sd([float(row[key]) for row in rows]),
            "values": [float(row[key]) for row in rows],
        }
        for key in keys
    }


def aggregate_length(rows: list[dict[str, Any]], lengths: list[int]) -> dict[str, Any]:
    by_length: dict[int, list[dict[str, Any]]] = {length: [] for length in lengths}
    for summary in rows:
        for row in summary["rows"]:
            by_length[int(row["requested_new_tokens"])].append(row)
    result: dict[str, Any] = {}
    for length, items in by_length.items():
        ms_values = [float(item["generate_ms_per_token"]) for item in items]
        tps_values = [float(item["generate_tokens_per_second"]) for item in items]
        result[str(length)] = {
            "generate_ms_per_token": {"mean": avg(ms_values), "stdev": sd(ms_values), "values": ms_values},
            "tokens_per_second": {"mean": avg(tps_values), "stdev": sd(tps_values), "values": tps_values},
            "generated_token_ids": [item.get("generated_token_ids", []) for item in items],
            "decode_strategy": items[0].get("decode_strategy") if items else None,
        }
    return result


def build_correctness(length_profiles: dict[str, list[dict[str, Any]]], lengths: list[int]) -> dict[str, Any]:
    default_rows = aggregate_length(length_profiles.get("default", []), lengths)
    fast_rows = aggregate_length(length_profiles.get("fastsilu", []), lengths)
    by_length: dict[str, Any] = {}
    all_match = True
    for length in lengths:
        key = str(length)
        default_tokens = default_rows.get(key, {}).get("generated_token_ids", [])
        fast_tokens = fast_rows.get(key, {}).get("generated_token_ids", [])
        same_repeat_count = len(default_tokens) == len(fast_tokens)
        matches = same_repeat_count and all(a == b for a, b in zip(default_tokens, fast_tokens))
        all_match = all_match and matches
        by_length[key] = {
            "repeat_count_match": same_repeat_count,
            "tokens_match": matches,
            "default_first": default_tokens[0][:16] if default_tokens else [],
            "fastsilu_first": fast_tokens[0][:16] if fast_tokens else [],
        }
    return {"all_tokens_match": all_match, "by_length": by_length}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare default MLP gate/up SiLU vs env-gated fastsilu.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--lengths", type=parse_lengths, default=parse_lengths("128,512,1024,2048,4096"))
    parser.add_argument("--event-new-tokens", type=int, default=16)
    parser.add_argument("--length-prompt-tokens", type=int, default=128)
    parser.add_argument("--length-new-tokens", type=parse_lengths, default=None)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--out", default="qfast/profiles/mlp_fastsilu_regression_latest.json")
    parser.add_argument("--profile-prefix", default="qfast/profiles/mlp_fastsilu_regression")
    args = parser.parse_args()

    length_new_tokens = args.length_new_tokens if args.length_new_tokens is not None else args.lengths
    modes = ["default", "fastsilu"]
    runs: list[dict[str, Any]] = []
    failures: list[str] = []

    event_paths: dict[str, list[dict[int, str]]] = {mode: [] for mode in modes}
    length_paths: dict[str, list[str]] = {mode: [] for mode in modes}
    for repeat_index in range(args.repeat):
        for mode in modes:
            event_paths[mode].append({})
            for length in args.lengths:
                rel = f"{args.profile_prefix}_{mode}_r{repeat_index}_len{length}_events.json"
                event_paths[mode][-1][length] = rel
                if args.run:
                    run = run_event_profile(
                        python=args.python,
                        mode=mode,
                        repeat_index=repeat_index,
                        length=length,
                        new_tokens=args.event_new_tokens,
                        max_seq_margin=args.max_seq_margin,
                        out_rel=rel,
                    )
                    runs.append(run)
                    print(f"event mode={mode} repeat={repeat_index} len={length}: {'PASS' if run['ok'] else 'FAIL'}")
                    if run["output"].strip():
                        print(run["output"].strip())
                    if not run["ok"]:
                        failures.append(f"event:{mode}:r{repeat_index}:len{length}")
                        break
            rel = f"{args.profile_prefix}_{mode}_r{repeat_index}_lengths.json"
            length_paths[mode].append(rel)
            if args.run and not failures:
                run = run_length_sweep(
                    python=args.python,
                    mode=mode,
                    repeat_index=repeat_index,
                    prompt_tokens=args.length_prompt_tokens,
                    lengths=length_new_tokens,
                    max_seq_margin=args.max_seq_margin,
                    out_rel=rel,
                )
                runs.append(run)
                print(f"length mode={mode} repeat={repeat_index}: {'PASS' if run['ok'] else 'FAIL'}")
                if run["output"].strip():
                    print(run["output"].strip())
                if not run["ok"]:
                    failures.append(f"length:{mode}:r{repeat_index}")
                    break
        if failures:
            break

    event_profiles: dict[str, dict[str, list[dict[str, Any]]]] = {mode: {} for mode in modes}
    for mode in modes:
        for repeat_map in event_paths[mode]:
            for length, rel in repeat_map.items():
                path = ROOT / rel
                if path.exists():
                    event_profiles[mode].setdefault(str(length), []).append(event_summary(path))
                else:
                    failures.append(f"missing:{rel}")

    length_profiles: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    for mode in modes:
        for rel in length_paths[mode]:
            path = ROOT / rel
            if path.exists():
                length_profiles[mode].append(length_summary(path))
            else:
                failures.append(f"missing:{rel}")

    event_aggregates = {
        mode: {
            length: aggregate_event(rows)
            for length, rows in sorted(event_profiles[mode].items(), key=lambda item: int(item[0]))
        }
        for mode in modes
    }
    length_aggregates = {
        mode: aggregate_length(length_profiles[mode], length_new_tokens)
        for mode in modes
    }
    correctness = build_correctness(length_profiles, length_new_tokens)

    comparison: dict[str, Any] = {"event_by_prompt_length": {}, "length_sweep": {}}
    for length in args.lengths:
        key = str(length)
        d = event_aggregates["default"].get(key, {})
        f = event_aggregates["fastsilu"].get(key, {})
        comparison["event_by_prompt_length"][key] = {
            metric: (
                (f[metric]["mean"] / d[metric]["mean"])
                if d.get(metric, {}).get("mean") and f.get(metric, {}).get("mean")
                else None
            )
            for metric in ("wall_ms_per_token", "event_ms_per_token", "gate_up_event_ms_per_token", "mlp_bucket_ms_per_token")
        }
    for length in length_new_tokens:
        key = str(length)
        d = length_aggregates["default"].get(key, {})
        f = length_aggregates["fastsilu"].get(key, {})
        d_ms = d.get("generate_ms_per_token", {}).get("mean")
        f_ms = f.get("generate_ms_per_token", {}).get("mean")
        d_tps = d.get("tokens_per_second", {}).get("mean")
        f_tps = f.get("tokens_per_second", {}).get("mean")
        comparison["length_sweep"][key] = {
            "generate_ms_per_token_ratio": f_ms / d_ms if d_ms and f_ms else None,
            "tokens_per_second_ratio": f_tps / d_tps if d_tps and f_tps else None,
        }

    fastsilu_stable = correctness["all_tokens_match"] and all(
        row.get("generate_ms_per_token_ratio") is not None and row["generate_ms_per_token_ratio"] <= 1.0
        for row in comparison["length_sweep"].values()
    )
    result = {
        "mode": "qfast-mlp-fastsilu-regression",
        "modes": modes,
        "event_prompt_lengths": args.lengths,
        "event_new_tokens": args.event_new_tokens,
        "length_prompt_tokens": args.length_prompt_tokens,
        "length_new_tokens": length_new_tokens,
        "repeat": args.repeat,
        "runs": runs,
        "failures": failures,
        "event_profiles": event_profiles,
        "event_aggregates": event_aggregates,
        "length_profiles": length_profiles,
        "length_aggregates": length_aggregates,
        "comparison": comparison,
        "correctness": correctness,
        "decision": {
            "fastsilu_stable_no_regression": fastsilu_stable,
            "recommendation": (
                "eligible_for_default_review" if fastsilu_stable else "keep_env_gated_candidate"
            ),
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("summary_path:", out_path)
    print("correctness_all_tokens_match:", correctness["all_tokens_match"])
    print("event ratios fastsilu/default:")
    for length, row in comparison["event_by_prompt_length"].items():
        print(
            "len:",
            length,
            "event:", round(row["event_ms_per_token"], 6) if row["event_ms_per_token"] else None,
            "gate_up:", round(row["gate_up_event_ms_per_token"], 6) if row["gate_up_event_ms_per_token"] else None,
            "mlp:", round(row["mlp_bucket_ms_per_token"], 6) if row["mlp_bucket_ms_per_token"] else None,
        )
    print("length ratios fastsilu/default:")
    for length, row in comparison["length_sweep"].items():
        print(
            "tokens:",
            length,
            "ms_ratio:", round(row["generate_ms_per_token_ratio"], 6) if row["generate_ms_per_token_ratio"] else None,
            "tps_ratio:", round(row["tokens_per_second_ratio"], 6) if row["tokens_per_second_ratio"] else None,
        )
    print("recommendation:", result["decision"]["recommendation"])
    if failures:
        print("failures:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
