#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIN_SEQ = 512
DEFAULT_TILE = 64


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def run_command(args: list[str], *, env: dict[str, str] | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    proc = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    seconds = time.perf_counter() - start
    return {
        "command": args,
        "returncode": proc.returncode,
        "seconds": seconds,
        "output": proc.stdout,
        "ok": proc.returncode == 0,
    }


def profile_env(mode: str) -> dict[str, str]:
    env = os.environ.copy()
    if mode == "default":
        env.pop("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ", None)
        env.pop("QFAST_FULL_ATTN_SPLITSEQ_TILE", None)
    elif mode == "override_off":
        env["QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"] = "0"
        env["QFAST_FULL_ATTN_SPLITSEQ_TILE"] = str(DEFAULT_TILE)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return env


def load_profile(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    window = data["token_window_summary"][-1]
    return {
        "path": str(path.relative_to(ROOT)),
        "prompt_actual_tokens": data["prompt_actual_tokens"],
        "new_tokens": data["new_tokens"],
        "generated_tokens": data["generated_tokens"],
        "splitseq_hit_count": data.get("splitseq_hit_count", 0),
        "decode_wall_ms_per_token": data["decode_wall_ms_per_token"],
        "decode_measured_ms_per_token": data["decode_measured_ms_per_token"],
        "rope_kv_write_attention_ms_per_token": window["rope_kv_write_attention_ms_per_token"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fixed qfast splitseq regression suite.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--lengths", type=parse_ints, default=parse_ints("128,512,2048,4096"))
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--out", default="qfast/profiles/splitseq_regression_latest.json")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    if args.new_tokens <= 0:
        raise SystemExit("--new-tokens must be positive")

    result: dict[str, Any] = {
        "mode": "qfast-splitseq-fixed-regression",
        "default_splitseq_min_seq": DEFAULT_MIN_SEQ,
        "default_splitseq_tile": DEFAULT_TILE,
        "gate_semantics": "The default gate is based on current full-attention KV length (kv_len), not generated-token count.",
        "lengths": args.lengths,
        "new_tokens": args.new_tokens,
        "correctness": [],
        "decode": [],
        "failures": [],
    }

    correctness_commands = [
        ("token_once", [args.python, "qfast/tests/test_qfast_run_token_once.py"]),
        ("session_chunk_prefill", [args.python, "qfast/tests/test_qfast_session_chunk_prefill.py"]),
        ("full_layer_correctness", [args.python, "qfast/tests/test_qfast_real_full_layer.py"]),
    ]
    for name, command in correctness_commands:
        row = run_command(command)
        row["name"] = name
        result["correctness"].append(row)
        print(f"correctness {name}: {'PASS' if row['ok'] else 'FAIL'} ({row['seconds']:.2f}s)")
        if row["output"].strip():
            print(row["output"].strip())
        if not row["ok"]:
            result["failures"].append(f"correctness:{name}")
            if not args.keep_going:
                break

    if not result["failures"] or args.keep_going:
        for length in args.lengths:
            profiles: dict[str, dict[str, Any]] = {}
            for mode in ("default", "override_off"):
                profile_rel = f"qfast/profiles/decode_events_regression_len{length}_{mode}.json"
                max_seq = int(length) + int(args.new_tokens) + int(args.max_seq_margin)
                command = [
                    args.python,
                    "qfast/tools/profile_decode_events.py",
                    "--model-dir",
                    args.model_dir,
                    "--qfast-path",
                    args.qfast_path,
                    "--prompt-tokens",
                    str(length),
                    "--new-tokens",
                    str(args.new_tokens),
                    "--max-seq",
                    str(max_seq),
                    "--out",
                    profile_rel,
                ]
                row = run_command(command, env=profile_env(mode))
                print(f"decode len={length} mode={mode}: {'PASS' if row['ok'] else 'FAIL'} ({row['seconds']:.2f}s)")
                if row["output"].strip():
                    print(row["output"].strip())
                if not row["ok"]:
                    result["failures"].append(f"decode:{length}:{mode}")
                    if not args.keep_going:
                        break
                    continue
                summary = load_profile(ROOT / profile_rel)
                summary["length_target"] = length
                summary["mode"] = mode
                profiles[mode] = summary
                result["decode"].append(summary)
            if result["failures"] and not args.keep_going:
                break
            if "default" in profiles and "override_off" in profiles:
                default = profiles["default"]
                off = profiles["override_off"]
                if default["generated_tokens"] != off["generated_tokens"]:
                    result["failures"].append(f"decode_tokens_mismatch:{length}")
                if off["splitseq_hit_count"] != 0:
                    result["failures"].append(f"override_off_hits:{length}")
                expected_default_hits = default["prompt_actual_tokens"] >= DEFAULT_MIN_SEQ
                if expected_default_hits and default["splitseq_hit_count"] <= 0:
                    result["failures"].append(f"default_missing_hits:{length}")
                if not expected_default_hits and default["splitseq_hit_count"] != 0:
                    result["failures"].append(f"default_unexpected_hits:{length}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("summary_path:", out_path)
    print("decode_summary:")
    for row in result["decode"]:
        print(
            f"len={row['length_target']} mode={row['mode']} "
            f"hits={row['splitseq_hit_count']} "
            f"measured={row['decode_measured_ms_per_token']:.6f} "
            f"rope={row['rope_kv_write_attention_ms_per_token']:.6f}"
        )

    if result["failures"]:
        print("failures:", ", ".join(result["failures"]))
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
