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


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated non-negative integers")
    return values


def run_profile(
    *,
    python: str,
    model_dir: str,
    qfast_path: str,
    prompt_tokens: int,
    new_tokens: int,
    max_seq_margin: int,
    threshold: int,
    tile: int,
    out_rel: str,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"] = str(threshold)
    env["QFAST_FULL_ATTN_SPLITSEQ_TILE"] = str(tile)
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
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    seconds = time.perf_counter() - start
    row: dict[str, Any] = {
        "prompt_target_tokens": prompt_tokens,
        "threshold": threshold,
        "tile": tile,
        "command": command,
        "returncode": proc.returncode,
        "seconds": seconds,
        "output": proc.stdout,
        "ok": proc.returncode == 0,
        "profile_path": out_rel,
    }
    if proc.returncode != 0:
        return row
    data = json.loads((ROOT / out_rel).read_text(encoding="utf-8"))
    window = data["token_window_summary"][-1]
    row.update(
        {
            "prompt_actual_tokens": data["prompt_actual_tokens"],
            "new_tokens": data["new_tokens"],
            "generated_tokens": data["generated_tokens"],
            "splitseq_hit_count": data.get("splitseq_hit_count", 0),
            "decode_wall_ms_per_token": data["decode_wall_ms_per_token"],
            "decode_measured_ms_per_token": data["decode_measured_ms_per_token"],
            "rope_kv_write_attention_ms_per_token": window["rope_kv_write_attention_ms_per_token"],
        }
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep splitseq KV-length thresholds using decode event profiles.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=parse_ints, default=parse_ints("128,512,1024,2048,4096"))
    parser.add_argument("--thresholds", type=parse_ints, default=parse_ints("0,512,1024,2048"))
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--out", default="qfast/profiles/splitseq_threshold_sweep_latest.json")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    if args.new_tokens <= 0:
        raise SystemExit("--new-tokens must be positive")
    if args.tile not in {32, 64, 128, 256}:
        raise SystemExit("--tile must be one of 32,64,128,256")

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for prompt_tokens in args.prompt_tokens:
        baseline_tokens: list[int] | None = None
        for threshold in args.thresholds:
            out_rel = (
                f"qfast/profiles/splitseq_threshold_len{prompt_tokens}"
                f"_min{threshold}_tile{args.tile}_nt{args.new_tokens}.json"
            )
            row = run_profile(
                python=args.python,
                model_dir=args.model_dir,
                qfast_path=args.qfast_path,
                prompt_tokens=prompt_tokens,
                new_tokens=args.new_tokens,
                max_seq_margin=args.max_seq_margin,
                threshold=threshold,
                tile=args.tile,
                out_rel=out_rel,
            )
            rows.append(row)
            print(
                f"len={prompt_tokens} min={threshold}: "
                f"{'PASS' if row['ok'] else 'FAIL'} ({row['seconds']:.2f}s)"
            )
            if row.get("output", "").strip():
                print(row["output"].strip())
            if not row["ok"]:
                failures.append(f"profile:{prompt_tokens}:{threshold}")
                if not args.keep_going:
                    break
                continue
            tokens = row["generated_tokens"]
            if baseline_tokens is None:
                baseline_tokens = tokens
            elif tokens != baseline_tokens:
                failures.append(f"tokens_mismatch:{prompt_tokens}:{threshold}")
            expected_hits = threshold > 0 and row["prompt_actual_tokens"] >= threshold
            if expected_hits and row["splitseq_hit_count"] <= 0:
                failures.append(f"missing_hits:{prompt_tokens}:{threshold}")
            if not expected_hits and row["splitseq_hit_count"] != 0:
                failures.append(f"unexpected_hits:{prompt_tokens}:{threshold}")
        if failures and not args.keep_going:
            break

    result = {
        "mode": "qfast-splitseq-threshold-sweep",
        "gate_semantics": "Thresholds are compared against current full-attention KV length (kv_len), not generated-token count.",
        "prompt_tokens": args.prompt_tokens,
        "thresholds": args.thresholds,
        "new_tokens": args.new_tokens,
        "tile": args.tile,
        "rows": rows,
        "failures": failures,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("summary_path:", out_path)
    print("threshold_summary:")
    for row in rows:
        if not row["ok"]:
            continue
        print(
            f"len={row['prompt_target_tokens']} min={row['threshold']} "
            f"hits={row['splitseq_hit_count']} "
            f"measured={row['decode_measured_ms_per_token']:.6f} "
            f"rope={row['rope_kv_write_attention_ms_per_token']:.6f}"
        )
    if failures:
        print("failures:", ", ".join(failures))
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
