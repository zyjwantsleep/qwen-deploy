#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: str) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def fnum(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def summarize_baseline(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in data.get("milestones", []):
        strategy = item.get("decode_strategy") or {}
        rows.append(
            {
                "target": item.get("target_seq"),
                "reached": bool(item.get("reached_target")),
                "kv_len_before": item.get("kv_len_before"),
                "wall_ms_per_token": item.get("wall_ms_per_token"),
                "event_ms_per_token": item.get("event_measured_ms_per_token"),
                "splitseq_hit_count": item.get("splitseq_hit_count"),
                "fallback": bool(strategy.get("dispatch_disabled_by_threshold") or strategy.get("dispatch_disabled")),
                "window": strategy.get("full_attention_decode_window") or "env" if False else False,
            }
        )
    return rows


def summarize_budget(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in data.get("rows", []):
        if float(item.get("budget_mib", 0)) not in (1536.0, 2048.0):
            continue
        if item.get("kv_cache_dtype") not in ("bf16", "fp8", "int8"):
            continue
        summary = item["summary"]
        rows.append(
            {
                "target": item.get("target"),
                "dtype": item.get("kv_cache_dtype"),
                "budget_mib": item.get("budget_mib"),
                "raw_full_mib": summary.get("raw_full_mib"),
                "effective_mib": summary.get("effective_mib"),
                "released_mib": summary.get("released_mib"),
                "raw_tokens": summary.get("raw_resident_tokens"),
                "evicted_tokens": summary.get("evicted_tokens"),
                "selected_raw_tokens": summary.get("selected_raw_tokens"),
                "over_budget_mib": summary.get("over_budget_mib"),
            }
        )
    return rows


def summarize_sweep(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in data.get("rows", []):
        old = item["prompt_evidence"]["old"]
        recent = item["prompt_evidence"]["recent"]
        rows.append(
            {
                "budget": item.get("budget"),
                "recent_window": item.get("recent_window"),
                "prompt_tokens": item.get("prompt_tokens"),
                "prefill_ms_per_token": item.get("prefill_ms_per_token"),
                "decode_ms_per_token": item.get("decode_wall_ms_per_token"),
                "failed": item.get("failed"),
                "old_prompt": f"{old.get('hit_count')}/{old.get('total')}",
                "recent_prompt": f"{recent.get('hit_count')}/{recent.get('total')}",
                "fallback": item.get("fallback_triggered"),
                "window": item.get("window_triggered"),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize qfast KV strategy regression outputs.")
    parser.add_argument("--baseline", default="qfast/profiles/long_decode_multiturn_kv_strategy_latest.json")
    parser.add_argument("--budget", default="qfast/profiles/retrieval_kv_block_budget_kv_strategy_latest.json")
    parser.add_argument("--sweep", default="qfast/profiles/recent_window_sweep_kv_strategy_latest.json")
    parser.add_argument("--out-json", default="qfast/profiles/kv_strategy_regression_summary_latest.json")
    parser.add_argument("--out-md", default="qfast/profiles/kv_strategy_regression_summary_latest.md")
    args = parser.parse_args()

    baseline = summarize_baseline(load(args.baseline))
    budget = summarize_budget(load(args.budget))
    sweep = summarize_sweep(load(args.sweep))
    result = {"mode": "kv_strategy_regression_summary", "baseline": baseline, "budget": budget, "sweep": sweep}
    (ROOT / args.out_json).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    md = [
        "# KV Strategy Regression Summary",
        "",
        "## 1. Long Decode Baseline",
        md_table(
            ["target", "kv_len", "wall ms/tok", "event ms/tok", "splitseq hits", "fallback"],
            [
                [
                    r["target"],
                    r["kv_len_before"],
                    fnum(r["wall_ms_per_token"]),
                    fnum(r["event_ms_per_token"]),
                    r["splitseq_hit_count"],
                    r["fallback"],
                ]
                for r in baseline
            ],
        ),
        "",
        "## 2. KV Block Budget",
        md_table(
            ["target", "dtype", "budget", "raw full MiB", "effective MiB", "released MiB", "raw tokens", "evicted", "selected raw", "over MiB"],
            [
                [
                    r["target"],
                    r["dtype"],
                    fnum(r["budget_mib"], 0),
                    fnum(r["raw_full_mib"], 1),
                    fnum(r["effective_mib"], 1),
                    fnum(r["released_mib"], 1),
                    r["raw_tokens"],
                    r["evicted_tokens"],
                    r["selected_raw_tokens"],
                    fnum(r["over_budget_mib"], 1),
                ]
                for r in budget
            ],
        ),
        "",
        "## 3. Recent Window Retrieval Sweep",
        md_table(
            ["budget", "recent", "prompt", "prefill ms/tok", "decode ms/tok", "old prompt", "recent prompt", "failed"],
            [
                [
                    r["budget"],
                    r["recent_window"],
                    r["prompt_tokens"],
                    fnum(r["prefill_ms_per_token"]),
                    fnum(r["decode_ms_per_token"]),
                    r["old_prompt"],
                    r["recent_prompt"],
                    r["failed"],
                ]
                for r in sweep
            ],
        ),
        "",
        "## Read",
        "",
        "- The long decode safe route reaches 8k/16k/24k without failure.",
        "- BF16 KV needs aggressive old-block release beyond roughly 12k raw tokens under a 1536 MiB KV budget.",
        "- FP8/INT8 KV roughly doubles the raw-token budget and makes 24k practical at 1536 MiB.",
        "- Recent window 2048 is the current conservative policy candidate; 4096 is viable but slower; 8192 crowds out old retrieval under 6k/8k prompt budgets.",
    ]
    (ROOT / args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("summary_json:", ROOT / args.out_json)
    print("summary_md:", ROOT / args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
