#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def load_rows(path: Path) -> dict[int, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(row["seq_len"]): row for row in data.get("rows", [])}


def compare(old_path: Path, new_path: Path) -> list[dict[str, Any]]:
    old = load_rows(old_path)
    new = load_rows(new_path)
    rows = []
    for seq in sorted(set(old) & set(new)):
        o = old[seq]
        n = new[seq]
        old_base = float(o["baseline_ms_per_call"])
        old_warp = float(o["warp1_ms_per_call"])
        new_base = float(n["baseline_ms_per_call"])
        new_warp = float(n["warp1_ms_per_call"])
        rows.append(
            {
                "seq_len": seq,
                "old_baseline_ms": old_base,
                "old_warp1_ms": old_warp,
                "old_warp1_speedup": float(o["warp1_speedup"]),
                "new_baseline_ms": new_base,
                "new_warp1_ms": new_warp,
                "new_warp1_speedup": float(n["warp1_speedup"]),
                "baseline_ms_new_vs_old": new_base / old_base if old_base > 0 else None,
                "warp1_ms_new_vs_old": new_warp / old_warp if old_warp > 0 else None,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare historical and reproduced warp1 gated-scan profiles.")
    parser.add_argument("--old-latest", default="qfast/profiles/gated_scan_variants_latest.json")
    parser.add_argument("--new-latest", default="qfast/profiles/gated_scan_variants_repro_latest_params.json")
    parser.add_argument("--old-long", default="qfast/profiles/gated_scan_variants_long.json")
    parser.add_argument("--new-long", default="qfast/profiles/gated_scan_variants_repro_long_params.json")
    parser.add_argument("--out", default="qfast/profiles/warp1_history_audit_latest.json")
    args = parser.parse_args()

    old_latest = ROOT / args.old_latest
    new_latest = ROOT / args.new_latest
    old_long = ROOT / args.old_long
    new_long = ROOT / args.new_long
    latest_rows = compare(old_latest, new_latest)
    long_rows = compare(old_long, new_long)
    result = {
        "mode": "qfast-warp1-history-audit",
        "inputs": {
            "old_latest": str(old_latest),
            "new_latest": str(new_latest),
            "old_long": str(old_long),
            "new_long": str(new_long),
        },
        "latest_comparison": latest_rows,
        "long_comparison": long_rows,
        "conclusion": {
            "summary": (
                "Historical warp1 gains came from a baseline cliff around seq>=2048. "
                "The reproduced baseline no longer has that cliff at 2048, so warp1 is not a stable retained win."
            ),
            "default_policy": "Keep QFAST_FULL_ATTN_WARP1_MIN_SEQ as an explicit experiment gate, default disabled.",
            "next_work": [
                "Investigate what changed in baseline rope_kv_write_attention between the old profile and current build.",
                "Prioritize baseline internals: shared-score traffic, softmax/V reduce organization, KV reads, and head/block mapping.",
                "Only reconsider warp1 if an old binary/source snapshot reproduces the previous baseline cliff and explains the delta.",
            ],
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("audit_path:", out_path)
    for label, rows in [("latest", latest_rows), ("long", long_rows)]:
        print(label)
        print("seq\told_base\told_warp\told_speedup\tnew_base\tnew_warp\tnew_speedup\tbase_new/old")
        for row in rows:
            print(
                f"{row['seq_len']}\t"
                f"{row['old_baseline_ms']:.6f}\t"
                f"{row['old_warp1_ms']:.6f}\t"
                f"{row['old_warp1_speedup']:.6f}\t"
                f"{row['new_baseline_ms']:.6f}\t"
                f"{row['new_warp1_ms']:.6f}\t"
                f"{row['new_warp1_speedup']:.6f}\t"
                f"{row['baseline_ms_new_vs_old']:.6f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
