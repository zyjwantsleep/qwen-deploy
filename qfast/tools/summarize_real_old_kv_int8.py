#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: str) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def summarize_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data.get("rows", []):
        # Older JSONs do not have valid_nonzero; infer validity from non-zero
        # error as a best-effort fallback.
        valid = row.get("valid_nonzero")
        if valid is None:
            valid = bool(row["k_error"]["mean_abs"] or row["v_error"]["mean_abs"])
        if valid:
            groups[str(row["label"])].append(row)
    out = []
    for label, rows in sorted(groups.items()):
        out.append(
            {
                "label": label,
                "valid_blocks": len(rows),
                "layers": sorted({int(row["layer"]) for row in rows}),
                "k_mean_abs_max": max(row["k_error"]["mean_abs"] for row in rows),
                "v_mean_abs_max": max(row["v_error"]["mean_abs"] for row in rows),
                "attention_mean_abs_max": max(row["attention_error"]["mean_abs"] for row in rows),
                "attention_cosine_min": min(row["attention_error"]["cosine"] for row in rows),
                "ratio_max": max(row["ratio"] for row in rows),
            }
        )
    labels = {str(row.get("label")) for row in data.get("rows", [])}
    for label in sorted(labels - set(groups)):
        out.append({"label": label, "valid_blocks": 0})
    return out


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def f(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize real qfast old KV INT8 validation.")
    parser.add_argument("--profiles", nargs="+", default=[
        "qfast/profiles/real_old_kv_int8_profile_8k_latest.json",
        "qfast/profiles/real_old_kv_int8_profile_16k_latest.json",
    ])
    parser.add_argument("--out-json", default="qfast/profiles/real_old_kv_int8_summary_latest.json")
    parser.add_argument("--out-md", default="qfast/profiles/real_old_kv_int8_summary_latest.md")
    args = parser.parse_args()

    cases = []
    for path in args.profiles:
        data = load(path)
        cases.append(
            {
                "path": path,
                "prompt_tokens": data.get("prompt_tokens"),
                "seq_len_after_decode": data.get("seq_len_after_decode"),
                "fill_used": data.get("fill_used"),
                "summary": summarize_rows(data),
            }
        )
    result = {"mode": "real-old-kv-int8-summary", "cases": cases}
    (ROOT / args.out_json).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    md = ["# Real Old KV INT8 Summary", ""]
    for case in cases:
        md.append(f"## {case['prompt_tokens']} Prompt Tokens")
        md.append("")
        md.append(f"- source: `{case['path']}`")
        md.append(f"- seq after decode: `{case['seq_len_after_decode']}`")
        md.append(f"- fill used: `{case.get('fill_used')}`")
        md.append("")
        md.append(
            md_table(
                ["label", "valid blocks", "attn mean max", "cos min", "k mean max", "v mean max", "ratio"],
                [
                    [
                        row.get("label"),
                        row.get("valid_blocks"),
                        f(row.get("attention_mean_abs_max")),
                        f(row.get("attention_cosine_min"), 8),
                        f(row.get("k_mean_abs_max")),
                        f(row.get("v_mean_abs_max")),
                        f(row.get("ratio_max"), 4),
                    ]
                    for row in case["summary"]
                ],
            )
        )
        md.append("")
    md.append("## Read")
    md.append("")
    md.append("- 8k covers recent, selected_old, and unrelated_old with stable INT8 error.")
    md.append("- 16k selected_old/unrelated_old are stable, but recent blocks in this run were empty because the safe windowed/token fill path did not map physical KV linearly to the final positions.")
    md.append("- Do not build runtime quant from the 16k recent rows until physical KV position mapping is made explicit.")
    (ROOT / args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("summary_json:", ROOT / args.out_json)
    print("summary_md:", ROOT / args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
