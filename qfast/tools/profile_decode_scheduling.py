#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.tools.profile_prefill_chunks import load_tokenizer, make_prompt


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def run_once(
    runtime: QFastRuntime,
    prompt_ids: list[int],
    *,
    new_tokens: int,
    mode: str,
    use_graph: bool = False,
) -> dict[str, Any]:
    runtime.reset_sequence_state()
    session = QFastSession(runtime)
    session.prefill_ids(prompt_ids)
    if session.last_hidden is None:
        raise RuntimeError("prefill did not produce a hidden state")
    if session.last_hidden != runtime._hidden_a:
        runtime.copy_hidden_to_device(runtime.copy_hidden_to_host(session.last_hidden))
        session.last_hidden = runtime._hidden_a
    runtime.splitseq_reset_hit_count()
    start = time.perf_counter()
    if mode == "normal_loop":
        ids = session.generate(new_tokens, sampler=None, stop_ids=set(), advance_final_token=False)
    elif mode == "fast_c_loop":
        ids = session.generate_argmax_fast(new_tokens, use_graph=False)
    elif mode == "graph":
        ids = session.generate_argmax_fast(new_tokens, use_graph=use_graph)
    else:
        raise ValueError(f"unknown mode: {mode}")
    seconds = time.perf_counter() - start
    return {
        "mode": mode,
        "use_graph": bool(use_graph),
        "seconds": seconds,
        "ms_per_token": seconds * 1000 / len(ids) if ids else None,
        "tokens_per_second": len(ids) / seconds if seconds > 0 else None,
        "generated_tokens": ids,
        "generated_token_count": len(ids),
        "first_generated_tokens": ids[:8],
        "last_generated_tokens": ids[-8:],
        "splitseq_hit_count": runtime.splitseq_hit_count(),
    }


def summarize_repeats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    tokens = rows[0]["generated_tokens"]
    mismatch = any(row["generated_tokens"] != tokens for row in rows[1:])
    valid = [row for row in rows if row["ms_per_token"] is not None]
    return {
        "mode": rows[0]["mode"],
        "use_graph": rows[0]["use_graph"],
        "repeats": len(rows),
        "ms_per_token_mean": mean(float(row["ms_per_token"]) for row in valid) if valid else None,
        "tokens_per_second_mean": mean(float(row["tokens_per_second"]) for row in valid) if valid else None,
        "splitseq_hit_count_values": [row["splitseq_hit_count"] for row in rows],
        "generated_token_count": len(tokens),
        "first_generated_tokens": tokens[:8],
        "last_generated_tokens": tokens[-8:],
        "generated_tokens_mismatch": mismatch,
        "runs": rows,
    }


def load_bucket_reference(path: Path | None, length: int) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data.get("summaries", []):
        if int(item.get("length_target", -1)) == int(length):
            return {
                "path": str(path.relative_to(ROOT)),
                "event_measured_ms_per_token": item["event_measured_ms_per_token"],
                "event_profile_wall_ms_per_token": item["wall_ms_per_token"],
                "event_profile_gap_ms_per_token": item["wall_event_gap_ms_per_token"],
                "top_event_bucket": item["top_event_bucket"],
                "top_wall_component": item["top_wall_component"],
            }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare qfast non-event decode scheduling paths.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--lengths", type=parse_ints, default=parse_ints("128,512,2048,4096"))
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-seq-margin", type=int, default=256)
    parser.add_argument("--bucket-reference", default="qfast/profiles/decode_buckets_from_regression.json")
    parser.add_argument("--out", default="qfast/profiles/decode_scheduling_latest.json")
    args = parser.parse_args()

    if args.new_tokens <= 0:
        raise SystemExit("--new-tokens must be positive")
    if args.repeats <= 0:
        raise SystemExit("--repeats must be positive")

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    bucket_reference_path = ROOT / args.bucket_reference if args.bucket_reference else None
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for length in args.lengths:
        _, prompt_ids = make_prompt(tokenizer, length)
        max_seq = len(prompt_ids) + args.new_tokens + args.max_seq_margin
        with QFastRuntime(model_dir=model_dir, qfast_path=args.qfast_path, max_seq=max_seq) as runtime:
            groups: dict[str, list[dict[str, Any]]] = {
                "normal_loop": [],
                "fast_c_loop": [],
                "graph_first": [],
                "graph_replay": [],
            }
            for _ in range(args.repeats):
                groups["normal_loop"].append(
                    run_once(runtime, prompt_ids, new_tokens=args.new_tokens, mode="normal_loop")
                )
                groups["fast_c_loop"].append(
                    run_once(runtime, prompt_ids, new_tokens=args.new_tokens, mode="fast_c_loop")
                )
                first = run_once(runtime, prompt_ids, new_tokens=args.new_tokens, mode="graph", use_graph=True)
                groups["graph_first"].append(first)
                replay = run_once(runtime, prompt_ids, new_tokens=args.new_tokens, mode="graph", use_graph=True)
                groups["graph_replay"].append(replay)

        summaries = {name: summarize_repeats(run_rows) for name, run_rows in groups.items()}
        reference_tokens = groups["fast_c_loop"][0]["generated_tokens"]
        for name, summary in summaries.items():
            if summary.get("generated_tokens_mismatch"):
                failures.append(f"repeat_tokens_mismatch:{length}:{name}")
            if groups[name][0]["generated_tokens"] != reference_tokens:
                failures.append(f"mode_tokens_mismatch:{length}:{name}")
        bucket_ref = load_bucket_reference(bucket_reference_path, length)
        row: dict[str, Any] = {
            "length_target": length,
            "prompt_actual_tokens": len(prompt_ids),
            "new_tokens": args.new_tokens,
            "max_seq": max_seq,
            "bucket_reference": bucket_ref,
            "summaries": summaries,
        }
        if bucket_ref:
            event_ms = float(bucket_ref["event_measured_ms_per_token"])
            for name, summary in summaries.items():
                ms = summary.get("ms_per_token_mean")
                summary["non_event_minus_event_ms_per_token"] = float(ms) - event_ms if ms is not None else None
                summary["event_share_of_non_event_wall"] = event_ms / float(ms) if ms else None
        rows.append(row)
        print(f"length={length}")
        for name in ("normal_loop", "fast_c_loop", "graph_first", "graph_replay"):
            summary = summaries[name]
            print(
                f"  {name}: ms/token={summary['ms_per_token_mean']:.6f} "
                f"tok/s={summary['tokens_per_second_mean']:.6f} "
                f"hits={summary['splitseq_hit_count_values']}"
            )
        if bucket_ref:
            print(
                f"  event_ref: event_ms/token={bucket_ref['event_measured_ms_per_token']:.6f} "
                f"profile_wall={bucket_ref['event_profile_wall_ms_per_token']:.6f} "
                f"profile_gap={bucket_ref['event_profile_gap_ms_per_token']:.6f}"
            )

    result = {
        "mode": "qfast-decode-scheduling-profile",
        "gate_semantics": "Splitseq default gate is based on current full-attention KV length (kv_len), not generated-token count.",
        "lengths": args.lengths,
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "rows": rows,
        "failures": failures,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print("summary_path:", out_path)
    if failures:
        print("failures:", ", ".join(failures))
        return 1
    print("status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
