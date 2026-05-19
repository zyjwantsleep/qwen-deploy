#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.tools.profile_prefill_chunks import load_tokenizer, make_prompt
from qfast.tools.profile_decode_events import set_qkvz_grouped_decode


def parse_lengths(text: str) -> list[int]:
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError(f"length must be positive: {value}")
        values.append(value)
    if not values:
        raise ValueError("no decode lengths provided")
    return values


def run_one(
    runtime: QFastRuntime,
    prompt_ids: list[int],
    *,
    new_tokens: int,
    use_graph: bool,
) -> dict[str, Any]:
    runtime.reset_sequence_state()
    session = QFastSession(runtime)

    prefill_start = time.perf_counter()
    session.prefill_ids(prompt_ids)
    if session.last_hidden is None:
        raise RuntimeError("prefill did not produce a hidden state")
    if session.last_hidden != runtime._hidden_a:
        runtime.copy_hidden_to_device(runtime.copy_hidden_to_host(session.last_hidden))
        session.last_hidden = runtime._hidden_a
    prefill_seconds = time.perf_counter() - prefill_start
    decode_strategy = runtime.decode_strategy_snapshot(use_graph=use_graph, batch=1, q_len=1)

    generate_start = time.perf_counter()
    new_ids = session.generate_argmax_fast(new_tokens, use_graph=use_graph)
    generate_seconds = time.perf_counter() - generate_start

    actual = len(new_ids)
    return {
        "requested_new_tokens": int(new_tokens),
        "generated_tokens": actual,
        "prefill_seconds": prefill_seconds,
        "generate_seconds": generate_seconds,
        "generate_ms_per_token": generate_seconds * 1000 / actual if actual else None,
        "generate_tokens_per_second": actual / generate_seconds if generate_seconds > 0 else None,
        "final_seq_len": session.seq_len,
        "decode_strategy": decode_strategy,
        "generated_token_ids": new_ids,
        "first_generated_ids": new_ids[:8],
        "last_generated_ids": new_ids[-8:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep qfast decode speed across generated-token lengths.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--lengths", default="128,512,1024,2048")
    parser.add_argument("--max-seq", type=int, default=None)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--logits-blocks", type=int, default=None)
    parser.add_argument("--graph-argmax", action="store_true")
    parser.add_argument("--qkvz-grouped-decode", choices=["off", "v1", "v2"], default="off")
    parser.add_argument("--out", default="qfast/profiles/decode_lengths_latest.json")
    args = parser.parse_args()
    set_qkvz_grouped_decode(args.qkvz_grouped_decode)

    lengths = parse_lengths(args.lengths)
    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    _, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    max_seq = args.max_seq if args.max_seq is not None else len(prompt_ids) + max(lengths) + 8

    runtime = QFastRuntime(
        model_dir=model_dir,
        qfast_path=args.qfast_path,
        max_seq=max_seq,
        logits_blocks=args.logits_blocks,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    rows: list[dict[str, Any]] = []
    try:
        for length in lengths:
            if len(prompt_ids) + length > max_seq:
                raise RuntimeError(
                    f"max_seq too small for prompt={len(prompt_ids)} and new_tokens={length}: {max_seq}"
                )
            rows.append(run_one(runtime, prompt_ids, new_tokens=length, use_graph=args.graph_argmax))
    finally:
        runtime.close()

    baseline_tps = rows[0].get("generate_tokens_per_second") or 0.0
    for row in rows:
        tps = row.get("generate_tokens_per_second") or 0.0
        row["tokens_per_second_vs_first"] = tps / baseline_tps if baseline_tps > 0 else None

    result = {
        "mode": "qfast-decode-length-sweep",
        "prompt_target_tokens": args.prompt_tokens,
        "prompt_actual_tokens": len(prompt_ids),
        "lengths": lengths,
        "max_seq": max_seq,
        "qfast_path": args.qfast_path,
        "kv_cache_dtype": args.kv_cache_dtype,
        "graph_argmax": bool(args.graph_argmax),
        "qkvz_grouped_decode": args.qkvz_grouped_decode,
        "decode_strategy": rows[0].get("decode_strategy") if rows else None,
        "rows": rows,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("prompt_tokens:", len(prompt_ids))
    print("max_seq:", max_seq)
    print("graph_argmax:", bool(args.graph_argmax))
    print("qkvz_grouped_decode:", args.qkvz_grouped_decode)
    print("tokens\tprefill_s\tgenerate_s\tms/token\ttokens/s\tvs_first")
    for row in rows:
        ms = row["generate_ms_per_token"]
        tps = row["generate_tokens_per_second"]
        ratio = row["tokens_per_second_vs_first"]
        print(
            f"{row['generated_tokens']}\t"
            f"{row['prefill_seconds']:.6f}\t"
            f"{row['generate_seconds']:.6f}\t"
            f"{ms:.6f}\t"
            f"{tps:.6f}\t"
            f"{ratio:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
