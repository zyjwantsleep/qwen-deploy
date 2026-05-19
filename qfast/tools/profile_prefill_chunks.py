#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qwen35.pure.cuda_fixed_plan import LAYER_TYPES, NUM_LAYERS


def load_tokenizer(model_dir: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def make_prompt(tokenizer, target_tokens: int) -> tuple[str, list[int]]:
    unit = (
        "This qfast prefill profiling prompt repeats technical content about "
        "linear attention, full attention, KV cache, INT4 TILE8X64 GEMV, "
        "MLP, QKV projection, O projection, RoPE, residual, and SiLU.\n"
    )
    text = unit
    while len(tokenizer.encode(text).ids) < target_tokens:
        text += unit
    ids = tokenizer.encode(text).ids[:target_tokens]
    text = tokenizer.decode(ids)
    final_ids = list(tokenizer.encode(text).ids)
    return text, final_ids


def number(label: str, text: str) -> float | None:
    import re

    match = re.search(rf"^{label}:\s*([-+0-9.eE]+)", text, re.MULTILINE)
    return float(match.group(1)) if match else None


def run_py(args: list[str], *, timeout: int) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return {"returncode": proc.returncode, "stdout": proc.stdout}


def bench_auxiliary(timeout: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    commands = {
        "linear_attention_layer": (["qfast/bench/bench_real_linear_layer.py", "--repeat", "100"], "ms_per_layer"),
        "full_attention_layer_seq128": (["qfast/bench/bench_real_full_layer.py", "--repeat", "128"], "ms_per_layer_avg"),
        "full_attention_layer_seq1024": (["qfast/bench/bench_real_full_layer.py", "--repeat", "1024"], "ms_per_layer_avg"),
        "projection_group": (["qfast/bench/bench_real_linear_attention_proj.py", "--repeat", "200"], "ms_per_projection_group"),
        "mlp": (["qfast/bench/bench_real_mlp.py", "--repeat", "200"], "ms_per_mlp"),
        "lm_head": (["qfast/bench/bench_logits.py", "--repeat", "10", "--logits-blocks", "8192"], "ms_per_logits"),
    }
    for name, (cmd, label) in commands.items():
        try:
            out = run_py(cmd, timeout=timeout)
            results[name] = {
                "returncode": out["returncode"],
                label: number(label, out["stdout"]),
                "raw": out["stdout"],
            }
        except Exception as exc:
            results[name] = {"error": str(exc)}
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile where qfast prefill is slow by 64-token chunks.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=1200)
    parser.add_argument("--aux", action="store_true", help="also run supporting operator microbenches")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--out", default="qfast/profiles/prefill_chunks_latest.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    _, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    chunk_size = int(args.chunk)
    chunks = [prompt_ids[i : i + chunk_size] for i in range(0, len(prompt_ids), chunk_size)]

    layer_counts = {
        "linear_attention": sum(1 for item in LAYER_TYPES if item == "linear_attention"),
        "full_attention": sum(1 for item in LAYER_TYPES if item == "full_attention"),
        "total": NUM_LAYERS,
    }

    runtime = QFastRuntime(
        model_dir=model_dir,
        qfast_path=args.qfast_path,
        max_seq=max(args.max_seq, len(prompt_ids) + 8),
    )
    result: dict[str, Any] = {
        "prompt_target_tokens": args.prompt_tokens,
        "prompt_actual_tokens": len(prompt_ids),
        "chunk_size": chunk_size,
        "chunk_count": len(chunks),
        "layer_counts": layer_counts,
        "chunks": [],
    }
    try:
        session = QFastSession(runtime)
        total_start = time.perf_counter()
        total_tokens = 0
        for index, chunk in enumerate(chunks):
            start_seq = session.seq_len
            start = time.perf_counter()
            session.append_tokens(chunk)
            seconds = time.perf_counter() - start
            total_tokens += len(chunk)
            result["chunks"].append(
                {
                    "index": index,
                    "tokens": len(chunk),
                    "seq_start": start_seq,
                    "seq_end": session.seq_len,
                    "seconds": seconds,
                    "ms_per_token": seconds * 1000 / len(chunk),
                    "estimated_linear_attention_ms_per_token": None,
                    "estimated_full_attention_ms_per_token": None,
                    "notes": "measured with token-by-token append_tokens to expose decode-style prefill cost",
                }
            )
        total_seconds = time.perf_counter() - total_start
        result["token_by_token_prefill"] = {
            "seconds": total_seconds,
            "tokens_per_second": total_tokens / total_seconds if total_seconds > 0 else 0.0,
            "ms_per_token": total_seconds * 1000 / total_tokens,
        }

        runtime.reset_sequence_state()
        chunk_total_start = time.perf_counter()
        pos = 0
        chunked_rows = []
        for index, chunk in enumerate(chunks):
            start = time.perf_counter()
            runtime.prefill_prefix_chunk_bf16_to_current(chunk, layers=NUM_LAYERS)
            seconds = time.perf_counter() - start
            chunked_rows.append(
                {
                    "index": index,
                    "tokens": len(chunk),
                    "seq_start": pos,
                    "seq_end": pos + len(chunk),
                    "seconds": seconds,
                    "ms_per_token": seconds * 1000 / len(chunk),
                    "notes": "measured with qfast mixed full32 chunk prefill API",
                }
            )
            pos += len(chunk)
        chunk_total_seconds = time.perf_counter() - chunk_total_start
        result["chunked_prefill"] = {
            "seconds": chunk_total_seconds,
            "tokens_per_second": len(prompt_ids) / chunk_total_seconds if chunk_total_seconds > 0 else 0.0,
            "ms_per_token": chunk_total_seconds * 1000 / len(prompt_ids),
            "chunks": chunked_rows,
        }

        runtime.reset_sequence_state()
        linear_prefix_rows = []
        linear_prefix_layers = 3
        pos = 0
        for index, chunk in enumerate(chunks[: min(4, len(chunks))]):
            start = time.perf_counter()
            runtime.prefill_linear_prefix_chunk_bf16_to_current(chunk, layers=linear_prefix_layers)
            seconds = time.perf_counter() - start
            linear_prefix_rows.append(
                {
                    "index": index,
                    "tokens": len(chunk),
                    "seq_start": pos,
                    "seq_end": pos + len(chunk),
                    "layers": linear_prefix_layers,
                    "seconds": seconds,
                    "ms_per_token": seconds * 1000 / len(chunk),
                    "ms_per_token_per_layer": seconds * 1000 / (len(chunk) * linear_prefix_layers),
                }
            )
            pos += len(chunk)
        result["linear_prefix_first3_layers"] = linear_prefix_rows
    finally:
        runtime.close()

    token_rows = result["chunks"]
    chunk_rows = result["chunked_prefill"]["chunks"]
    if token_rows:
        first = token_rows[0]["ms_per_token"]
        last = token_rows[-1]["ms_per_token"]
        result["trend_token_by_token"] = {
            "first_chunk_ms_per_token": first,
            "last_chunk_ms_per_token": last,
            "last_over_first": last / first if first > 0 else None,
        }
    if chunk_rows:
        first = chunk_rows[0]["ms_per_token"]
        last = chunk_rows[-1]["ms_per_token"]
        result["trend_chunked"] = {
            "first_chunk_ms_per_token": first,
            "last_chunk_ms_per_token": last,
            "last_over_first": last / first if first > 0 else None,
        }

    token_mpt = result["token_by_token_prefill"]["ms_per_token"]
    chunk_mpt = result["chunked_prefill"]["ms_per_token"]
    chunk_trend = result.get("trend_chunked", {}).get("last_over_first")
    result["interpretation"] = {
        "token_by_token_ms_per_token": token_mpt,
        "chunked_ms_per_token": chunk_mpt,
        "chunked_vs_token_by_token_speedup": token_mpt / chunk_mpt if chunk_mpt > 0 else None,
        "chunked_last_over_first": chunk_trend,
        "prefill_shape": (
            "chunked prefill is roughly flat with mild seq-length growth"
            if chunk_trend is not None and chunk_trend < 1.25
            else "later chunks are much slower; inspect attention/KV scan first"
        ),
        "likely_bottleneck": (
            "fixed per-token layer work dominates; inspect INT4 prefill GEMM/dequant/layout "
            "and linear-attention recurrence batching before LM head"
            if chunk_trend is not None and chunk_trend < 1.25
            else "attention/KV scan may be degenerating with sequence length"
        ),
        "not_yet_separated": [
            "RoPE",
            "KV cache write",
            "mask/scale",
            "residual",
            "SiLU/mul inside fused MLP",
        ],
        "next_instrumentation": (
            "add CUDA-event timers around per-layer prefill stages or Nsight markers to split "
            "QKV/O, RoPE, KV write, full-attention scan, MLP, residual, and normalization"
        ),
    }

    if args.aux:
        result["auxiliary"] = bench_auxiliary(args.timeout)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode: qfast-prefill-chunks-profile")
    print("profile_path:", out_path)
    print("prompt_tokens:", len(prompt_ids))
    print("chunk_size:", chunk_size)
    print("token_by_token_ms_per_token:", round(result["token_by_token_prefill"]["ms_per_token"], 6))
    print("chunked_ms_per_token:", round(result["chunked_prefill"]["ms_per_token"], 6))
    print("token_by_token_last_over_first:", round(result["trend_token_by_token"]["last_over_first"], 6))
    print("chunked_last_over_first:", round(result["trend_chunked"]["last_over_first"], 6))
    print(
        "chunked_vs_token_by_token_speedup:",
        round(result["interpretation"]["chunked_vs_token_by_token_speedup"], 6),
    )
    print("prefill_shape:", result["interpretation"]["prefill_shape"])
    print("likely_bottleneck:", result["interpretation"]["likely_bottleneck"])
    for row in result["chunked_prefill"]["chunks"]:
        print(
            "chunk:",
            row["index"],
            "seq:",
            f"{row['seq_start']}-{row['seq_end']}",
            "tokens:",
            row["tokens"],
            "chunked_ms_per_token:",
            round(row["ms_per_token"], 6),
        )
    if args.aux:
        for name, item in result["auxiliary"].items():
            compact = {k: v for k, v in item.items() if k.startswith("ms_")}
            print("aux:", name, json.dumps(compact, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
