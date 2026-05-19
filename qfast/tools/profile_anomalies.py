#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


def load_tokenizer(model_dir: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def make_prompt(tokenizer, target_tokens: int) -> tuple[str, list[int]]:
    unit = (
        "This qfast profiling prompt discusses local long sessions, KV cache, "
        "prompt cache, INT4 GEMV, LM head latency, prefill, TTFT, and decode TPOT.\n"
    )
    text = unit
    while len(tokenizer.encode(text).ids) < target_tokens:
        text += unit
    ids = tokenizer.encode(text).ids[:target_tokens]
    text = tokenizer.decode(ids)
    final_ids = list(tokenizer.encode(text).ids)
    return text, final_ids


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="Focused qfast anomaly profiler for LM head and 1K TTFT.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=1200)
    parser.add_argument("--logits-repeat", type=int, default=20)
    parser.add_argument("--out", default="qfast/profiles/anomaly_profile_latest.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    load_tokenizer_start = time.perf_counter()
    tokenizer = load_tokenizer(model_dir)
    load_tokenizer_seconds = time.perf_counter() - load_tokenizer_start

    tokenize_start = time.perf_counter()
    prompt, prompt_ids = make_prompt(tokenizer, args.prompt_tokens)
    tokenize_seconds = time.perf_counter() - tokenize_start

    load_start = time.perf_counter()
    runtime = QFastRuntime(
        model_dir=model_dir,
        qfast_path=args.qfast_path,
        max_seq=max(args.max_seq, len(prompt_ids) + args.decode_tokens + 8),
    )
    load_runtime_seconds = time.perf_counter() - load_start

    result: dict[str, object] = {
        "prompt_target_tokens": args.prompt_tokens,
        "prompt_actual_tokens": len(prompt_ids),
        "decode_tokens": args.decode_tokens,
        "load_tokenizer_seconds": load_tokenizer_seconds,
        "tokenize_seconds": tokenize_seconds,
        "load_runtime_seconds": load_runtime_seconds,
    }

    try:
        session = QFastSession(runtime)

        prefill_start = time.perf_counter()
        session.prefill_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start

        first_logits_start = time.perf_counter()
        first_id, first_logit = session.next_token()
        first_logits_seconds = time.perf_counter() - first_logits_start

        logits_times = []
        for _ in range(args.logits_repeat):
            start = time.perf_counter()
            runtime.next_token_from_device(session.last_hidden)
            logits_times.append(time.perf_counter() - start)

        decode_tpot = []
        decode_ids = []
        for _ in range(args.decode_tokens):
            start = time.perf_counter()
            next_id, _ = session.next_token()
            session.append_token(next_id)
            decode_tpot.append(time.perf_counter() - start)
            decode_ids.append(next_id)

        result["chunk_prefill"] = {
            "seconds": prefill_seconds,
            "tokens_per_second": len(prompt_ids) / prefill_seconds if prefill_seconds > 0 else 0.0,
        }
        result["first_logits"] = {
            "seconds": first_logits_seconds,
            "token_id": first_id,
            "logit": first_logit,
        }
        result["lm_head_repeat"] = {
            "repeat": args.logits_repeat,
            "mean_ms": mean(logits_times) * 1000,
            "p50_ms": percentile(logits_times, 0.50) * 1000,
            "p95_ms": percentile(logits_times, 0.95) * 1000,
        }
        result["decode"] = {
            "tokens": len(decode_ids),
            "tpot_mean_ms": mean(decode_tpot) * 1000,
            "tpot_p50_ms": percentile(decode_tpot, 0.50) * 1000,
            "tpot_p95_ms": percentile(decode_tpot, 0.95) * 1000,
            "tokens_per_second": len(decode_tpot) / sum(decode_tpot) if sum(decode_tpot) > 0 else 0.0,
        }
        result["ttft"] = {
            "prefill_plus_first_logits_seconds": prefill_seconds + first_logits_seconds,
            "end_to_end_after_runtime_load_seconds": tokenize_seconds + prefill_seconds + first_logits_seconds,
            "cold_including_runtime_load_seconds": load_runtime_seconds + tokenize_seconds + prefill_seconds + first_logits_seconds,
        }

        # Token-by-token replay on a shorter prefix gives a direct Python/launch scheduling contrast
        # without making the anomaly profiler too slow.
        replay_count = min(128, len(prompt_ids))
        runtime.reset_sequence_state()
        slow_session = QFastSession(runtime)
        slow_start = time.perf_counter()
        slow_session.append_tokens(prompt_ids[:replay_count])
        slow_seconds = time.perf_counter() - slow_start
        result["token_by_token_prefill_sample"] = {
            "tokens": replay_count,
            "seconds": slow_seconds,
            "ms_per_token": slow_seconds * 1000 / replay_count,
        }

        result["interpretation"] = {
            "lm_head_is_large_share_of_tpot": (mean(logits_times) / mean(decode_tpot)) if mean(decode_tpot) > 0 else None,
            "prefill_ms_per_token": prefill_seconds * 1000 / len(prompt_ids),
            "token_by_token_ms_per_token": slow_seconds * 1000 / replay_count,
        }
    finally:
        runtime.close()

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode: qfast-anomaly-profile")
    print("profile_path:", out_path)
    print("prompt_tokens:", len(prompt_ids))
    print("load_runtime_seconds:", round(load_runtime_seconds, 6))
    print("tokenize_seconds:", round(tokenize_seconds, 6))
    print("prefill_seconds:", round(result["chunk_prefill"]["seconds"], 6))
    print("first_logits_seconds:", round(result["first_logits"]["seconds"], 6))
    print("ttft_seconds:", round(result["ttft"]["prefill_plus_first_logits_seconds"], 6))
    print("lm_head_mean_ms:", round(result["lm_head_repeat"]["mean_ms"], 6))
    print("decode_tpot_mean_ms:", round(result["decode"]["tpot_mean_ms"], 6))
    print("decode_tokens_per_second:", round(result["decode"]["tokens_per_second"], 6))
    print("lm_head_share_of_tpot:", round(result["interpretation"]["lm_head_is_large_share_of_tpot"], 6))
    print("prefill_ms_per_token:", round(result["interpretation"]["prefill_ms_per_token"], 6))
    print("token_by_token_sample_ms_per_token:", round(result["interpretation"]["token_by_token_ms_per_token"], 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
