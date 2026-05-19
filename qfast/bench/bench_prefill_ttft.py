#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


def load_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt", default="三句话总结大语言模型是什么。")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--max-seq", type=int, default=1024)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    prompt_ids = list(tokenizer.encode(prompt).ids)
    if not prompt_ids:
        raise SystemExit("empty prompt")

    prefill_times: list[float] = []
    logits_times: list[float] = []
    ttft_times: list[float] = []
    next_ids: list[int] = []
    with QFastRuntime(model_dir=model_dir, qfast_path=args.qfast_path, max_seq=args.max_seq) as runtime:
        for _ in range(args.repeat):
            session = QFastSession(runtime)
            start = time.perf_counter()
            session.prefill_ids(prompt_ids)
            prefill_done = time.perf_counter()
            next_id, _ = session.next_token()
            logits_done = time.perf_counter()
            prefill_times.append(prefill_done - start)
            logits_times.append(logits_done - prefill_done)
            ttft_times.append(logits_done - start)
            next_ids.append(int(next_id))
            runtime.reset_sequence_state()

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    print("mode: qfast-prefill-ttft-bench")
    print("prompt:", repr(prompt))
    print("prompt_len:", len(prompt_ids))
    print("repeat:", args.repeat)
    print("qfast_path:", args.qfast_path)
    print("prefill_seconds_runs:", [round(x, 6) for x in prefill_times])
    print("first_logits_seconds_runs:", [round(x, 6) for x in logits_times])
    print("ttft_seconds_runs:", [round(x, 6) for x in ttft_times])
    print("prefill_seconds_mean:", round(mean(prefill_times), 6))
    print("first_logits_seconds_mean:", round(mean(logits_times), 6))
    print("ttft_seconds_mean:", round(mean(ttft_times), 6))
    print("next_ids:", next_ids)
    print("next_text:", repr(tokenizer.decode([next_ids[-1]])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
