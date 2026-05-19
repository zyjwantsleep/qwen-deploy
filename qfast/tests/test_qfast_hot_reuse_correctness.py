#!/usr/bin/env python3
from __future__ import annotations

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


def load_tokenizer(model_dir: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def main() -> int:
    model_dir = ROOT / "models" / "Qwen3.5-4B"
    tokenizer = load_tokenizer(model_dir)
    prefix = "Explain local LLM cache design in one paragraph."
    tail = " Then add two implementation risks."
    prefix_ids = list(tokenizer.encode(prefix).ids)
    full_ids = list(tokenizer.encode(prefix + tail).ids)
    if not prefix_ids or len(full_ids) <= len(prefix_ids):
        raise SystemExit("bad tokenizer fixture")

    qfast_path = os.environ.get("QFAST_PATH")
    kwargs = {"qfast_path": qfast_path} if qfast_path else {}
    with QFastRuntime(model_dir=model_dir, max_seq=256, **kwargs) as hot_runtime:
        hot = QFastSession(hot_runtime)
        hot.prefill_ids(prefix_ids)
        hot.prefill_or_reuse_ids(full_ids)
        hot_hidden = hot_runtime.copy_hidden_to_host(hot.last_hidden)
        hot_next, _ = hot.next_token()
        hot_plan = hot.last_context_reuse

    with QFastRuntime(model_dir=model_dir, max_seq=256, **kwargs) as fresh_runtime:
        fresh = QFastSession(fresh_runtime)
        fresh.prefill_ids(full_ids)
        fresh_hidden = fresh_runtime.copy_hidden_to_host(fresh.last_hidden)
        fresh_next, _ = fresh.next_token()

    err = max_abs_diff(hot_hidden, fresh_hidden)
    if not hot_plan.prompt_cache_hit:
        raise SystemExit("hot reuse did not hit prompt cache")
    if hot_plan.reused_tokens != len(prefix_ids):
        raise SystemExit(f"unexpected reused tokens: {hot_plan.reused_tokens} != {len(prefix_ids)}")
    if hot_plan.replay_token_ids != full_ids[len(prefix_ids) :]:
        raise SystemExit("replay token tail mismatch")
    if hot_next != fresh_next:
        raise SystemExit(f"next token mismatch: hot={hot_next} fresh={fresh_next}")
    if err > 1.0e-3:
        raise SystemExit(f"hidden mismatch: {err}")

    print("mode: qfast-hot-reuse-correctness")
    print("prefix_tokens:", len(prefix_ids))
    print("full_tokens:", len(full_ids))
    print("reused_tokens:", hot_plan.reused_tokens)
    print("replay_tokens:", len(hot_plan.replay_token_ids))
    print("hidden_max_abs_err:", err)
    print("next_token:", hot_next)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
