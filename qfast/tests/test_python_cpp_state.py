#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


def main() -> int:
    with QFastRuntime(max_seq=64) as runtime:
        runtime.cpp_state.reset_session("conv-smoke")
        runtime.cpp_state.append_message("user", [1, 2, 3], "hello", "m1")
        runtime.cpp_state.register_prompt_cache([1, 2], has_gpu_state=True)
        plan = runtime.cpp_state.plan_context_reuse([1, 2, 3, 4])
        if runtime.cpp_state.seq_len != 3:
            raise SystemExit(f"seq_len mismatch: {runtime.cpp_state.seq_len}")
        if not plan.prompt_cache_hit or plan.reused_tokens != 2:
            raise SystemExit(f"reuse plan mismatch: {plan}")
        if plan.replay_token_ids != [3, 4]:
            raise SystemExit(f"replay tail mismatch: {plan.replay_token_ids}")

        session = QFastSession(runtime)
        session.prefill_ids([5, 6])
        session.prefill_or_reuse_ids([5, 6, 7])
        if not session.last_context_reuse.prompt_cache_hit:
            raise SystemExit("session hot reuse did not hit prompt cache")
        if session.last_context_reuse.reused_tokens != 2:
            raise SystemExit(f"session hot reuse length mismatch: {session.last_context_reuse}")
        if session.generated_ids != [5, 6, 7]:
            raise SystemExit(f"session hot reuse token mismatch: {session.generated_ids}")

    print("mode: qfast-python-cpp-state-test")
    print("seq_len: 3")
    print("reused_tokens: 2")
    print("hot_reuse_tokens: 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
