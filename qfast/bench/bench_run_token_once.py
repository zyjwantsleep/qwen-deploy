#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-id", type=int, default=3838)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-seq", type=int, default=128)
    parser.add_argument("--logits-blocks", type=int, default=16384)
    parser.add_argument("--qfast-path", type=Path, default=ROOT / "qfast" / "qwen35_4b.qfast")
    parser.add_argument("--int4-logits", choices=("fused", "legacy"), default="fused")
    args = parser.parse_args()

    with QFastRuntime(
        qfast_path=args.qfast_path,
        max_seq=args.max_seq,
        logits_blocks=args.logits_blocks,
        int4_logits_fused=args.int4_logits == "fused",
    ) as runtime:
        runtime.run_token_once(args.token_id)
        start = time.perf_counter()
        last = (-1, 0.0)
        for _ in range(args.repeat):
            runtime.reset_sequence_state()
            last = runtime.run_token_once(args.token_id)
        seconds = time.perf_counter() - start

    print("mode: qfast-run-token-once-bench")
    print("token_id:", args.token_id)
    print("qfast_path:", args.qfast_path)
    print("embed_weight_dtype:", runtime._embed_weight_dtype)
    print("int4_logits:", args.int4_logits)
    print("repeat:", args.repeat)
    print("logits_blocks:", args.logits_blocks)
    print("last_next_id:", last[0])
    print("last_logit:", last[1])
    print("seconds:", round(seconds, 6))
    print("ms_per_token:", round(seconds * 1000 / args.repeat, 6))
    print("tokens_per_s:", round(args.repeat / seconds, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
