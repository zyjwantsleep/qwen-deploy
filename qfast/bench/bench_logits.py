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
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--max-seq", type=int, default=128)
    parser.add_argument("--logits-blocks", type=int, default=16384)
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    args = parser.parse_args()

    with QFastRuntime(max_seq=args.max_seq, logits_blocks=args.logits_blocks, qfast_path=args.qfast_path) as runtime:
        hidden = runtime.embed_token_to_device(args.token_id)
        decoded = runtime.run_layers_from_device(hidden)
        runtime.next_token_from_device(decoded)
        start = time.perf_counter()
        last = (-1, 0.0)
        for _ in range(args.repeat):
            last = runtime.next_token_from_device(decoded)
        seconds = time.perf_counter() - start

    print("mode: qfast-logits-bench")
    print("logits_blocks:", args.logits_blocks)
    print("qfast_path:", args.qfast_path)
    print("embed_weight_dtype:", runtime._embed_weight_dtype)
    print("repeat:", args.repeat)
    print("last_next_id:", last[0])
    print("last_logit:", last[1])
    print("seconds:", round(seconds, 6))
    print("ms_per_logits:", round(seconds * 1000 / args.repeat, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
