#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--max-seq", type=int, default=128)
    args = parser.parse_args()

    hidden = [math.sin(i * 0.005) for i in range(HIDDEN_SIZE)]
    with QFastRuntime(max_seq=args.max_seq, layers=args.layers) as runtime:
        runtime.run_layers(hidden, layers=args.layers)
        start = time.perf_counter()
        for _ in range(args.repeat):
            runtime.reset_sequence_state()
            runtime.run_layers(hidden, layers=args.layers)
        seconds = time.perf_counter() - start

    print("mode: qfast-runtime-layers-bench")
    print("layers:", args.layers)
    print("repeat:", args.repeat)
    print("seconds:", round(seconds, 6))
    print("ms_per_pass:", round(seconds * 1000 / args.repeat, 6))
    print("estimated_tokens_per_s_for_decoder_only:", round(args.repeat / seconds, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
