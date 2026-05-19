#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    token_ids = [9419, 11, 353, 1044, 374, 264, 1296, 311, 4320] * ((args.tokens + 8) // 9)
    token_ids = token_ids[: args.tokens]
    with QFastRuntime(layers=args.layers, max_seq=max(16, args.tokens + 8)) as runtime:
        runtime.prefill_linear_prefix_chunk_bf16_to_current(token_ids, layers=args.layers)

        runtime.reset_sequence_state()
        start = time.perf_counter()
        for _ in range(args.repeat):
            runtime.reset_sequence_state()
            for token_id in token_ids:
                hidden = runtime.embed_token_to_device(token_id)
                runtime.run_layers_from_device(hidden, layers=args.layers)
        seq_seconds = time.perf_counter() - start

        runtime.reset_sequence_state()
        start = time.perf_counter()
        for _ in range(args.repeat):
            runtime.reset_sequence_state()
            runtime.prefill_linear_prefix_chunk_bf16_to_current(token_ids, layers=args.layers)
        chunk_seconds = time.perf_counter() - start

    seq_ms = seq_seconds * 1000 / args.repeat
    chunk_ms = chunk_seconds * 1000 / args.repeat
    print("mode: qfast-prefill-linear-prefix-chunk-bench")
    print("tokens:", args.tokens)
    print("layers:", args.layers)
    print("repeat:", args.repeat)
    print("token_by_token_ms:", round(seq_ms, 6))
    print("chunk_ms:", round(chunk_ms, 6))
    print("token_by_token_ms_per_token:", round(seq_ms / args.tokens, 6))
    print("chunk_ms_per_token:", round(chunk_ms / args.tokens, 6))
    print("speedup:", round(seq_ms / chunk_ms, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
