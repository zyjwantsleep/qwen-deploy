#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.decode_strategy import build_decode_strategy, configure_default_decode_env


def main() -> int:
    parser = argparse.ArgumentParser(description="Print the effective qfast decode dispatch strategy.")
    parser.add_argument("--phase", choices=["decode", "prefill"], default="decode")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--q-len", type=int, default=1)
    parser.add_argument("--kv-len", type=int, default=None)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--weight-layout", default="tile8x64")
    args = parser.parse_args()
    configure_default_decode_env()
    strategy = build_decode_strategy(
        phase=args.phase,
        use_graph=args.graph,
        batch=args.batch,
        q_len=args.q_len,
        kv_len=args.kv_len,
        kv_cache_dtype=args.kv_cache_dtype,
        weight_layout=args.weight_layout,
    ).to_dict()
    print(json.dumps(strategy, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
