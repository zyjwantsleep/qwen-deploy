#!/usr/bin/env python3
from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="qfast decode benchmark scaffold.")
    parser.add_argument("--pack", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--new-tokens", type=int, default=16)
    args = parser.parse_args()
    raise SystemExit(
        "qfast benchmark scaffold only. Implement C++ runtime binding before running "
        f"{args.new_tokens} tokens from {args.pack!r}."
    )


if __name__ == "__main__":
    raise SystemExit(main())

