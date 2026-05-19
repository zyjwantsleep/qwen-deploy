#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="qfast/qwen35_4b.qfast")
    args = parser.parse_args()
    qfast = QFastFile(Path(args.path))
    layouts = Counter(item.layout for item in qfast.tensors)
    roles = Counter(item.role for item in qfast.tensors)
    print("mode: qfast-check")
    print("path:", args.path)
    print("tensor_count:", len(qfast.tensors))
    print("layout_counts:", dict(layouts))
    print("role_counts:", dict(roles))
    for item in qfast.tensors[:8]:
        print("tensor:", item.name, item.layout, item.shape, item.payload_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
