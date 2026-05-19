#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.pack.qfast_io import QFastFile
from qwen35.pure.qpack_io import QPackFile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    path = Path(args.pack)
    try:
        qfast = QFastFile(path)
    except ValueError:
        qfast = QPackFile(path)
    for name in args.names:
        item = qfast.meta(name)
        shape = getattr(item, "shape", getattr(item, "source_shape", None))
        dtype = getattr(item, "dtype", getattr(item, "source_dtype", None))
        layout = getattr(item, "layout", getattr(item, "encoding", None))
        print(name, shape, dtype, layout, item.payload_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
