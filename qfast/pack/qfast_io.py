from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MAGIC = b"QFASTPK1"
VERSION = 1


@dataclass(slots=True)
class QFastTensorEntry:
    name: str
    role: str
    layout: str
    dtype: str
    shape: list[int]
    payload_offset: int
    payload_size: int
    tile_rows: int
    group_cols: int


class QFastFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            magic = f.read(len(MAGIC))
            if magic != MAGIC:
                raise ValueError(f"{self.path}: invalid qfast magic")
            version = struct.unpack("<I", f.read(4))[0]
            if version != VERSION:
                raise ValueError(f"{self.path}: unsupported qfast version {version}")
            header_len = struct.unpack("<Q", f.read(8))[0]
            self.header: dict[str, Any] = json.loads(f.read(header_len))
            directory_len = struct.unpack("<Q", f.read(8))[0]
            directory_data = json.loads(f.read(directory_len))
            self.data_offset = f.tell()
        self.tensors = [
            QFastTensorEntry(
                name=item["name"],
                role=item["role"],
                layout=item["layout"],
                dtype=item["dtype"],
                shape=list(item["shape"]),
                payload_offset=int(item["payload_offset"]),
                payload_size=int(item["payload_size"]),
                tile_rows=int(item["tile_rows"]),
                group_cols=int(item["group_cols"]),
            )
            for item in directory_data
        ]
        self._by_name = {item.name: item for item in self.tensors}

    def meta(self, name: str) -> QFastTensorEntry:
        return self._by_name[name]

    def read_tensor_bytes(self, name: str) -> bytes:
        item = self.meta(name)
        with self.path.open("rb") as f:
            f.seek(self.data_offset + item.payload_offset)
            return f.read(item.payload_size)

