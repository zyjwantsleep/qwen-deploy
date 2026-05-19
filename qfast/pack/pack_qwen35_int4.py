#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35.pure.qpack_io import QPackFile
from qfast.pack.layouts import (
    QKV_Z_INTERLEAVED_LAYOUT,
    QKV_Z_INTERLEAVED_SLOT_BYTES,
    interleave_qkv_z_tile8x64,
)


MAGIC = b"QFASTPK1"
VERSION = 1


def repack_int4_block64_to_tile8x64(raw: bytes, rows: int, cols: int) -> bytes:
    block64_groups = math.ceil(cols / 64)
    row_bytes = block64_groups * 34
    row_tiles = math.ceil(rows / 8)
    out = bytearray(block64_groups * row_tiles * 272)
    for group in range(block64_groups):
        for row_tile in range(row_tiles):
            tile_offset = (group * row_tiles + row_tile) * 272
            for r in range(8):
                row = row_tile * 8 + r
                dst = tile_offset + r * 34
                if row >= rows:
                    out[dst : dst + 2] = struct.pack("<e", 1.0)
                    continue
                src = row * row_bytes + group * 34
                out[dst : dst + 34] = raw[src : src + 34]
    return bytes(out)


def _linear_attn_qkv_z_key(name: str) -> tuple[str, str] | None:
    qkv_suffix = ".linear_attn.in_proj_qkv.weight"
    z_suffix = ".linear_attn.in_proj_z.weight"
    if name.endswith(qkv_suffix):
        return name[: -len(qkv_suffix)], "qkv"
    if name.endswith(z_suffix):
        return name[: -len(z_suffix)], "z"
    return None


def copy_payload(
    src: Path,
    dst,
    *,
    offset: int,
    nbytes: int,
    base_offset: int = 0,
    chunk_size: int = 64 * 1024 * 1024,
) -> None:
    with src.open("rb") as f:
        f.seek(base_offset + offset)
        remaining = nbytes
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                raise EOFError(f"unexpected EOF while copying {src}")
            dst.write(chunk)
            remaining -= len(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack Qwen3.5-4B weights for qfast.")
    parser.add_argument("--source-qpack", default="qwen35/qpack.int4.qpack")
    parser.add_argument("--out", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--tokenizer-json", default=None, help="optional tokenizer.json to embed into the qfast header")
    args = parser.parse_args()

    source = Path(args.source_qpack)
    out = Path(args.out)
    if not source.exists():
        raise SystemExit(f"source qpack not found: {source}")
    qpack = QPackFile(source)
    tokenizer_json = None
    if args.tokenizer_json:
        tokenizer_path = Path(args.tokenizer_json)
        if not tokenizer_path.exists():
            raise SystemExit(f"tokenizer json not found: {tokenizer_path}")
        tokenizer_json = tokenizer_path.read_text(encoding="utf-8")
    directory: list[dict] = []
    payload_specs: list[dict[str, object]] = []
    payload_offset = 0
    packed_int4 = 0
    packed_qkv_z_interleaved = 0
    copied_raw = 0
    linear_qkv_z: dict[str, dict[str, dict[str, object]]] = {}

    for item in qpack.tensors:
        if item.encoding == "INT4_BLOCK64":
            if len(item.source_shape) != 2:
                continue
            rows, cols = item.source_shape
            payload_size = math.ceil(rows / 8) * math.ceil(cols / 64) * 272
            entry = {
                "name": item.name,
                "role": item.role,
                "source_encoding": item.encoding,
                "layout": "INT4_TILE8X64_V1",
                "dtype": "INT4",
                "shape": [rows, cols],
                "tile_rows": 8,
                "group_cols": 64,
                "payload_offset": payload_offset,
                "payload_size": payload_size,
            }
            payload_specs.append(
                spec := {
                    "kind": "int4",
                    "name": item.name,
                    "rows": rows,
                    "cols": cols,
                    "source_offset": item.payload_offset,
                    "source_size": item.payload_size,
                }
            )
            qkv_z_key = _linear_attn_qkv_z_key(item.name)
            if qkv_z_key is not None:
                prefix, slot = qkv_z_key
                linear_qkv_z.setdefault(prefix, {})[slot] = spec
            payload_offset += payload_size
            packed_int4 += 1
        elif item.encoding in {"BF16_RAW", "F32_RAW"}:
            entry = {
                "name": item.name,
                "role": item.role,
                "source_encoding": item.encoding,
                "layout": item.encoding,
                "dtype": item.source_dtype,
                "shape": list(item.source_shape),
                "tile_rows": 0,
                "group_cols": 0,
                "payload_offset": payload_offset,
                "payload_size": item.payload_size,
            }
            payload_specs.append(
                {
                    "kind": "raw",
                    "source_offset": item.payload_offset,
                    "source_size": item.payload_size,
                }
            )
            payload_offset += item.payload_size
            copied_raw += 1
        else:
            raise ValueError(f"{item.name}: unsupported qpack encoding {item.encoding}")
        directory.append(entry)

    for prefix in sorted(linear_qkv_z):
        pair = linear_qkv_z[prefix]
        if "qkv" not in pair or "z" not in pair:
            continue
        qkv_spec = pair["qkv"]
        z_spec = pair["z"]
        if int(qkv_spec["cols"]) != int(z_spec["cols"]):
            raise ValueError(f"{prefix}.linear_attn: qkv/z hidden size mismatch")
        cols = int(qkv_spec["cols"])
        qkv_rows = int(qkv_spec["rows"])
        z_rows = int(z_spec["rows"])
        payload_size = math.ceil(cols / 64) * max(math.ceil(qkv_rows / 8), math.ceil(z_rows / 8)) * QKV_Z_INTERLEAVED_SLOT_BYTES
        directory.append(
            {
                "name": f"{prefix}.linear_attn.in_proj_qkv_z.interleaved_v2.weight",
                "role": "weight",
                "source_encoding": "INT4_BLOCK64",
                "layout": QKV_Z_INTERLEAVED_LAYOUT,
                "dtype": "INT4",
                "shape": [qkv_rows, z_rows, cols],
                "tile_rows": 8,
                "group_cols": 64,
                "payload_offset": payload_offset,
                "payload_size": payload_size,
            }
        )
        payload_specs.append(
            {
                "kind": "qkv_z_interleaved_v2",
                "qkv": qkv_spec,
                "z": z_spec,
            }
        )
        payload_offset += payload_size
        packed_qkv_z_interleaved += 1

    def write_payload(dst, spec: dict[str, object]) -> None:
        kind = spec["kind"]
        if kind == "raw":
            copy_payload(
                source,
                dst,
                offset=int(spec["source_offset"]),
                nbytes=int(spec["source_size"]),
                base_offset=qpack.data_offset,
            )
            return
        if kind == "int4":
            with source.open("rb") as f:
                f.seek(qpack.data_offset + int(spec["source_offset"]))
                source_payload = f.read(int(spec["source_size"]))
            if len(source_payload) != int(spec["source_size"]):
                raise EOFError(f"unexpected EOF while reading {spec['name']}")
            payload = repack_int4_block64_to_tile8x64(source_payload, int(spec["rows"]), int(spec["cols"]))
            dst.write(payload)
            return
        if kind == "qkv_z_interleaved_v2":
            qkv_spec = spec["qkv"]
            z_spec = spec["z"]
            with source.open("rb") as f:
                f.seek(qpack.data_offset + int(qkv_spec["source_offset"]))
                qkv_raw = f.read(int(qkv_spec["source_size"]))
                f.seek(qpack.data_offset + int(z_spec["source_offset"]))
                z_raw = f.read(int(z_spec["source_size"]))
            if len(qkv_raw) != int(qkv_spec["source_size"]):
                raise EOFError(f"unexpected EOF while reading {qkv_spec['name']}")
            if len(z_raw) != int(z_spec["source_size"]):
                raise EOFError(f"unexpected EOF while reading {z_spec['name']}")
            qkv_payload = repack_int4_block64_to_tile8x64(qkv_raw, int(qkv_spec["rows"]), int(qkv_spec["cols"]))
            z_payload = repack_int4_block64_to_tile8x64(z_raw, int(z_spec["rows"]), int(z_spec["cols"]))
            payload = interleave_qkv_z_tile8x64(
                qkv_payload,
                z_payload,
                qkv_rows=int(qkv_spec["rows"]),
                z_rows=int(z_spec["rows"]),
                cols=int(qkv_spec["cols"]),
            )
            dst.write(payload)
            return
        raise ValueError(f"unsupported payload kind: {kind}")

    header = {
        "format": "qfast",
        "version": VERSION,
        "source": str(source),
        "model": qpack.header.get("model", {}),
        "layout_counts": {
            "INT4_TILE8X64_V1": packed_int4,
            QKV_Z_INTERLEAVED_LAYOUT: packed_qkv_z_interleaved,
            "BF16_RAW": sum(1 for item in qpack.tensors if item.encoding == "BF16_RAW"),
            "F32_RAW": sum(1 for item in qpack.tensors if item.encoding == "F32_RAW"),
        },
        "tokenizer_json": tokenizer_json,
        "includes_embedding": True,
        "includes_full_attention": True,
        "includes_raw_weights": True,
        "tensor_count": len(directory),
    }
    header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    directory_raw = json.dumps(directory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<Q", len(header_raw)))
        f.write(header_raw)
        f.write(struct.pack("<Q", len(directory_raw)))
        f.write(directory_raw)
        for spec in payload_specs:
            write_payload(f, spec)
    print("mode: qfast-pack-qwen35-int4")
    print("source:", source)
    print("out:", out)
    print("packed_int4:", packed_int4)
    print("packed_qkv_z_interleaved_v2:", packed_qkv_z_interleaved)
    print("copied_raw:", copied_raw)
    print("bytes:", out.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
