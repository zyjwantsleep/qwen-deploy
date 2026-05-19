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

from qfast.pack.qfast_io import MAGIC, VERSION, QFastFile
from qwen35.pure.safetensors_io import ShardedSafeTensors


def _bf16_bytes_to_f32_matrix(raw: bytes, rows: int, cols: int):
    import numpy as np

    bf16 = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
    f32_bits = bf16.astype(np.uint32) << 16
    return f32_bits.view(np.float32)


def _pack_signed_int4_numpy(q):
    import numpy as np

    q_u8 = q.astype(np.int8).view(np.uint8) & 0x0F
    lo = q_u8[..., 0::2]
    hi = q_u8[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def quantize_embedding_tile8x64(
    model_dir: Path,
    tensor_name: str,
    *,
    limit_rows: int = 0,
    chunk_rows: int = 1024,
) -> tuple[bytes, list[int], list[int]]:
    import numpy as np

    weights = ShardedSafeTensors(model_dir)
    meta = weights.meta(tensor_name)
    if meta["dtype"] != "BF16":
        raise ValueError(f"{tensor_name}: expected BF16, got {meta['dtype']}")
    rows, cols = list(meta["shape"])
    if cols % 64 != 0:
        raise ValueError(f"{tensor_name}: cols must be divisible by 64, got {cols}")
    packed_rows = rows if limit_rows <= 0 else min(rows, int(limit_rows))
    groups = cols // 64
    row_tiles = math.ceil(packed_rows / 8)
    out = bytearray(groups * row_tiles * 272)
    shard = weights.file_for(tensor_name)

    for start in range(0, packed_rows, chunk_rows):
        count = min(chunk_rows, packed_rows - start)
        raw, dtype, shape = shard.read_matrix_slice_bytes(tensor_name, start, count, 0, cols)
        if dtype != "BF16" or shape != [count, cols]:
            raise ValueError(f"{tensor_name}: unexpected chunk {dtype} {shape}")
        values = _bf16_bytes_to_f32_matrix(raw, count, cols).reshape(count, groups, 64)
        max_abs = np.max(np.abs(values), axis=2)
        scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
        q = np.rint(values / scales[..., None])
        q = np.clip(q, -8, 7).astype(np.int8)
        packed_q = _pack_signed_int4_numpy(q)
        scale_bytes = scales.astype(np.float16).view(np.uint8).reshape(count, groups, 2)
        rows_payload = np.empty((count, groups, 34), dtype=np.uint8)
        rows_payload[:, :, 0:2] = scale_bytes
        rows_payload[:, :, 2:34] = packed_q

        for local_row in range(count):
            row = start + local_row
            row_tile = row // 8
            row_in_tile = row - row_tile * 8
            for group in range(groups):
                dst = (group * row_tiles + row_tile) * 272 + row_in_tile * 34
                out[dst : dst + 34] = rows_payload[local_row, group].tobytes()
        done = start + count
        if done == packed_rows or done % (chunk_rows * 8) == 0:
            print(f"embedding_rows_packed: {done}/{packed_rows}", flush=True)

    one = struct.pack("<e", 1.0)
    for pad_row in range(packed_rows, row_tiles * 8):
        row_tile = pad_row // 8
        row_in_tile = pad_row - row_tile * 8
        for group in range(groups):
            dst = (group * row_tiles + row_tile) * 272 + row_in_tile * 34
            out[dst : dst + 2] = one
    return bytes(out), [packed_rows, cols], [rows, cols]


def copy_payload(src: Path, dst, *, offset: int, nbytes: int, chunk_size: int = 64 * 1024 * 1024) -> None:
    with src.open("rb") as f:
        f.seek(offset)
        remaining = nbytes
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                raise EOFError(f"unexpected EOF while copying {src}")
            dst.write(chunk)
            remaining -= len(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description="Append INT4_TILE8X64 embedding/lm_head to an existing qfast pack.")
    parser.add_argument("--model", default="models/Qwen3.5-4B")
    parser.add_argument("--base", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--out", default="qfast/qwen35_4b.int4head.qfast")
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()

    model = Path(args.model)
    base_path = Path(args.base)
    out_path = Path(args.out)
    tensor_name = "model.language_model.embed_tokens.weight"
    base = QFastFile(base_path)
    if tensor_name in base._by_name and args.limit_rows <= 0:
        raise SystemExit(f"{base_path} already has full {tensor_name}")

    payload, shape, source_shape = quantize_embedding_tile8x64(
        model,
        tensor_name,
        limit_rows=args.limit_rows,
        chunk_rows=args.chunk_rows,
    )
    base_payload_size = base_path.stat().st_size - base.data_offset
    directory = [
        {
            "name": item.name,
            "role": item.role,
            "layout": item.layout,
            "dtype": item.dtype,
            "shape": item.shape,
            "tile_rows": item.tile_rows,
            "group_cols": item.group_cols,
            "payload_offset": item.payload_offset,
            "payload_size": item.payload_size,
        }
        for item in base.tensors
        if item.name != tensor_name
    ]
    directory.append(
        {
            "name": tensor_name,
            "role": "embedding",
            "layout": "INT4_TILE8X64_V1",
            "dtype": "INT4",
            "shape": shape,
            "source_shape": source_shape,
            "tile_rows": 8,
            "group_cols": 64,
            "payload_offset": base_payload_size,
            "payload_size": len(payload),
        }
    )
    header = dict(base.header)
    header["includes_embedding"] = True
    header["tensor_count"] = len(directory)
    header["embedding_layout"] = "INT4_TILE8X64_V1"
    header["embedding_shape"] = shape
    header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    directory_raw = json.dumps(directory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<Q", len(header_raw)))
        f.write(header_raw)
        f.write(struct.pack("<Q", len(directory_raw)))
        f.write(directory_raw)
        copy_payload(base_path, f, offset=base.data_offset, nbytes=base_payload_size)
        f.write(payload)
    print("mode: qfast-add-embedding-int4")
    print("base:", base_path)
    print("out:", out_path)
    print("embedding_shape:", shape)
    print("embedding_bytes:", len(payload))
    print("bytes:", out_path.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
