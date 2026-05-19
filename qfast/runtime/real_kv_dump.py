from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import ctypes
import numpy as np

from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS
from qfast.runtime.kv_block_table import KVBlockTableEntry


@dataclass(frozen=True)
class RealKVBlockDump:
    layer: int
    token_start: int
    token_end: int
    heads: int
    head_dim: int
    cache_keys: np.ndarray
    cache_values: np.ndarray

    @property
    def token_count(self) -> int:
        return max(0, self.token_end - self.token_start)


@dataclass(frozen=True)
class RealKVPhysicalBlockStats:
    layer: int
    token_start: int
    token_end: int
    token_count: int
    k_abs_max: float
    v_abs_max: float

    @property
    def valid_nonzero(self) -> bool:
        return self.k_abs_max > 0.0 or self.v_abs_max > 0.0


def _copy_device_bytes_to_host(lib, ptr: int, bytes_count: int) -> bytes:
    arr = (ctypes.c_ubyte * bytes_count)()
    code = lib.qfast_cuda_copy_device_to_host(arr, ptr, bytes_count)
    if code != 0:
        raise RuntimeError(f"device to host copy failed: {code}")
    return bytes(arr)


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    vals = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return vals.view(np.float32).copy()


def dump_full_attn_cache_block(runtime, layer: int, token_start: int, token_end: int) -> RealKVBlockDump:
    """Copy a physical full-attention KV cache token range to host.

    The token range here is a physical cache slot range.  It is only equal to
    logical token positions when the active runtime path writes KV linearly.
    Long decode window/fallback paths can break that assumption.
    """
    if token_end <= token_start:
        raise ValueError("empty range")
    item = runtime._resident[layer]
    if not hasattr(item, "cache_keys") or not hasattr(item, "cache_values"):
        raise RuntimeError(f"layer {layer} is not full attention")
    heads = FULL_NUM_HEADS
    head_dim = FULL_HEAD_DIM
    count = token_end - token_start
    flat = heads * head_dim
    offset = token_start * flat
    dtype_bytes = 2 if getattr(runtime, "kv_cache_dtype", "bf16") == "bf16" else 4
    bytes_count = count * flat * dtype_bytes
    raw_k = item.cache_keys + offset * dtype_bytes
    raw_v = item.cache_values + offset * dtype_bytes
    k_bytes = _copy_device_bytes_to_host(runtime.lib, raw_k, bytes_count)
    v_bytes = _copy_device_bytes_to_host(runtime.lib, raw_v, bytes_count)
    if dtype_bytes == 2:
        k = _bf16_to_f32(k_bytes)
        v = _bf16_to_f32(v_bytes)
    else:
        k = np.frombuffer(k_bytes, dtype=np.float32).copy()
        v = np.frombuffer(v_bytes, dtype=np.float32).copy()
    return RealKVBlockDump(
        layer=layer,
        token_start=token_start,
        token_end=token_end,
        heads=heads,
        head_dim=head_dim,
        cache_keys=k.reshape(count, heads, head_dim),
        cache_values=v.reshape(count, heads, head_dim),
    )


def dump_full_attn_cache_entry(runtime, entry: KVBlockTableEntry) -> RealKVBlockDump:
    if not entry.valid:
        raise ValueError(f"cannot dump invalid KV block table entry: block_id={entry.block_id}")
    if entry.physical_end <= entry.physical_start:
        raise ValueError(f"empty physical range for block_id={entry.block_id}")
    return dump_full_attn_cache_block(runtime, entry.layer, entry.physical_start, entry.physical_end)


def full_layer_seq_snapshot(runtime) -> list[dict[str, int]]:
    full_seq = getattr(runtime, "_dispatch_arrays", {}).get("full_seq")
    rows: list[dict[str, int]] = []
    for layer, item in enumerate(runtime._resident):
        if not hasattr(item, "cache_keys") or not hasattr(item, "cache_values"):
            continue
        dispatch_seq = int(full_seq[layer]) if full_seq is not None else int(getattr(item.seq, "value", 0))
        rows.append(
            {
                "layer": int(layer),
                "item_seq": int(getattr(item.seq, "value", 0)),
                "dispatch_full_seq": dispatch_seq,
            }
        )
    return rows


def scan_full_attn_cache_nonzero(
    runtime,
    layer: int,
    *,
    token_start: int = 0,
    token_end: int | None = None,
    block_tokens: int = 512,
) -> list[RealKVPhysicalBlockStats]:
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    max_seq = int(getattr(runtime, "max_seq"))
    end = max_seq if token_end is None else min(int(token_end), max_seq)
    start = max(0, int(token_start))
    rows: list[RealKVPhysicalBlockStats] = []
    for block_start in range(start, end, block_tokens):
        block_end = min(end, block_start + block_tokens)
        if block_end <= block_start:
            continue
        dump = dump_full_attn_cache_block(runtime, layer, block_start, block_end)
        rows.append(
            RealKVPhysicalBlockStats(
                layer=int(layer),
                token_start=int(block_start),
                token_end=int(block_end),
                token_count=int(dump.token_count),
                k_abs_max=float(np.max(np.abs(dump.cache_keys))) if dump.token_count else 0.0,
                v_abs_max=float(np.max(np.abs(dump.cache_values))) if dump.token_count else 0.0,
            )
        )
    return rows


def chunk_ranges_for_tokens(total_tokens: int, block_tokens: int) -> list[tuple[int, int]]:
    if total_tokens <= 0:
        return []
    ranges = []
    for start in range(0, total_tokens, block_tokens):
        ranges.append((start, min(total_tokens, start + block_tokens)))
    return ranges


def flatten_real_kv_dump(dumps: Iterable[RealKVBlockDump]) -> tuple[np.ndarray, np.ndarray]:
    keys = [dump.cache_keys for dump in dumps]
    values = [dump.cache_values for dump in dumps]
    return np.concatenate(keys, axis=0), np.concatenate(values, axis=0)
