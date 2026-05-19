from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Int8PackedTensor:
    values: np.ndarray
    scales: np.ndarray
    axis: int

    @property
    def bytes(self) -> int:
        return int(self.values.nbytes + self.scales.nbytes)


@dataclass(frozen=True)
class FP8E4M3Tensor:
    values: np.ndarray

    @property
    def bytes(self) -> int:
        return int(self.values.nbytes)


def pack_int8_symmetric(x: np.ndarray, *, axis: int = -1, eps: float = 1.0e-8) -> Int8PackedTensor:
    """Pack a tensor with symmetric per-vector INT8 scales.

    The default axis packs the last dimension, which matches KV vectors shaped
    like [tokens, heads, head_dim].  This is deliberately an offline reference
    path, not a runtime kernel format.
    """

    data = np.asarray(x, dtype=np.float32)
    max_abs = np.max(np.abs(data), axis=axis, keepdims=True)
    scales = np.maximum(max_abs / 127.0, eps).astype(np.float32)
    quant = np.clip(np.rint(data / scales), -127, 127).astype(np.int8)
    return Int8PackedTensor(values=quant, scales=np.squeeze(scales, axis=axis), axis=axis)


def unpack_int8_symmetric(packed: Int8PackedTensor) -> np.ndarray:
    scales = np.expand_dims(packed.scales.astype(np.float32), axis=packed.axis)
    return packed.values.astype(np.float32) * scales


def pack_fp8_e4m3(x: np.ndarray) -> FP8E4M3Tensor:
    """Pack float32 values into an offline E4M3-like FP8 reference format.

    This is for error studies only.  It is not a CUDA/runtime storage format.
    """

    data = np.asarray(x, dtype=np.float32)
    out = np.zeros(data.shape, dtype=np.uint8)
    finite = np.nan_to_num(data, nan=0.0, posinf=240.0, neginf=-240.0)
    sign = finite < 0
    abs_x = np.minimum(np.abs(finite), 240.0)
    nonzero = abs_x > 0.0
    normal = nonzero & (abs_x >= 2.0**-6)

    if np.any(normal):
        exp = np.floor(np.log2(abs_x[normal])).astype(np.int32)
        exp = np.clip(exp, -6, 7)
        mant = np.rint((abs_x[normal] / np.exp2(exp).astype(np.float32) - 1.0) * 8.0).astype(np.int32)
        carry = mant >= 8
        if np.any(carry):
            exp[carry] = np.clip(exp[carry] + 1, -6, 7)
            mant[carry] = 0
        exp_bits = np.clip(exp + 7, 1, 14).astype(np.uint8)
        out[normal] = (exp_bits << 3) | np.clip(mant, 0, 7).astype(np.uint8)

    subnormal = nonzero & ~normal
    if np.any(subnormal):
        mant = np.rint(abs_x[subnormal] / (2.0**-9)).astype(np.int32)
        out[subnormal] = np.clip(mant, 0, 7).astype(np.uint8)

    out[sign] |= np.uint8(0x80)
    return FP8E4M3Tensor(values=out)


def unpack_fp8_e4m3(packed: FP8E4M3Tensor) -> np.ndarray:
    values = np.asarray(packed.values, dtype=np.uint8)
    sign = np.where((values & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp_bits = ((values >> 3) & 0x0F).astype(np.int32)
    mant = (values & 0x07).astype(np.float32)
    out = np.zeros(values.shape, dtype=np.float32)
    normal = exp_bits > 0
    if np.any(normal):
        exp = exp_bits[normal] - 7
        out[normal] = (1.0 + mant[normal] / 8.0) * np.exp2(exp).astype(np.float32)
    subnormal = (exp_bits == 0) & (mant > 0)
    if np.any(subnormal):
        out[subnormal] = (mant[subnormal] / 8.0) * (2.0**-6)
    return out * sign


def tensor_error(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float32)
    cand = np.asarray(candidate, dtype=np.float32)
    diff = cand - ref
    ref_flat = ref.reshape(-1)
    cand_flat = cand.reshape(-1)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat))
    cosine = float(np.dot(ref_flat, cand_flat) / denom) if denom > 0.0 else 1.0
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "mean_abs": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "cosine": cosine,
    }


def attention_output(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Reference attention for q [heads, dim], k/v [tokens, heads, dim]."""

    qf = np.asarray(q, dtype=np.float32)
    kf = np.asarray(k, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    dim = qf.shape[-1]
    scores = np.einsum("hd,thd->ht", qf, kf) / np.sqrt(float(dim))
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.einsum("ht,thd->hd", probs, vf).astype(np.float32)


def old_kv_int8_memory_bytes(tokens: int, heads: int, head_dim: int, *, scale_bytes: int = 4) -> int:
    """Bytes for K+V INT8 plus per-token/head scale for each vector."""

    value_bytes = 2 * int(tokens) * int(heads) * int(head_dim)
    scale_overhead = 2 * int(tokens) * int(heads) * int(scale_bytes)
    return value_bytes + scale_overhead
