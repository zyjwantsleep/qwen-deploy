from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


DEFAULT_SPLITSEQ_MIN_SEQ = 512
DEFAULT_SPLITSEQ_TILE = 64
DEFAULT_QKVZ_MODE = "off"
DEFAULT_MLP_DECODE_MODE = "fused"
DEFAULT_MLP_DOWN_MODE = "fused"
DEFAULT_LINEAR_PROJ_PROFILE = "default"
DEFAULT_MLP_GATE_UP_KERNEL = "default"


def configure_default_decode_env() -> None:
    os.environ.setdefault("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ", str(DEFAULT_SPLITSEQ_MIN_SEQ))
    os.environ.setdefault("QFAST_FULL_ATTN_SPLITSEQ_TILE", str(DEFAULT_SPLITSEQ_TILE))


def qkv_z_decode_mode() -> str:
    value = os.environ.get("QFAST_QKVZ_GROUPED_DECODE", "")
    if value in {"2", "v2", "interleaved"}:
        return "v2"
    if value in {"1", "v1", "true"}:
        return "v1"
    return "off"


def mlp_decode_mode() -> str:
    value = os.environ.get("QFAST_MLP_DECODE_MODE", "")
    if value in {"0", "split"}:
        return "split"
    return "fused"


def mlp_down_mode() -> str:
    value = os.environ.get("QFAST_MLP_DOWN_MODE", "")
    if value in {"0", "split"}:
        return "split"
    return "fused"


def mlp_gate_up_kernel_mode() -> str:
    value = os.environ.get("QFAST_MLP_GATE_UP_DECODE_KERNEL", "")
    if value in {"1", "sharedx"}:
        return "sharedx"
    if value == "fastsilu":
        return "fastsilu"
    return "default"


def linear_proj_profile_mode() -> str:
    value = os.environ.get("QFAST_LINEAR_PROJ_DECODE_PROFILE", "")
    if value in {"1", "true", "split"}:
        return "split"
    return "default"


def splitseq_min_seq() -> int:
    value = os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ", "")
    if value == "":
        return DEFAULT_SPLITSEQ_MIN_SEQ
    parsed = int(value)
    return parsed if parsed >= 0 else DEFAULT_SPLITSEQ_MIN_SEQ


def splitseq_tile() -> int:
    value = os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_TILE", "")
    if value == "":
        return DEFAULT_SPLITSEQ_TILE
    parsed = int(value)
    return parsed if parsed > 0 else DEFAULT_SPLITSEQ_TILE


@dataclass(frozen=True)
class DecodeStrategy:
    phase: str
    execution: str
    batch: int
    q_len: int
    kv_len: int | None
    weight_layout: str
    kv_cache_dtype: str
    qkvz_mode: str
    mlp_decode_mode: str
    mlp_down_mode: str
    linear_proj_profile: str
    mlp_gate_up_kernel: str
    full_attention_path: str
    linear_attention_input_projection: str
    mlp_gate_up_path: str
    mlp_down_path: str
    is_default_fast_path: bool
    experimental_paths: tuple[str, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_decode_strategy(
    *,
    phase: str = "decode",
    use_graph: bool = False,
    batch: int = 1,
    q_len: int = 1,
    kv_len: int | None = None,
    weight_layout: str = "tile8x64",
    kv_cache_dtype: str = "bf16",
) -> DecodeStrategy:
    qkvz = qkv_z_decode_mode()
    mlp = mlp_decode_mode()
    down = mlp_down_mode()
    gate_up_kernel = mlp_gate_up_kernel_mode()
    linear_profile = linear_proj_profile_mode()
    min_seq = splitseq_min_seq()
    tile = splitseq_tile()

    experimental: list[str] = []
    notes: list[str] = []
    execution = "graph_device_seq" if use_graph else "normal_loop"
    if use_graph:
        experimental.append("graph_device_seq")
        notes.append("graph path does not currently use host splitseq dispatch")

    if phase == "prefill":
        full_attention = "chunk_prefill"
        linear_input = "batch_prefill_two_gemv_qkv_z_plus_dual_ab"
    elif use_graph:
        full_attention = "device_seq_plain_full_attention"
        linear_input = "decode_qkv_z_a_b_fused_default"
    else:
        splitseq_enabled = min_seq > 0 and (kv_len is None or kv_len >= min_seq)
        full_attention = f"splitseq_tile{tile}" if splitseq_enabled else "plain_full_attention"
        linear_input = "decode_qkv_z_a_b_fused_default"

    if qkvz == "v1":
        linear_input = "decode_qkv_z_ab_grouped_v1"
        experimental.append("qkvz_grouped_v1")
    elif qkvz == "v2":
        linear_input = "decode_qkv_z_interleaved_ab_v2"
        experimental.append("qkvz_grouped_v2")

    if linear_profile == "split":
        linear_input = "diagnostic_split_qkv_z_a_b"
        experimental.append("linear_projection_split_profile")

    if mlp == "split":
        mlp_gate_up = "dual_gemv_then_silu_mul"
        experimental.append("mlp_gate_up_split_profile")
    else:
        mlp_gate_up = "dual_gemv_silu_fused"
    if gate_up_kernel == "sharedx":
        mlp_gate_up = "dual_gemv_silu_fused_sharedx"
        experimental.append("mlp_gate_up_sharedx_kernel")
    elif gate_up_kernel == "fastsilu":
        mlp_gate_up = "dual_gemv_fast_silu_fused"
        experimental.append("mlp_gate_up_fastsilu_kernel")

    if down == "split":
        mlp_down = "down_gemv_then_residual_add"
        experimental.append("mlp_down_residual_split_profile")
    else:
        mlp_down = "down_gemv_residual_fused"

    if phase == "decode" and (batch != 1 or q_len != 1):
        experimental.append("non_decode_shape")
        notes.append("default optimized decode assumes batch=1 and q_len=1")
    if weight_layout != "tile8x64":
        experimental.append(f"weight_layout:{weight_layout}")
    if kv_cache_dtype != "bf16":
        notes.append(f"kv cache dtype is {kv_cache_dtype}; default measurements use bf16")

    default_fast_path = (
        phase == "decode"
        and execution == "normal_loop"
        and batch == 1
        and q_len == 1
        and qkvz == DEFAULT_QKVZ_MODE
        and mlp == DEFAULT_MLP_DECODE_MODE
        and down == DEFAULT_MLP_DOWN_MODE
        and gate_up_kernel == DEFAULT_MLP_GATE_UP_KERNEL
        and linear_profile == DEFAULT_LINEAR_PROJ_PROFILE
        and weight_layout == "tile8x64"
    )

    return DecodeStrategy(
        phase=phase,
        execution=execution,
        batch=batch,
        q_len=q_len,
        kv_len=kv_len,
        weight_layout=weight_layout,
        kv_cache_dtype=kv_cache_dtype,
        qkvz_mode=qkvz,
        mlp_decode_mode=mlp,
        mlp_down_mode=down,
        linear_proj_profile=linear_profile,
        mlp_gate_up_kernel=gate_up_kernel,
        full_attention_path=full_attention,
        linear_attention_input_projection=linear_input,
        mlp_gate_up_path=mlp_gate_up,
        mlp_down_path=mlp_down,
        is_default_fast_path=default_fast_path,
        experimental_paths=tuple(experimental),
        notes=tuple(notes),
    )
