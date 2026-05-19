from __future__ import annotations

import ctypes
import heapq
import json
import math
import os
import random
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qfast.pack.layouts import QKV_Z_INTERLEAVED_LAYOUT, QKV_Z_INTERLEAVED_SLOT_BYTES, interleave_qkv_z_tile8x64
from qfast.pack.qfast_io import QFastFile
from qwen35.pure.cuda_fixed_plan import (
    FULL_HEAD_DIM,
    FULL_NUM_HEADS,
    FULL_NUM_KV_HEADS,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LAYER_TYPES,
    LINEAR_CHANNELS,
    LINEAR_CONV_KERNEL,
    LINEAR_KEY_DIM,
    LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS,
    NUM_LAYERS,
    RMS_NORM_EPS,
    VOCAB_SIZE,
)
from qfast.runtime.decode_strategy import (
    DEFAULT_SPLITSEQ_MIN_SEQ,
    DEFAULT_SPLITSEQ_TILE,
    build_decode_strategy,
    configure_default_decode_env,
    qkv_z_decode_mode,
    splitseq_tile,
)
from qfast.runtime.kv_block_table import KVBlockTable
from qfast.runtime.text_decode import decode_token_ids


ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "qfast" / "libqfast_kernels.so"
PROFILE = ROOT / "qfast" / "profiles" / "local.json"
KV_CACHE_BYTES_PER_VALUE = 2
KV_CACHE_DTYPE_BYTES = {"bf16": 2, "fp32": 4}
KV_CACHE_DTYPE_CODE = {"bf16": 0, "fp32": 1}


def _configure_default_decode_env() -> None:
    configure_default_decode_env()


class QFastPrefillProfileRecord(ctypes.Structure):
    _fields_ = [
        ("chunk_index", ctypes.c_int),
        ("layer", ctypes.c_int),
        ("layer_type", ctypes.c_int),
        ("op", ctypes.c_int),
        ("tokens", ctypes.c_int),
        ("seq_start", ctypes.c_int),
        ("seq_end", ctypes.c_int),
        ("ms", ctypes.c_float),
    ]


def _load_lib():
    _configure_default_decode_env()
    lib = ctypes.CDLL(str(LIB))
    lib.qfast_runtime_create.argtypes = []
    lib.qfast_runtime_create.restype = ctypes.c_void_p
    lib.qfast_runtime_destroy.argtypes = [ctypes.c_void_p]
    lib.qfast_runtime_load.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_runtime_load.restype = ctypes.c_int
    lib.qfast_runtime_reset_session.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.qfast_runtime_reset_session.restype = ctypes.c_int
    lib.qfast_runtime_append_message.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.qfast_runtime_append_message.restype = ctypes.c_int
    lib.qfast_runtime_restore_from_tokens.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.qfast_runtime_restore_from_tokens.restype = ctypes.c_int
    lib.qfast_runtime_register_prompt_cache_with_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_runtime_register_prompt_cache_with_meta.restype = ctypes.c_int
    lib.qfast_runtime_plan_context_reuse.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.qfast_runtime_plan_context_reuse.restype = ctypes.c_int
    lib.qfast_runtime_session_seq_len.argtypes = [ctypes.c_void_p]
    lib.qfast_runtime_session_seq_len.restype = ctypes.c_int
    lib.qfast_runtime_kv_cache_seq_len.argtypes = [ctypes.c_void_p]
    lib.qfast_runtime_kv_cache_seq_len.restype = ctypes.c_int
    lib.qfast_runtime_kv_cache_valid.argtypes = [ctypes.c_void_p]
    lib.qfast_runtime_kv_cache_valid.restype = ctypes.c_int
    lib.qfast_cuda_malloc_bytes.argtypes = [ctypes.c_uint64]
    lib.qfast_cuda_malloc_bytes.restype = ctypes.c_void_p
    lib.qfast_cuda_free.argtypes = [ctypes.c_void_p]
    lib.qfast_cuda_copy_host_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_host_to_device.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_host.restype = ctypes.c_int
    lib.qfast_cuda_copy_device_to_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_copy_device_to_device.restype = ctypes.c_int
    lib.qfast_cuda_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qfast_cuda_memset_zero.restype = ctypes.c_int
    lib.qfast_selected_old_kv_scratch_gather_int8_bf16.argtypes = [ctypes.c_void_p] * 8 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_selected_old_kv_scratch_gather_int8_bf16.restype = ctypes.c_int
    lib.qfast_bf16_kv_attention_f32.argtypes = [ctypes.c_void_p] * 4 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_bf16_kv_attention_f32.restype = ctypes.c_int
    lib.qfast_selected_old_kv_direct_attention_int8_bf16_f32.argtypes = [ctypes.c_void_p] * 8 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_selected_old_kv_direct_attention_int8_bf16_f32.restype = ctypes.c_int
    lib.qfast_prefill_profile_enable.argtypes = [ctypes.c_int]
    lib.qfast_prefill_profile_enable.restype = ctypes.c_int
    lib.qfast_prefill_profile_reset.argtypes = []
    lib.qfast_prefill_profile_reset.restype = ctypes.c_int
    lib.qfast_prefill_profile_set_chunk.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qfast_prefill_profile_set_chunk.restype = ctypes.c_int
    lib.qfast_prefill_profile_record_count.argtypes = []
    lib.qfast_prefill_profile_record_count.restype = ctypes.c_int
    lib.qfast_prefill_profile_copy_records.argtypes = [
        ctypes.POINTER(QFastPrefillProfileRecord),
        ctypes.c_int,
    ]
    lib.qfast_prefill_profile_copy_records.restype = ctypes.c_int
    lib.qfast_full_attention_splitseq_hit_count.argtypes = []
    lib.qfast_full_attention_splitseq_hit_count.restype = ctypes.c_int
    lib.qfast_full_attention_splitseq_reset_hit_count.argtypes = []
    lib.qfast_full_attention_splitseq_reset_hit_count.restype = ctypes.c_int
    lib.qfast_linear_layer_int4_tile8x64_f32.argtypes = [ctypes.c_void_p] * 33 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_linear_layer_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_full_layer_bf16_attn_int4_mlp_f32.argtypes = [ctypes.c_void_p] * 32 + [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_full_layer_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
    lib.qfast_full_layer_chunk_bf16_attn_int4_mlp_f32.argtypes = [ctypes.c_void_p] * 31 + [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_full_layer_chunk_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
    lib.qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32.argtypes = (
        lib.qfast_full_layer_chunk_bf16_attn_int4_mlp_f32.argtypes
    )
    lib.qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32.restype = ctypes.c_int
    lib.qfast_embedding_lookup_bf16_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_embedding_lookup_bf16_f32.restype = ctypes.c_int
    lib.qfast_embedding_lookup_int4_tile8x64_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_embedding_lookup_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_argmax_bf16_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_argmax_bf16_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_argmax_bf16_gpu_reduce_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_argmax_bf16_gpu_reduce_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32.argtypes = (
        lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32.argtypes
    )
    lib.qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_candidates_bf16_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_candidates_bf16_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_topk_candidates_bf16_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_topk_candidates_bf16_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_candidates_int4_tile8x64_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_candidates_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_final_norm_logits_topk_candidates_int4_tile8x64_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_float,
    ]
    lib.qfast_final_norm_logits_topk_candidates_int4_tile8x64_f32.restype = ctypes.c_int
    voidpp = ctypes.POINTER(ctypes.c_void_p)
    intp = ctypes.POINTER(ctypes.c_int)
    lib.qfast_decoder_layers_f32.argtypes = (
        [ctypes.c_int, intp]
        + [voidpp] * 24
        + [intp, intp]
        + [ctypes.c_void_p] * 25
        + [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
    )
    lib.qfast_decoder_layers_f32.restype = ctypes.c_int
    lib.qfast_generate_argmax_bf16_f32.argtypes = [
        ctypes.c_int,
        intp,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ] + list(lib.qfast_decoder_layers_f32.argtypes)
    lib.qfast_generate_argmax_bf16_f32.restype = ctypes.c_int
    lib.qfast_generate_argmax_bf16_graph_f32.argtypes = lib.qfast_generate_argmax_bf16_f32.argtypes
    lib.qfast_generate_argmax_bf16_graph_f32.restype = ctypes.c_int
    lib.qfast_create_argmax_bf16_graph_f32.argtypes = lib.qfast_generate_argmax_bf16_f32.argtypes
    lib.qfast_create_argmax_bf16_graph_f32.restype = ctypes.c_void_p
    lib.qfast_launch_argmax_bf16_graph_f32.argtypes = [ctypes.c_void_p, intp, intp]
    lib.qfast_launch_argmax_bf16_graph_f32.restype = ctypes.c_int
    lib.qfast_destroy_argmax_bf16_graph.argtypes = [ctypes.c_void_p]
    lib.qfast_destroy_argmax_bf16_graph.restype = ctypes.c_int
    lib.qfast_generate_argmax_int4_tile8x64_f32.argtypes = lib.qfast_generate_argmax_bf16_f32.argtypes
    lib.qfast_generate_argmax_int4_tile8x64_f32.restype = ctypes.c_int
    lib.qfast_prefill_ids_bf16_f32.argtypes = [
        ctypes.c_int,
        intp,
        ctypes.c_void_p,
        ctypes.c_int,
    ] + list(lib.qfast_decoder_layers_f32.argtypes)
    lib.qfast_prefill_ids_bf16_f32.restype = ctypes.c_int
    lib.qfast_prefill_linear_prefix_chunk_bf16_f32.argtypes = [
        ctypes.c_int,
        intp,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        intp,
    ] + [voidpp] * 16 + [intp] + [ctypes.c_void_p] * 15 + [ctypes.c_int] * 7 + [ctypes.c_float]
    lib.qfast_prefill_linear_prefix_chunk_bf16_f32.restype = ctypes.c_int
    lib.qfast_prefill_prefix_chunk_bf16_f32.argtypes = [
        ctypes.c_int,
        intp,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        intp,
    ] + [voidpp] * 16 + [voidpp] * 8 + [intp, intp] + [ctypes.c_void_p] * 24 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
    ]
    lib.qfast_prefill_prefix_chunk_bf16_f32.restype = ctypes.c_int
    lib.qfast_embedding_lookup_bf16_batch_f32.argtypes = [
        ctypes.c_void_p,
        intp,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_embedding_lookup_bf16_batch_f32.restype = ctypes.c_int
    lib.qfast_rms_norm_rows_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
    ]
    lib.qfast_rms_norm_rows_f32.restype = ctypes.c_int
    lib.qfast_add_rows_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_add_rows_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_mlp_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_mlp_batch_f32.restype = ctypes.c_int
    lib.qfast_linear_attention_proj_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_linear_attention_proj_batch_f32.restype = ctypes.c_int
    lib.qfast_linear_attention_scan_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_linear_attention_scan_batch_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_gemv_batch_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_batch4_f32.argtypes = lib.qfast_int4_tile8x64_gemv_batch_f32.argtypes
    lib.qfast_int4_tile8x64_gemv_batch4_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_gemv_batch8_f32.argtypes = lib.qfast_int4_tile8x64_gemv_batch_f32.argtypes
    lib.qfast_int4_tile8x64_gemv_batch8_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32.argtypes = (
        lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.argtypes
    )
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.restype = ctypes.c_int
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch8_f32.argtypes = (
        lib.qfast_int4_tile8x64_dual_gemv_silu_batch4_f32.argtypes
    )
    lib.qfast_int4_tile8x64_dual_gemv_silu_batch8_f32.restype = ctypes.c_int
    lib.qfast_bf16_gemv_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_bf16_gemv_batch_f32.restype = ctypes.c_int
    lib.qfast_linear_layer_chunk_int4_tile8x64_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qfast_linear_layer_chunk_int4_tile8x64_f32.restype = ctypes.c_int
    return lib


def _copy_bytes(lib, payload: bytes):
    arr = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    ptr = lib.qfast_cuda_malloc_bytes(len(payload))
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(payload))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy bytes failed: {code}")
    return ptr


def _copy_floats(lib, values: list[float]):
    arr = (ctypes.c_float * len(values))(*(float(v) for v in values))
    ptr = lib.qfast_cuda_malloc_bytes(len(values) * 4)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr, len(values) * 4)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy floats failed: {code}")
    return ptr


def _copy_numpy_array(lib, values: np.ndarray):
    arr = np.ascontiguousarray(values)
    ptr = lib.qfast_cuda_malloc_bytes(int(arr.nbytes))
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_copy_host_to_device(ptr, arr.ctypes.data_as(ctypes.c_void_p), int(arr.nbytes))
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"copy numpy array failed: {code}")
    return ptr


def _bf16_bytes_to_float(raw: bytes) -> float:
    bits = int.from_bytes(raw, "little") << 16
    return struct.unpack("<f", bits.to_bytes(4, "little"))[0]


def _copy_qfast_tensor_as_floats(lib, qfast: QFastFile, name: str):
    item = qfast.meta(name)
    raw = qfast.read_tensor_bytes(name)
    if item.dtype == "F32":
        if len(raw) % 4 != 0:
            raise ValueError(f"{name}: invalid F32 payload size")
        values = [struct.unpack_from("<f", raw, offset)[0] for offset in range(0, len(raw), 4)]
    elif item.dtype == "BF16":
        if len(raw) % 2 != 0:
            raise ValueError(f"{name}: invalid BF16 payload size")
        values = [_bf16_bytes_to_float(raw[offset : offset + 2]) for offset in range(0, len(raw), 2)]
    else:
        raise ValueError(f"{name}: unsupported float tensor dtype {item.dtype}")
    return _copy_floats(lib, values)


def _qkv_z_decode_mode() -> str:
    return qkv_z_decode_mode()


def _malloc_zero(lib, bytes_count: int):
    ptr = lib.qfast_cuda_malloc_bytes(bytes_count)
    if not ptr:
        raise RuntimeError("cuda malloc failed")
    code = lib.qfast_cuda_memset_zero(ptr, bytes_count)
    if code != 0:
        lib.qfast_cuda_free(ptr)
        raise RuntimeError(f"cuda memset failed: {code}")
    return ptr


def _profile_logits_blocks(default: int = 16384) -> int:
    if not PROFILE.exists():
        return default
    try:
        data = json.loads(PROFILE.read_text(encoding="utf-8"))
        return int(data.get("best_logits_blocks", default))
    except Exception:
        return default


def _file_fingerprint(path: Path) -> str:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return str(path)
    return f"{path.name}:{stat.st_size}:{int(stat.st_mtime_ns)}"


@dataclass(slots=True)
class QFastContextReusePlan:
    prompt_cache_hit: bool
    reused_tokens: int
    replay_token_ids: list[int]


@dataclass(slots=True)
class SelectedOldKVScratchLayer:
    layer: int
    old_k_values: int
    old_v_values: int
    old_k_scales: int
    old_v_scales: int
    scratch_keys: int
    scratch_values: int
    old_tokens: int
    max_scratch_tokens: int
    old_int8_bytes: int
    old_bf16_bytes: int


class QFastCppState:
    ROLE_CODES = {"system": 0, "user": 1, "assistant": 2, "tool": 3}

    def __init__(
        self,
        lib,
        *,
        model_id: str,
        qfast_path: Path,
        max_seq: int,
        vocab_rows: int,
        kv_cache_dtype_code: int,
    ):
        self.lib = lib
        self.model_id = model_id
        self.tokenizer_hash = ""
        self.pack_hash = _file_fingerprint(qfast_path)
        self.kv_cache_dtype_code = int(kv_cache_dtype_code)
        self.handle = lib.qfast_runtime_create()
        if not self.handle:
            raise RuntimeError("create C++ qfast runtime state failed")
        code = lib.qfast_runtime_load(
            self.handle,
            str(qfast_path).encode("utf-8"),
            self.model_id.encode("utf-8"),
            self.tokenizer_hash.encode("utf-8"),
            self.pack_hash.encode("utf-8"),
            int(max_seq),
            int(vocab_rows),
            self.kv_cache_dtype_code,
        )
        if code != 0:
            lib.qfast_runtime_destroy(self.handle)
            self.handle = None
            raise RuntimeError(f"load C++ qfast runtime state failed: {code}")

    def close(self) -> None:
        if self.handle:
            self.lib.qfast_runtime_destroy(self.handle)
            self.handle = None

    def reset_session(self, conversation_id: str = "") -> None:
        code = self.lib.qfast_runtime_reset_session(self.handle, conversation_id.encode("utf-8"))
        if code != 0:
            raise RuntimeError(f"reset C++ session state failed: {code}")

    def append_message(self, role: str, token_ids: list[int] | tuple[int, ...], text: str = "", message_id: str = "") -> None:
        ids = [int(x) for x in token_ids]
        arr = (ctypes.c_int * len(ids))(*ids) if ids else None
        code = self.lib.qfast_runtime_append_message(
            self.handle,
            message_id.encode("utf-8"),
            self.ROLE_CODES.get(role, 1),
            text.encode("utf-8"),
            arr,
            len(ids),
        )
        if code != 0:
            raise RuntimeError(f"append C++ message state failed: {code}")

    def restore_from_tokens(self, token_ids: list[int] | tuple[int, ...]) -> None:
        ids = [int(x) for x in token_ids]
        arr = (ctypes.c_int * len(ids))(*ids) if ids else None
        code = self.lib.qfast_runtime_restore_from_tokens(self.handle, arr, len(ids))
        if code != 0:
            raise RuntimeError(f"restore C++ token state failed: {code}")

    def register_prompt_cache(self, prefix_token_ids: list[int] | tuple[int, ...], *, has_gpu_state: bool = False) -> None:
        ids = [int(x) for x in prefix_token_ids]
        if not ids:
            raise ValueError("empty prompt cache prefix")
        arr = (ctypes.c_int * len(ids))(*ids)
        code = self.lib.qfast_runtime_register_prompt_cache_with_meta(
            self.handle,
            arr,
            len(ids),
            self.model_id.encode("utf-8"),
            self.tokenizer_hash.encode("utf-8"),
            self.pack_hash.encode("utf-8"),
            self.kv_cache_dtype_code,
            1 if has_gpu_state else 0,
        )
        if code != 0:
            raise RuntimeError(f"register C++ prompt cache failed: {code}")

    def plan_context_reuse(self, token_ids: list[int] | tuple[int, ...]) -> QFastContextReusePlan:
        ids = [int(x) for x in token_ids]
        arr = (ctypes.c_int * len(ids))(*ids) if ids else None
        hit = ctypes.c_int(0)
        reused = ctypes.c_int(0)
        code = self.lib.qfast_runtime_plan_context_reuse(
            self.handle,
            arr,
            len(ids),
            ctypes.byref(hit),
            ctypes.byref(reused),
        )
        if code != 0:
            raise RuntimeError(f"plan C++ context reuse failed: {code}")
        reused_count = int(reused.value)
        return QFastContextReusePlan(bool(hit.value), reused_count, ids[reused_count:])

    @property
    def seq_len(self) -> int:
        return int(self.lib.qfast_runtime_session_seq_len(self.handle))

    @property
    def kv_cache_seq_len(self) -> int:
        return int(self.lib.qfast_runtime_kv_cache_seq_len(self.handle))

    @property
    def kv_cache_valid(self) -> bool:
        return bool(self.lib.qfast_runtime_kv_cache_valid(self.handle))


@dataclass(slots=True)
class LinearLayerResident:
    qkv: int
    qkv_z_interleaved: int
    a_proj: int
    b_proj: int
    z_proj: int
    attn_out: int
    gate: int
    up: int
    down: int
    input_norm: int
    post_norm: int
    conv_weight: int
    a_log: int
    dt_bias: int
    linear_norm: int
    conv_state: int
    recurrent_state: int
    mlp_weight_dtype: int


@dataclass(slots=True)
class FullLayerResident:
    q: int
    k: int
    v: int
    o: int
    gate: int
    up: int
    down: int
    input_norm: int
    post_norm: int
    q_norm: int
    k_norm: int
    cache_keys: int
    cache_values: int
    seq: ctypes.c_int
    mlp_weight_dtype: int


@dataclass(slots=True)
class QFastChatTurn:
    role: str
    token_ids: list[int]
    text: str


@dataclass(slots=True)
class QFastSamplerConfig:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.08
    seed: int | None = None


class QFastRuntime:
    def __init__(
        self,
        qfast_path: str | Path = ROOT / "qfast" / "qwen35_4b.qfast",
        model_dir: str | Path | None = None,
        qpack_path: str | Path | None = None,
        *,
        max_seq: int = 128,
        layers: int = NUM_LAYERS,
        logits_blocks: int | None = None,
        kv_cache_dtype: str = "bf16",
        bf16_mlp_layers: set[int] | list[int] | tuple[int, ...] | None = None,
        int4_logits_fused: bool = True,
    ):
        self.qfast_path = Path(qfast_path)
        self.max_seq = int(max_seq)
        self.layers = int(layers)
        self.prefill_chunk = 64
        if kv_cache_dtype not in KV_CACHE_DTYPE_CODE:
            raise ValueError(f"unsupported kv_cache_dtype: {kv_cache_dtype}")
        self.kv_cache_dtype = kv_cache_dtype
        self._kv_cache_bytes_per_value = KV_CACHE_DTYPE_BYTES[kv_cache_dtype]
        self._kv_cache_dtype_code = KV_CACHE_DTYPE_CODE[kv_cache_dtype]
        self.bf16_mlp_layers = set() if bf16_mlp_layers is None else {int(x) for x in bf16_mlp_layers}
        self.lib = _load_lib()
        self.qfast = QFastFile(self.qfast_path)
        self.model_id = str(self.qfast.header.get("model", {}).get("name", self.qfast_path.stem))
        self.vocab_rows = int(self.qfast.header.get("model", {}).get("vocab_size", VOCAB_SIZE))
        self.cpp_state = QFastCppState(
            self.lib,
            model_id=self.model_id,
            qfast_path=self.qfast_path,
            max_seq=self.max_seq,
            vocab_rows=self.vocab_rows,
            kv_cache_dtype_code=self._kv_cache_dtype_code,
        )
        self._ptrs: list[int] = []
        self._resident: list[LinearLayerResident | FullLayerResident] = []
        self._scratch: dict[str, int] = {}
        self._hidden_a = 0
        self._hidden_b = 0
        self._prefill_a = 0
        self._prefill_b = 0
        self._prefill_norm = 0
        self._prefill_partial = 0
        self._prefill_mixed = 0
        self._prefill_la_a = 0
        self._prefill_la_b = 0
        self._prefill_z = 0
        self._prefill_conv_out = 0
        self._prefill_core = 0
        self._prefill_attn_out = 0
        self._prefill_residual = 0
        self._prefill_post = 0
        self._prefill_q_raw = 0
        self._prefill_k_raw = 0
        self._prefill_v_raw = 0
        self._prefill_gated = 0
        self._prefill_scores = 0
        self._split_stats = 0
        self._split_partial = 0
        self._prefill_mid = 0
        self._prefill_mlp = 0
        self._embed = 0
        self._embed_weight_dtype = "bf16"
        self._final_norm = 0
        self._logit_full_values = 0
        self._logit_tile_indices = 0
        self._logit_block_values = 0
        self._logit_block_indices = 0
        self._logit_best_value = 0
        self._logit_best_index = 0
        self._logit_topk_values = 0
        self._logit_topk_indices = 0
        self._logits_blocks = _profile_logits_blocks() if logits_blocks is None else int(logits_blocks)
        self._int4_logits_fused = bool(int4_logits_fused)
        self._qkv_z_decode_mode = _qkv_z_decode_mode()
        self._dispatch_arrays: dict[str, object] = {}
        self._argmax_graph_cache: dict[int, int] = {}
        self.kv_block_table = KVBlockTable()
        self._last_kv_write_path = "unknown"
        self._selected_old_kv_scratch_layers: dict[int, SelectedOldKVScratchLayer] = {}
        self._selected_old_kv_recent_tokens = 0
        self._selected_old_kv_scratch_hits = 0
        self._load_resident()
        self._alloc_scratch()
        self._build_dispatch_arrays()

    def close(self) -> None:
        self.cpp_state.close()
        for handle in self._argmax_graph_cache.values():
            if handle:
                self.lib.qfast_destroy_argmax_bf16_graph(handle)
        self._argmax_graph_cache.clear()
        for ptr in reversed(self._ptrs):
            if ptr:
                self.lib.qfast_cuda_free(ptr)
        self._ptrs.clear()

    def decode_strategy_snapshot(self, *, use_graph: bool = False, batch: int = 1, q_len: int = 1) -> dict[str, object]:
        kv_len = 0
        for item in self._resident:
            if isinstance(item, FullLayerResident):
                kv_len = max(kv_len, int(item.seq.value))
        return build_decode_strategy(
            phase="decode",
            use_graph=use_graph,
            batch=batch,
            q_len=q_len,
            kv_len=kv_len,
            kv_cache_dtype=self.kv_cache_dtype,
        ).to_dict()

    def _sync_full_seq_from_dispatch(self) -> None:
        full_seq = self._dispatch_arrays.get("full_seq")
        if full_seq is None:
            return
        for layer, item in enumerate(self._resident):
            if isinstance(item, FullLayerResident):
                item.seq.value = int(full_seq[layer])

    def full_kv_seq_by_layer(self, *, include_dispatch: bool = True) -> dict[int, int]:
        full_seq = self._dispatch_arrays.get("full_seq")
        rows: dict[int, int] = {}
        for layer, item in enumerate(self._resident):
            if not isinstance(item, FullLayerResident):
                continue
            value = int(item.seq.value)
            if include_dispatch and full_seq is not None:
                value = max(value, int(full_seq[layer]))
            rows[int(layer)] = value
        return rows

    def record_kv_block_write_from_seq_delta(
        self,
        *,
        before: dict[int, int],
        logical_start: int,
        logical_end: int,
        write_path: str,
    ) -> None:
        if write_path == "windowed_decode":
            window = int(os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW", "0") or "0")
            before = {layer: min(int(value), window) for layer, value in before.items()} if window > 0 else before
            after = self.full_kv_seq_by_layer(include_dispatch=False)
        elif write_path == "fallback_decode":
            after = self.full_kv_seq_by_layer(include_dispatch=False)
        else:
            after = self.full_kv_seq_by_layer(include_dispatch=True)
        self.kv_block_table.record_seq_deltas(
            before=before,
            after=after,
            logical_start=int(logical_start),
            logical_end=int(logical_end),
            write_path=write_path,
        )

    def _validate_decode_dispatch_arrays(self) -> None:
        a = self._dispatch_arrays
        common = ("input_norm", "post_norm", "gate", "up", "down")
        linear = (
            "linear_qkv_decode",
            "linear_a",
            "linear_b",
            "linear_z",
            "linear_attn_out",
            "linear_conv_weight",
            "linear_a_log",
            "linear_dt_bias",
            "linear_norm",
            "linear_conv_state",
            "linear_recurrent_state",
        )
        full = ("full_q", "full_k", "full_v", "full_o", "full_q_norm", "full_k_norm", "full_cache_keys", "full_cache_values")
        for layer in range(self.layers):
            layer_type = int(a["layer_types"][layer])
            names = common + (linear if layer_type == 0 else full)
            missing = [name for name in names if int(a[name][layer] or 0) == 0]
            if missing:
                kind = "linear_attention" if layer_type == 0 else "full_attention"
                raise RuntimeError(
                    f"qfast decode dispatch missing pointers: layer={layer} "
                    f"layer_type={kind} missing={','.join(missing)}"
                )
        scratch_missing = [name for name, ptr in self._scratch.items() if int(ptr or 0) == 0]
        if scratch_missing or not self._hidden_a or not self._hidden_b:
            raise RuntimeError(
                "qfast decode dispatch missing scratch pointers: "
                f"hidden_a={int(self._hidden_a or 0)} hidden_b={int(self._hidden_b or 0)} "
                f"scratch={','.join(scratch_missing)}"
            )

    def _format_decoder_dispatch_error(self, code: int) -> str:
        message = f"qfast decoder dispatch failed: {code}"
        if code >= 1000:
            candidates: list[str] = []
            for layer in range(self.layers):
                inner = code - 1000 - layer * 10
                if inner > 0:
                    kind = "linear_attention" if int(self._dispatch_arrays["layer_types"][layer]) == 0 else "full_attention"
                    candidates.append(f"layer={layer}:{kind}:inner={inner}")
            if candidates:
                message += " candidates=[" + "; ".join(candidates[-4:]) + "]"
        try:
            message += f" strategy={self.decode_strategy_snapshot()}"
        except Exception:
            pass
        return message

    def prefill_profile_enable(self, enabled: bool = True) -> None:
        code = self.lib.qfast_prefill_profile_enable(1 if enabled else 0)
        if code != 0:
            raise RuntimeError(f"qfast prefill profile enable failed: {code}")

    def prefill_profile_reset(self) -> None:
        code = self.lib.qfast_prefill_profile_reset()
        if code != 0:
            raise RuntimeError(f"qfast prefill profile reset failed: {code}")

    def prefill_profile_set_chunk(self, chunk_index: int, seq_start: int, tokens: int) -> None:
        code = self.lib.qfast_prefill_profile_set_chunk(int(chunk_index), int(seq_start), int(tokens))
        if code != 0:
            raise RuntimeError(f"qfast prefill profile set chunk failed: {code}")

    def prefill_profile_records(self) -> list[dict[str, int | float]]:
        count = int(self.lib.qfast_prefill_profile_record_count())
        if count <= 0:
            return []
        arr = (QFastPrefillProfileRecord * count)()
        copied = int(self.lib.qfast_prefill_profile_copy_records(arr, count))
        if copied < 0:
            raise RuntimeError(f"qfast prefill profile copy failed: {copied}")
        return [
            {
                "chunk_index": int(arr[i].chunk_index),
                "layer": int(arr[i].layer),
                "layer_type": int(arr[i].layer_type),
                "op": int(arr[i].op),
                "tokens": int(arr[i].tokens),
                "seq_start": int(arr[i].seq_start),
                "seq_end": int(arr[i].seq_end),
                "ms": float(arr[i].ms),
            }
            for i in range(copied)
        ]

    def splitseq_hit_count(self) -> int:
        return int(self.lib.qfast_full_attention_splitseq_hit_count())

    def splitseq_reset_hit_count(self) -> None:
        code = self.lib.qfast_full_attention_splitseq_reset_hit_count()
        if code != 0:
            raise RuntimeError(f"qfast splitseq hit count reset failed: {code}")

    def selected_old_kv_scratch_snapshot(self) -> dict[str, object]:
        layers = []
        for plan in self._selected_old_kv_scratch_layers.values():
            layers.append(
                {
                    "layer": plan.layer,
                    "old_tokens": plan.old_tokens,
                    "max_scratch_tokens": plan.max_scratch_tokens,
                    "old_int8_bytes": plan.old_int8_bytes,
                    "old_bf16_bytes": plan.old_bf16_bytes,
                    "old_int8_ratio_vs_bf16": (
                        float(plan.old_int8_bytes / plan.old_bf16_bytes) if plan.old_bf16_bytes else None
                    ),
                }
            )
        return {
            "enabled": bool(self._selected_old_kv_scratch_layers),
            "env_enabled": os.environ.get("QFAST_SELECTED_OLD_KV_SCRATCH") == "1",
            "recent_tokens": int(self._selected_old_kv_recent_tokens),
            "scratch_hits": int(self._selected_old_kv_scratch_hits),
            "layers": layers,
            "old_int8_bytes": int(sum(item["old_int8_bytes"] for item in layers)),
            "old_bf16_bytes": int(sum(item["old_bf16_bytes"] for item in layers)),
        }

    def configure_selected_old_kv_scratch(self, entries_by_layer: dict[int, list[object]], *, recent_tokens: int, max_new_tokens: int) -> None:
        from qfast.runtime.old_kv_int8 import pack_int8_symmetric
        from qfast.runtime.real_kv_dump import dump_full_attn_cache_entry

        self._selected_old_kv_scratch_layers.clear()
        self._selected_old_kv_recent_tokens = int(recent_tokens)
        self._selected_old_kv_scratch_hits = 0
        flat = FULL_NUM_HEADS * FULL_HEAD_DIM
        dtype_bytes = self._kv_cache_bytes_per_value
        for raw_layer, entries in entries_by_layer.items():
            layer = int(raw_layer)
            valid_entries = [entry for entry in entries if getattr(entry, "valid", False)]
            if not valid_entries:
                continue
            keys = []
            values = []
            for entry in valid_entries:
                dump = dump_full_attn_cache_entry(self, entry)
                keys.append(dump.cache_keys)
                values.append(dump.cache_values)
            if not keys:
                continue
            old_k = np.concatenate(keys, axis=0).astype(np.float32, copy=False)
            old_v = np.concatenate(values, axis=0).astype(np.float32, copy=False)
            k_pack = pack_int8_symmetric(old_k)
            v_pack = pack_int8_symmetric(old_v)
            old_tokens = int(old_k.shape[0])
            max_scratch_tokens = int(old_tokens + max(1, recent_tokens) + max(1, max_new_tokens) + 8)
            scratch_bytes = max_scratch_tokens * flat * dtype_bytes
            old_bf16_bytes = int(2 * old_k.size * dtype_bytes)
            old_int8_bytes = int(k_pack.bytes + v_pack.bytes)
            plan = SelectedOldKVScratchLayer(
                layer=layer,
                old_k_values=self._keep(_copy_numpy_array(self.lib, np.asarray(k_pack.values, dtype=np.int8))),
                old_v_values=self._keep(_copy_numpy_array(self.lib, np.asarray(v_pack.values, dtype=np.int8))),
                old_k_scales=self._keep(_copy_numpy_array(self.lib, np.asarray(k_pack.scales, dtype=np.float32))),
                old_v_scales=self._keep(_copy_numpy_array(self.lib, np.asarray(v_pack.scales, dtype=np.float32))),
                scratch_keys=self._keep(_malloc_zero(self.lib, scratch_bytes)),
                scratch_values=self._keep(_malloc_zero(self.lib, scratch_bytes)),
                old_tokens=old_tokens,
                max_scratch_tokens=max_scratch_tokens,
                old_int8_bytes=old_int8_bytes,
                old_bf16_bytes=old_bf16_bytes,
            )
            self._selected_old_kv_scratch_layers[layer] = plan

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _keep(self, ptr: int) -> int:
        self._ptrs.append(ptr)
        return ptr

    def _read_qfast_required(self, name: str) -> bytes:
        if name not in self.qfast._by_name:
            raise RuntimeError(
                f"qfast pack is missing required tensor {name}; "
                "repack a standalone qfast file with qfast/pack/pack_qwen35_int4.py"
            )
        return self.qfast.read_tensor_bytes(name)

    def _read_qkv_z_interleaved_v2(self, prefix: str, qkv_payload: bytes, z_payload: bytes) -> bytes:
        name = f"{prefix}.in_proj_qkv_z.interleaved_v2.weight"
        qkv_rows = LINEAR_CHANNELS
        z_rows = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM
        cols = HIDDEN_SIZE
        expected_size = (
            math.ceil(cols / 64)
            * max(math.ceil(qkv_rows / 8), math.ceil(z_rows / 8))
            * QKV_Z_INTERLEAVED_SLOT_BYTES
        )
        if name in self.qfast._by_name:
            item = self.qfast.meta(name)
            if item.layout != QKV_Z_INTERLEAVED_LAYOUT:
                raise RuntimeError(f"{name}: expected layout {QKV_Z_INTERLEAVED_LAYOUT}, got {item.layout}")
            if item.payload_size != expected_size:
                raise RuntimeError(
                    f"{name}: expected {expected_size} bytes for qkv/z interleaved v2, got {item.payload_size}"
                )
            payload = self.qfast.read_tensor_bytes(name)
            if len(payload) != expected_size:
                raise RuntimeError(f"{name}: expected to read {expected_size} bytes, got {len(payload)}")
            return payload
        return interleave_qkv_z_tile8x64(
            qkv_payload,
            z_payload,
            qkv_rows=qkv_rows,
            z_rows=z_rows,
            cols=cols,
        )

    def _load_resident(self) -> None:
        for layer in range(self.layers):
            base = f"model.language_model.layers.{layer}"
            mp = f"{base}.mlp"
            mlp_weight_dtype = 1 if layer in self.bf16_mlp_layers else 0
            gate = self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(f"{mp}.gate_proj.weight")))
            up = self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(f"{mp}.up_proj.weight")))
            down = self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(f"{mp}.down_proj.weight")))
            input_norm = self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{base}.input_layernorm.weight"))
            post_norm = self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{base}.post_attention_layernorm.weight"))
            if LAYER_TYPES[layer] == "linear_attention":
                lp = f"{base}.linear_attn"
                qkv_payload = self.qfast.read_tensor_bytes(f"{lp}.in_proj_qkv.weight")
                z_payload = self.qfast.read_tensor_bytes(f"{lp}.in_proj_z.weight")
                qkv_z_interleaved = 0
                if self._qkv_z_decode_mode == "v2":
                    qkv_z_interleaved = self._keep(
                        _copy_bytes(self.lib, self._read_qkv_z_interleaved_v2(lp, qkv_payload, z_payload))
                    )
                item = LinearLayerResident(
                    qkv=self._keep(_copy_bytes(self.lib, qkv_payload)),
                    qkv_z_interleaved=qkv_z_interleaved,
                    a_proj=self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(f"{lp}.in_proj_a.weight"))),
                    b_proj=self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(f"{lp}.in_proj_b.weight"))),
                    z_proj=self._keep(_copy_bytes(self.lib, z_payload)),
                    attn_out=self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(f"{lp}.out_proj.weight"))),
                    gate=gate,
                    up=up,
                    down=down,
                    input_norm=input_norm,
                    post_norm=post_norm,
                    conv_weight=self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{lp}.conv1d.weight")),
                    a_log=self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{lp}.A_log")),
                    dt_bias=self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{lp}.dt_bias")),
                    linear_norm=self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{lp}.norm.weight")),
                    conv_state=self._keep(_malloc_zero(self.lib, LINEAR_CHANNELS * LINEAR_CONV_KERNEL * 4)),
                    recurrent_state=self._keep(_malloc_zero(self.lib, LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM * 4)),
                    mlp_weight_dtype=mlp_weight_dtype,
                )
            else:
                ap = f"{base}.self_attn"
                flat = FULL_NUM_HEADS * FULL_HEAD_DIM
                item = FullLayerResident(
                    q=self._keep(_copy_bytes(self.lib, self._read_qfast_required(f"{ap}.q_proj.weight"))),
                    k=self._keep(_copy_bytes(self.lib, self._read_qfast_required(f"{ap}.k_proj.weight"))),
                    v=self._keep(_copy_bytes(self.lib, self._read_qfast_required(f"{ap}.v_proj.weight"))),
                    o=self._keep(_copy_bytes(self.lib, self._read_qfast_required(f"{ap}.o_proj.weight"))),
                    gate=gate,
                    up=up,
                    down=down,
                    input_norm=input_norm,
                    post_norm=post_norm,
                    q_norm=self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{ap}.q_norm.weight")),
                    k_norm=self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, f"{ap}.k_norm.weight")),
                    cache_keys=self._keep(_malloc_zero(self.lib, self.max_seq * flat * self._kv_cache_bytes_per_value)),
                    cache_values=self._keep(_malloc_zero(self.lib, self.max_seq * flat * self._kv_cache_bytes_per_value)),
                    seq=ctypes.c_int(0),
                    mlp_weight_dtype=mlp_weight_dtype,
                )
            self._resident.append(item)

    def _alloc_scratch(self) -> None:
        flat = FULL_NUM_HEADS * FULL_HEAD_DIM
        kv_flat = FULL_NUM_KV_HEADS * FULL_HEAD_DIM
        sizes = {
            "norm": HIDDEN_SIZE,
            "partial": 8,
            "mixed": LINEAR_CHANNELS,
            "a": LINEAR_VALUE_HEADS,
            "b": LINEAR_VALUE_HEADS,
            "z": LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
            "conv_out": LINEAR_CHANNELS,
            "core": LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM,
            "attn_out": HIDDEN_SIZE,
            "residual": HIDDEN_SIZE,
            "post": HIDDEN_SIZE,
            "gate": INTERMEDIATE_SIZE,
            "up": INTERMEDIATE_SIZE,
            "mid": INTERMEDIATE_SIZE,
            "mlp": HIDDEN_SIZE,
            "q_raw": flat * 2,
            "k_raw": kv_flat,
            "v_raw": kv_flat,
            "query": flat,
            "q_gate": flat,
            "gated": flat,
        }
        self._scratch = {name: self._keep(_malloc_zero(self.lib, count * 4)) for name, count in sizes.items()}
        self._hidden_a = self._keep(_malloc_zero(self.lib, HIDDEN_SIZE * 4))
        self._hidden_b = self._keep(_malloc_zero(self.lib, HIDDEN_SIZE * 4))
        self._prefill_a = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._prefill_b = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._prefill_norm = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._prefill_partial = self._keep(_malloc_zero(self.lib, self.prefill_chunk * 8 * 4))
        self._prefill_mixed = self._keep(_malloc_zero(self.lib, self.prefill_chunk * LINEAR_CHANNELS * 4))
        self._prefill_la_a = self._keep(_malloc_zero(self.lib, self.prefill_chunk * LINEAR_VALUE_HEADS * 4))
        self._prefill_la_b = self._keep(_malloc_zero(self.lib, self.prefill_chunk * LINEAR_VALUE_HEADS * 4))
        self._prefill_z = self._keep(_malloc_zero(self.lib, self.prefill_chunk * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM * 4))
        self._prefill_conv_out = self._keep(_malloc_zero(self.lib, self.prefill_chunk * LINEAR_CHANNELS * 4))
        self._prefill_core = self._keep(_malloc_zero(self.lib, self.prefill_chunk * LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM * 4))
        self._prefill_attn_out = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._prefill_residual = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._prefill_post = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._prefill_q_raw = self._keep(_malloc_zero(self.lib, self.prefill_chunk * flat * 2 * 4))
        self._prefill_k_raw = self._keep(_malloc_zero(self.lib, self.prefill_chunk * kv_flat * 4))
        self._prefill_v_raw = self._keep(_malloc_zero(self.lib, self.prefill_chunk * kv_flat * 4))
        self._prefill_gated = self._keep(_malloc_zero(self.lib, self.prefill_chunk * flat * 4))
        self._prefill_scores = self._keep(_malloc_zero(self.lib, self.prefill_chunk * FULL_NUM_HEADS * self.max_seq * 4))
        tile = max(1, int(splitseq_tile()))
        split_tiles = (self.max_seq + tile - 1) // tile
        self._split_stats = self._keep(_malloc_zero(self.lib, 2 * FULL_NUM_HEADS * split_tiles * 4))
        self._split_partial = self._keep(_malloc_zero(self.lib, split_tiles * flat * 4))
        self._prefill_mid = self._keep(_malloc_zero(self.lib, self.prefill_chunk * INTERMEDIATE_SIZE * 4))
        self._prefill_mlp = self._keep(_malloc_zero(self.lib, self.prefill_chunk * HIDDEN_SIZE * 4))
        self._final_norm = self._keep(_copy_qfast_tensor_as_floats(self.lib, self.qfast, "model.language_model.norm.weight"))
        embed_name = "model.language_model.embed_tokens.weight"
        qfast_embed = self.qfast.meta(embed_name)
        if qfast_embed.layout == "INT4_TILE8X64_V1" and qfast_embed.shape == [VOCAB_SIZE, HIDDEN_SIZE]:
            self._embed = self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(embed_name)))
            self._embed_weight_dtype = "int4_tile8x64"
        elif qfast_embed.dtype == "BF16" and qfast_embed.shape == [VOCAB_SIZE, HIDDEN_SIZE]:
            self._embed = self._keep(_copy_bytes(self.lib, self.qfast.read_tensor_bytes(embed_name)))
            self._embed_weight_dtype = "bf16"
        else:
            raise RuntimeError(f"unsupported embedding tensor layout: {qfast_embed.layout} dtype={qfast_embed.dtype}")
        self._logit_full_values = self._keep(_malloc_zero(self.lib, VOCAB_SIZE * 4))
        logit_tile_count = (VOCAB_SIZE + 7) // 8
        logit_block_capacity = max(self._logits_blocks, logit_tile_count)
        self._logit_tile_indices = self._keep(_malloc_zero(self.lib, logit_tile_count * 4))
        self._logit_block_values = self._keep(_malloc_zero(self.lib, logit_block_capacity * 4))
        self._logit_block_indices = self._keep(_malloc_zero(self.lib, logit_block_capacity * 4))
        self._logit_best_value = self._keep(_malloc_zero(self.lib, 4))
        self._logit_best_index = self._keep(_malloc_zero(self.lib, 4))
        self._logit_topk_values = self._keep(_malloc_zero(self.lib, 256 * 4))
        self._logit_topk_indices = self._keep(_malloc_zero(self.lib, 256 * 4))

    def _build_dispatch_arrays(self) -> None:
        n = self.layers
        ptr_array = ctypes.c_void_p * n
        int_array = ctypes.c_int * n
        layer_types = []
        input_norm = []
        post_norm = []
        gate = []
        up = []
        down = []
        linear_qkv = []
        linear_qkv_decode = []
        linear_a = []
        linear_b = []
        linear_z = []
        linear_attn_out = []
        linear_conv_weight = []
        linear_a_log = []
        linear_dt_bias = []
        linear_norm = []
        linear_conv_state = []
        linear_recurrent_state = []
        full_q = []
        full_k = []
        full_v = []
        full_o = []
        full_q_norm = []
        full_k_norm = []
        full_cache_keys = []
        full_cache_values = []
        full_seq = []
        mlp_weight_dtype = []
        for layer, item in enumerate(self._resident):
            input_norm.append(item.input_norm)
            post_norm.append(item.post_norm)
            gate.append(item.gate)
            up.append(item.up)
            down.append(item.down)
            mlp_weight_dtype.append(item.mlp_weight_dtype)
            if isinstance(item, LinearLayerResident):
                layer_types.append(0)
                linear_qkv.append(item.qkv)
                linear_qkv_decode_ptr = item.qkv
                if self._qkv_z_decode_mode == "v2":
                    if not item.qkv_z_interleaved:
                        raise RuntimeError(
                            f"layer {layer}: QFAST_QKVZ_GROUPED_DECODE=v2 requires "
                            "linear_qkv_decode interleaved payload"
                        )
                    linear_qkv_decode_ptr = item.qkv_z_interleaved
                linear_qkv_decode.append(linear_qkv_decode_ptr)
                linear_a.append(item.a_proj)
                linear_b.append(item.b_proj)
                linear_z.append(item.z_proj)
                linear_attn_out.append(item.attn_out)
                linear_conv_weight.append(item.conv_weight)
                linear_a_log.append(item.a_log)
                linear_dt_bias.append(item.dt_bias)
                linear_norm.append(item.linear_norm)
                linear_conv_state.append(item.conv_state)
                linear_recurrent_state.append(item.recurrent_state)
                full_q.append(0)
                full_k.append(0)
                full_v.append(0)
                full_o.append(0)
                full_q_norm.append(0)
                full_k_norm.append(0)
                full_cache_keys.append(0)
                full_cache_values.append(0)
                full_seq.append(0)
            else:
                layer_types.append(1)
                linear_qkv.append(0)
                linear_qkv_decode.append(0)
                linear_a.append(0)
                linear_b.append(0)
                linear_z.append(0)
                linear_attn_out.append(0)
                linear_conv_weight.append(0)
                linear_a_log.append(0)
                linear_dt_bias.append(0)
                linear_norm.append(0)
                linear_conv_state.append(0)
                linear_recurrent_state.append(0)
                full_q.append(item.q)
                full_k.append(item.k)
                full_v.append(item.v)
                full_o.append(item.o)
                full_q_norm.append(item.q_norm)
                full_k_norm.append(item.k_norm)
                full_cache_keys.append(item.cache_keys)
                full_cache_values.append(item.cache_values)
                full_seq.append(item.seq.value)
        self._dispatch_arrays = {
            "layer_types": int_array(*layer_types),
            "input_norm": ptr_array(*input_norm),
            "post_norm": ptr_array(*post_norm),
            "gate": ptr_array(*gate),
            "up": ptr_array(*up),
            "down": ptr_array(*down),
            "linear_qkv": ptr_array(*linear_qkv),
            "linear_qkv_decode": ptr_array(*linear_qkv_decode),
            "linear_a": ptr_array(*linear_a),
            "linear_b": ptr_array(*linear_b),
            "linear_z": ptr_array(*linear_z),
            "linear_attn_out": ptr_array(*linear_attn_out),
            "linear_conv_weight": ptr_array(*linear_conv_weight),
            "linear_a_log": ptr_array(*linear_a_log),
            "linear_dt_bias": ptr_array(*linear_dt_bias),
            "linear_norm": ptr_array(*linear_norm),
            "linear_conv_state": ptr_array(*linear_conv_state),
            "linear_recurrent_state": ptr_array(*linear_recurrent_state),
            "full_q": ptr_array(*full_q),
            "full_k": ptr_array(*full_k),
            "full_v": ptr_array(*full_v),
            "full_o": ptr_array(*full_o),
            "full_q_norm": ptr_array(*full_q_norm),
            "full_k_norm": ptr_array(*full_k_norm),
            "full_cache_keys": ptr_array(*full_cache_keys),
            "full_cache_values": ptr_array(*full_cache_values),
            "full_seq": int_array(*full_seq),
            "mlp_weight_dtype": int_array(*mlp_weight_dtype),
        }

    def copy_hidden_to_device(self, hidden: list[float]) -> int:
        if len(hidden) != HIDDEN_SIZE:
            raise ValueError(f"hidden size mismatch: {len(hidden)}")
        arr = (ctypes.c_float * HIDDEN_SIZE)(*(float(v) for v in hidden))
        code = self.lib.qfast_cuda_copy_host_to_device(self._hidden_a, arr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy hidden failed: {code}")
        return self._hidden_a

    def copy_hidden_to_host(self, ptr: int) -> list[float]:
        arr = (ctypes.c_float * HIDDEN_SIZE)()
        code = self.lib.qfast_cuda_copy_device_to_host(arr, ptr, HIDDEN_SIZE * 4)
        if code != 0:
            raise RuntimeError(f"copy hidden out failed: {code}")
        return [float(arr[i]) for i in range(HIDDEN_SIZE)]

    def reset_sequence_state(self) -> None:
        self.kv_block_table.clear()
        self._last_kv_write_path = "reset"
        flat = FULL_NUM_HEADS * FULL_HEAD_DIM
        for layer, item in enumerate(self._resident):
            if isinstance(item, LinearLayerResident):
                code = self.lib.qfast_cuda_memset_zero(item.conv_state, LINEAR_CHANNELS * LINEAR_CONV_KERNEL * 4)
                if code != 0:
                    raise RuntimeError(f"reset linear conv state failed: {code}")
                code = self.lib.qfast_cuda_memset_zero(
                    item.recurrent_state,
                    LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM * 4,
                )
                if code != 0:
                    raise RuntimeError(f"reset linear recurrent state failed: {code}")
            else:
                item.seq.value = 0
                self._dispatch_arrays["full_seq"][layer] = 0
                cache_bytes = self.max_seq * flat * self._kv_cache_bytes_per_value
                code = self.lib.qfast_cuda_memset_zero(item.cache_keys, cache_bytes)
                if code != 0:
                    raise RuntimeError(f"reset full key cache failed: {code}")
                code = self.lib.qfast_cuda_memset_zero(item.cache_values, cache_bytes)
                if code != 0:
                    raise RuntimeError(f"reset full value cache failed: {code}")

    def run_layers(self, hidden: list[float], *, layers: int | None = None) -> list[float]:
        current = self.copy_hidden_to_device(hidden)
        current = self.run_layers_from_device(current, layers=layers)
        return self.copy_hidden_to_host(current)

    def run_layers_from_device(self, current: int, *, layers: int | None = None) -> int:
        disable_dispatch = os.environ.get("QFAST_DECODE_DISABLE_DISPATCH", "")
        dispatch_max_kv_len = int(os.environ.get("QFAST_DECODE_DISPATCH_MAX_KV_LEN", "0") or "0")
        if dispatch_max_kv_len > 0 and self._current_full_kv_len() >= dispatch_max_kv_len:
            disable_dispatch = "1"
        if (
            not disable_dispatch
            and current == self._hidden_a
            and (layers is None or int(layers) == self.layers)
        ):
            self._last_kv_write_path = "normal_dispatch_decode"
            self._run_layers_dispatch()
            return self._hidden_a if self.layers % 2 == 0 else self._hidden_b
        scratch_out = self._hidden_b
        if current == scratch_out:
            scratch_out = self._hidden_a
        window = int(os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW", "0") or "0")
        self._last_kv_write_path = "windowed_decode" if window > 0 else "fallback_decode"
        limit = self.layers if layers is None else int(layers)
        for layer in range(limit):
            item = self._resident[layer]
            if isinstance(item, LinearLayerResident):
                self._run_linear_layer(item, current, scratch_out)
            else:
                self._run_full_layer(item, current, scratch_out)
            current, scratch_out = scratch_out, current
        return current

    def _current_full_kv_len(self) -> int:
        kv_len = 0
        for item in self._resident:
            if isinstance(item, FullLayerResident):
                kv_len = max(kv_len, int(item.seq.value))
        full_seq = self._dispatch_arrays.get("full_seq")
        if full_seq is not None:
            for layer, item in enumerate(self._resident):
                if isinstance(item, FullLayerResident):
                    kv_len = max(kv_len, int(full_seq[layer]))
        return kv_len

    def _run_layers_dispatch(self) -> None:
        self._validate_decode_dispatch_arrays()
        a = self._dispatch_arrays
        s = self._scratch
        code = self.lib.qfast_decoder_layers_f32(
            self.layers,
            a["layer_types"],
            a["input_norm"],
            a["post_norm"],
            a["gate"],
            a["up"],
            a["down"],
            a["linear_qkv_decode"],
            a["linear_a"],
            a["linear_b"],
            a["linear_z"],
            a["linear_attn_out"],
            a["linear_conv_weight"],
            a["linear_a_log"],
            a["linear_dt_bias"],
            a["linear_norm"],
            a["linear_conv_state"],
            a["linear_recurrent_state"],
            a["full_q"],
            a["full_k"],
            a["full_v"],
            a["full_o"],
            a["full_q_norm"],
            a["full_k_norm"],
            a["full_cache_keys"],
            a["full_cache_values"],
            a["full_seq"],
            a["mlp_weight_dtype"],
            self._hidden_a,
            self._hidden_b,
            s["norm"],
            s["partial"],
            s["mixed"],
            s["a"],
            s["b"],
            s["z"],
            s["conv_out"],
            s["core"],
            s["attn_out"],
            s["residual"],
            s["post"],
            s["gate"],
            s["up"],
            s["mid"],
            s["mlp"],
            s["q_raw"],
            s["k_raw"],
            s["v_raw"],
            s["query"],
            s["q_gate"],
            s["gated"],
            self._split_stats,
            self._split_partial,
            self.max_seq,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
            self._kv_cache_dtype_code,
        )
        if code != 0:
            self._sync_full_seq_from_dispatch()
            raise RuntimeError(self._format_decoder_dispatch_error(code))
        self._sync_full_seq_from_dispatch()

    def prefill_ids_bf16_to_current(self, token_ids: list[int] | tuple[int, ...]) -> int:
        if self._embed_weight_dtype != "bf16":
            raise RuntimeError("fast prefill currently supports bf16 embedding/head only")
        count = len(token_ids)
        if count <= 0:
            raise ValueError("empty token ids")
        ids = (ctypes.c_int * count)(*(int(x) for x in token_ids))
        a = self._dispatch_arrays
        s = self._scratch
        code = self.lib.qfast_prefill_ids_bf16_f32(
            count,
            ids,
            self._embed,
            VOCAB_SIZE,
            self.layers,
            a["layer_types"],
            a["input_norm"],
            a["post_norm"],
            a["gate"],
            a["up"],
            a["down"],
            a["linear_qkv"],
            a["linear_a"],
            a["linear_b"],
            a["linear_z"],
            a["linear_attn_out"],
            a["linear_conv_weight"],
            a["linear_a_log"],
            a["linear_dt_bias"],
            a["linear_norm"],
            a["linear_conv_state"],
            a["linear_recurrent_state"],
            a["full_q"],
            a["full_k"],
            a["full_v"],
            a["full_o"],
            a["full_q_norm"],
            a["full_k_norm"],
            a["full_cache_keys"],
            a["full_cache_values"],
            a["full_seq"],
            a["mlp_weight_dtype"],
            self._hidden_a,
            self._hidden_b,
            s["norm"],
            s["partial"],
            s["mixed"],
            s["a"],
            s["b"],
            s["z"],
            s["conv_out"],
            s["core"],
            s["attn_out"],
            s["residual"],
            s["post"],
            s["gate"],
            s["up"],
            s["mid"],
            s["mlp"],
            self._prefill_q_raw,
            self._prefill_k_raw,
            self._prefill_v_raw,
            s["query"],
            s["q_gate"],
            s["gated"],
            self.max_seq,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
            self._kv_cache_dtype_code,
        )
        if code != 0:
            raise RuntimeError(f"qfast fast prefill failed: {code}")
        for layer, item in enumerate(self._resident):
            if isinstance(item, FullLayerResident):
                item.seq.value = int(self._dispatch_arrays["full_seq"][layer])
        return self._hidden_a

    def prefill_linear_prefix_chunk_bf16_to_current(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        layers: int,
    ) -> int:
        if self._embed_weight_dtype != "bf16":
            raise RuntimeError("linear chunk prefill currently supports bf16 embedding only")
        count = len(token_ids)
        if count <= 0:
            raise ValueError("empty token ids")
        if count > self.prefill_chunk:
            raise ValueError(f"chunk too large: {count} > {self.prefill_chunk}")
        layer_count = int(layers)
        if layer_count <= 0 or layer_count > self.layers:
            raise ValueError(f"invalid layer count: {layers}")
        for layer in range(layer_count):
            if not isinstance(self._resident[layer], LinearLayerResident):
                raise RuntimeError(f"layer {layer} is not linear-attention; full-attention chunk path is not implemented yet")
            if self._resident[layer].mlp_weight_dtype != 0:
                raise RuntimeError(f"layer {layer} uses bf16 MLP; chunk linear path currently expects int4 MLP")
        ids = (ctypes.c_int * count)(*(int(x) for x in token_ids))
        a = self._dispatch_arrays
        code = self.lib.qfast_prefill_linear_prefix_chunk_bf16_f32(
            count,
            ids,
            self._embed,
            VOCAB_SIZE,
            layer_count,
            a["layer_types"],
            a["input_norm"],
            a["post_norm"],
            a["gate"],
            a["up"],
            a["down"],
            a["linear_qkv"],
            a["linear_a"],
            a["linear_b"],
            a["linear_z"],
            a["linear_attn_out"],
            a["linear_conv_weight"],
            a["linear_a_log"],
            a["linear_dt_bias"],
            a["linear_norm"],
            a["linear_conv_state"],
            a["linear_recurrent_state"],
            a["mlp_weight_dtype"],
            self._prefill_a,
            self._prefill_b,
            self._prefill_norm,
            self._prefill_partial,
            self._prefill_mixed,
            self._prefill_la_a,
            self._prefill_la_b,
            self._prefill_z,
            self._prefill_conv_out,
            self._prefill_core,
            self._prefill_attn_out,
            self._prefill_residual,
            self._prefill_post,
            self._prefill_mid,
            self._prefill_mlp,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            RMS_NORM_EPS,
        )
        if code != 0:
            raise RuntimeError(f"qfast linear prefix chunk prefill failed: {code}")
        return self._prefill_a

    def prefill_prefix_chunk_bf16_to_current(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        layers: int,
    ) -> int:
        if self._embed_weight_dtype != "bf16":
            raise RuntimeError("prefix chunk prefill currently supports bf16 embedding only")
        count = len(token_ids)
        if count <= 0:
            raise ValueError("empty token ids")
        if count > self.prefill_chunk:
            raise ValueError(f"chunk too large: {count} > {self.prefill_chunk}")
        layer_count = int(layers)
        if layer_count <= 0 or layer_count > self.layers:
            raise ValueError(f"invalid layer count: {layers}")
        for layer in range(layer_count):
            item = self._resident[layer]
            if isinstance(item, LinearLayerResident) and item.mlp_weight_dtype != 0:
                raise RuntimeError(f"layer {layer} uses bf16 MLP; chunk linear path currently expects int4 MLP")
        ids = (ctypes.c_int * count)(*(int(x) for x in token_ids))
        a = self._dispatch_arrays
        s = self._scratch
        code = self.lib.qfast_prefill_prefix_chunk_bf16_f32(
            count,
            ids,
            self._embed,
            VOCAB_SIZE,
            layer_count,
            a["layer_types"],
            a["input_norm"],
            a["post_norm"],
            a["gate"],
            a["up"],
            a["down"],
            a["linear_qkv"],
            a["linear_a"],
            a["linear_b"],
            a["linear_z"],
            a["linear_attn_out"],
            a["linear_conv_weight"],
            a["linear_a_log"],
            a["linear_dt_bias"],
            a["linear_norm"],
            a["linear_conv_state"],
            a["linear_recurrent_state"],
            a["full_q"],
            a["full_k"],
            a["full_v"],
            a["full_o"],
            a["full_q_norm"],
            a["full_k_norm"],
            a["full_cache_keys"],
            a["full_cache_values"],
            a["full_seq"],
            a["mlp_weight_dtype"],
            self._prefill_a,
            self._prefill_b,
            self._prefill_norm,
            self._prefill_partial,
            self._prefill_mixed,
            self._prefill_la_a,
            self._prefill_la_b,
            self._prefill_z,
            self._prefill_conv_out,
            self._prefill_core,
            self._prefill_attn_out,
            self._prefill_residual,
            self._prefill_post,
            self._prefill_mid,
            self._prefill_mlp,
            self._prefill_q_raw,
            self._prefill_k_raw,
            self._prefill_v_raw,
            s["query"],
            s["q_gate"],
            self._prefill_gated,
            s["gate"],
            s["up"],
            self._prefill_scores if os.environ.get("QFAST_PREFILL_CHUNK_QK") == "1" else 0,
            self.max_seq,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
            self._kv_cache_dtype_code,
        )
        if code != 0:
            raise RuntimeError(f"qfast prefix chunk prefill failed: {code}")
        for layer, item in enumerate(self._resident):
            if isinstance(item, FullLayerResident):
                item.seq.value = int(self._dispatch_arrays["full_seq"][layer])
        return self._prefill_a

    def prefill_prefix_chunks_bf16_to_current(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        layers: int | None = None,
        chunk_size: int | None = None,
    ) -> int:
        count = len(token_ids)
        if count <= 0:
            raise ValueError("empty token ids")
        layer_count = self.layers if layers is None else int(layers)
        chunk = self.prefill_chunk if chunk_size is None else int(chunk_size)
        if chunk <= 0 or chunk > self.prefill_chunk:
            raise ValueError(f"invalid chunk size: {chunk}")
        last_ptr = 0
        for start in range(0, count, chunk):
            part = token_ids[start : start + chunk]
            base = self.prefill_prefix_chunk_bf16_to_current(part, layers=layer_count)
            last_ptr = base + (len(part) - 1) * HIDDEN_SIZE * 4
        self._last_kv_write_path = "chunk_prefill"
        return last_ptr

    def generate_argmax_bf16_from_current(self, steps: int, *, use_graph: bool = False) -> list[int]:
        count = int(steps)
        if count <= 0:
            return []
        out = (ctypes.c_int * count)()
        a = self._dispatch_arrays
        s = self._scratch
        if self._embed_weight_dtype == "int4_tile8x64":
            if use_graph:
                raise RuntimeError("graph argmax currently supports bf16 head only")
            generate_fn = self.lib.qfast_generate_argmax_int4_tile8x64_f32
            logit_values = self._logit_full_values
            logit_indices = self._logit_tile_indices
            logits_blocks = (VOCAB_SIZE + 7) // 8
        elif self._embed_weight_dtype == "bf16":
            generate_fn = (
                self.lib.qfast_generate_argmax_bf16_graph_f32
                if use_graph
                else self.lib.qfast_generate_argmax_bf16_f32
            )
            logit_values = self._logit_block_values
            logit_indices = self._logit_block_indices
            logits_blocks = self._logits_blocks
        else:
            raise RuntimeError(f"fast argmax generate unsupported head dtype: {self._embed_weight_dtype}")
        if use_graph:
            handle = self._argmax_graph_cache.get(count, 0)
            if not handle:
                handle = int(
                    self.lib.qfast_create_argmax_bf16_graph_f32(
                        count,
                        out,
                        self._embed,
                        self._final_norm,
                        logit_values,
                        logit_indices,
                        self._logit_best_value,
                        self._logit_best_index,
                        VOCAB_SIZE,
                        self._logits_blocks,
                        self.layers,
                        a["layer_types"],
                        a["input_norm"],
                        a["post_norm"],
                        a["gate"],
                        a["up"],
                        a["down"],
                        a["linear_qkv_decode"],
                        a["linear_a"],
                        a["linear_b"],
                        a["linear_z"],
                        a["linear_attn_out"],
                        a["linear_conv_weight"],
                        a["linear_a_log"],
                        a["linear_dt_bias"],
                        a["linear_norm"],
                        a["linear_conv_state"],
                        a["linear_recurrent_state"],
                        a["full_q"],
                        a["full_k"],
                        a["full_v"],
                        a["full_o"],
                        a["full_q_norm"],
                        a["full_k_norm"],
                        a["full_cache_keys"],
                        a["full_cache_values"],
                        a["full_seq"],
                        a["mlp_weight_dtype"],
                        self._hidden_a,
                        self._hidden_b,
                        s["norm"],
                        s["partial"],
                        s["mixed"],
                        s["a"],
                        s["b"],
                        s["z"],
                        s["conv_out"],
                        s["core"],
                        s["attn_out"],
                        s["residual"],
                        s["post"],
                        s["gate"],
                        s["up"],
                        s["mid"],
                        s["mlp"],
                        s["q_raw"],
                        s["k_raw"],
                        s["v_raw"],
                        s["query"],
                        s["q_gate"],
                        s["gated"],
                        self._split_stats,
                        self._split_partial,
                        self.max_seq,
                        HIDDEN_SIZE,
                        INTERMEDIATE_SIZE,
                        LINEAR_CHANNELS,
                        LINEAR_VALUE_HEADS,
                        LINEAR_KEY_DIM,
                        LINEAR_VALUE_DIM,
                        LINEAR_CONV_KERNEL,
                        FULL_NUM_HEADS,
                        FULL_NUM_KV_HEADS,
                        FULL_HEAD_DIM,
                        RMS_NORM_EPS,
                        self._kv_cache_dtype_code,
                    )
                    or 0
                )
                if not handle:
                    raise RuntimeError("qfast graph argmax create failed")
                self._argmax_graph_cache[count] = handle
            code = self.lib.qfast_launch_argmax_bf16_graph_f32(handle, out, a["full_seq"])
            if code != 0:
                raise RuntimeError(f"qfast graph argmax launch failed: {code}")
            for layer, item in enumerate(self._resident):
                if isinstance(item, FullLayerResident):
                    item.seq.value = int(self._dispatch_arrays["full_seq"][layer])
            return [int(out[i]) for i in range(count)]
        code = generate_fn(
            count,
            out,
            self._embed,
            self._final_norm,
            logit_values,
            logit_indices,
            self._logit_best_value,
            self._logit_best_index,
            VOCAB_SIZE,
            logits_blocks,
            self.layers,
            a["layer_types"],
            a["input_norm"],
            a["post_norm"],
            a["gate"],
            a["up"],
            a["down"],
            a["linear_qkv_decode"],
            a["linear_a"],
            a["linear_b"],
            a["linear_z"],
            a["linear_attn_out"],
            a["linear_conv_weight"],
            a["linear_a_log"],
            a["linear_dt_bias"],
            a["linear_norm"],
            a["linear_conv_state"],
            a["linear_recurrent_state"],
            a["full_q"],
            a["full_k"],
            a["full_v"],
            a["full_o"],
            a["full_q_norm"],
            a["full_k_norm"],
            a["full_cache_keys"],
            a["full_cache_values"],
            a["full_seq"],
            a["mlp_weight_dtype"],
            self._hidden_a,
            self._hidden_b,
            s["norm"],
            s["partial"],
            s["mixed"],
            s["a"],
            s["b"],
            s["z"],
            s["conv_out"],
            s["core"],
            s["attn_out"],
            s["residual"],
            s["post"],
            s["gate"],
            s["up"],
            s["mid"],
            s["mlp"],
            s["q_raw"],
            s["k_raw"],
            s["v_raw"],
            s["query"],
            s["q_gate"],
            s["gated"],
            self._split_stats,
            self._split_partial,
            self.max_seq,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
            self._kv_cache_dtype_code,
        )
        if code != 0:
            mode = "graph argmax" if use_graph else "fast argmax"
            raise RuntimeError(f"qfast {mode} generate failed: {code}")
        for layer, item in enumerate(self._resident):
            if isinstance(item, FullLayerResident):
                item.seq.value = int(self._dispatch_arrays["full_seq"][layer])
        return [int(out[i]) for i in range(count)]

    def embed_token_to_device(self, token_id: int) -> int:
        if self._embed_weight_dtype == "int4_tile8x64":
            code = self.lib.qfast_embedding_lookup_int4_tile8x64_f32(
                self._embed,
                int(token_id),
                self._hidden_a,
                VOCAB_SIZE,
                HIDDEN_SIZE,
            )
        else:
            code = self.lib.qfast_embedding_lookup_bf16_f32(
                self._embed,
                int(token_id),
                self._hidden_a,
                VOCAB_SIZE,
                HIDDEN_SIZE,
            )
        if code != 0:
            raise RuntimeError(f"qfast embedding lookup failed: {code}")
        return self._hidden_a

    def next_token_from_device(self, hidden_ptr: int) -> tuple[int, float]:
        index = ctypes.c_int(-1)
        value = ctypes.c_float(0.0)
        if self._embed_weight_dtype == "int4_tile8x64":
            logit_tile_count = (VOCAB_SIZE + 7) // 8
            fn = (
                self.lib.qfast_final_norm_logits_argmax_int4_tile8x64_fused_f32
                if self._int4_logits_fused
                else self.lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32
            )
            code = fn(
                self._embed,
                self._final_norm,
                hidden_ptr,
                self._scratch["norm"],
                self._scratch["partial"],
                self._logit_block_values,
                self._logit_tile_indices,
                self._logit_best_value,
                self._logit_best_index,
                VOCAB_SIZE,
                HIDDEN_SIZE,
                logit_tile_count,
                ctypes.byref(index),
                ctypes.byref(value),
                RMS_NORM_EPS,
            )
        else:
            code = self.lib.qfast_final_norm_logits_argmax_bf16_gpu_reduce_f32(
                self._embed,
                self._final_norm,
                hidden_ptr,
                self._scratch["norm"],
                self._scratch["partial"],
                self._logit_block_values,
                self._logit_block_indices,
                self._logit_best_value,
                self._logit_best_index,
                VOCAB_SIZE,
                HIDDEN_SIZE,
                self._logits_blocks,
                ctypes.byref(index),
                ctypes.byref(value),
                RMS_NORM_EPS,
            )
        if code != 0:
            raise RuntimeError(f"qfast logits argmax failed: {code}")
        return int(index.value), float(value.value)

    def logit_candidates_from_device(self, hidden_ptr: int, *, top_k: int = 0) -> list[tuple[int, float]]:
        use_gpu_topk = 0 < int(top_k) <= 256
        candidate_capacity = int(top_k) if use_gpu_topk else (
            (VOCAB_SIZE + 7) // 8 if self._embed_weight_dtype == "int4_tile8x64" else self._logits_blocks
        )
        values = (ctypes.c_float * candidate_capacity)()
        indices = (ctypes.c_int * candidate_capacity)()
        count = ctypes.c_int(0)
        if self._embed_weight_dtype == "int4_tile8x64" and use_gpu_topk:
            code = self.lib.qfast_final_norm_logits_topk_candidates_int4_tile8x64_f32(
                self._embed,
                self._final_norm,
                hidden_ptr,
                self._scratch["norm"],
                self._scratch["partial"],
                self._logit_block_values,
                self._logit_block_indices,
                self._logit_topk_values,
                self._logit_topk_indices,
                VOCAB_SIZE,
                HIDDEN_SIZE,
                self._logits_blocks,
                int(top_k),
                values,
                indices,
                ctypes.byref(count),
                RMS_NORM_EPS,
            )
        elif self._embed_weight_dtype == "int4_tile8x64":
            code = self.lib.qfast_final_norm_logits_candidates_int4_tile8x64_f32(
                self._embed,
                self._final_norm,
                hidden_ptr,
                self._scratch["norm"],
                self._scratch["partial"],
                self._logit_full_values,
                self._logit_tile_indices,
                VOCAB_SIZE,
                HIDDEN_SIZE,
                self._logits_blocks,
                values,
                indices,
                ctypes.byref(count),
                RMS_NORM_EPS,
            )
        elif use_gpu_topk:
            code = self.lib.qfast_final_norm_logits_topk_candidates_bf16_f32(
                self._embed,
                self._final_norm,
                hidden_ptr,
                self._scratch["norm"],
                self._scratch["partial"],
                self._logit_block_values,
                self._logit_block_indices,
                self._logit_topk_values,
                self._logit_topk_indices,
                VOCAB_SIZE,
                HIDDEN_SIZE,
                self._logits_blocks,
                int(top_k),
                values,
                indices,
                ctypes.byref(count),
                RMS_NORM_EPS,
            )
        else:
            code = self.lib.qfast_final_norm_logits_candidates_bf16_f32(
                self._embed,
                self._final_norm,
                hidden_ptr,
                self._scratch["norm"],
                self._scratch["partial"],
                self._logit_block_values,
                self._logit_block_indices,
                VOCAB_SIZE,
                HIDDEN_SIZE,
                self._logits_blocks,
                values,
                indices,
                ctypes.byref(count),
                RMS_NORM_EPS,
            )
        if code != 0:
            raise RuntimeError(f"qfast logits candidates failed: {code}")
        result: list[tuple[int, float]] = []
        for i in range(int(count.value)):
            token_id = int(indices[i])
            if token_id >= 0:
                result.append((token_id, float(values[i])))
        return result

    def run_token_once(self, token_id: int) -> tuple[int, float]:
        hidden = self.embed_token_to_device(token_id)
        decoded = self.run_layers_from_device(hidden)
        return self.next_token_from_device(decoded)

    def _run_linear_layer(self, item: LinearLayerResident, current: int, out: int) -> None:
        s = self._scratch
        qkv_ptr = item.qkv_z_interleaved if self._qkv_z_decode_mode == "v2" and item.qkv_z_interleaved else item.qkv
        code = self.lib.qfast_linear_layer_int4_tile8x64_f32(
            qkv_ptr,
            item.a_proj,
            item.b_proj,
            item.z_proj,
            item.attn_out,
            item.gate,
            item.up,
            item.down,
            current,
            item.input_norm,
            item.post_norm,
            item.conv_weight,
            item.a_log,
            item.dt_bias,
            item.linear_norm,
            item.conv_state,
            item.recurrent_state,
            s["norm"],
            s["partial"],
            s["mixed"],
            s["a"],
            s["b"],
            s["z"],
            s["conv_out"],
            s["core"],
            s["attn_out"],
            s["residual"],
            s["post"],
            s["gate"],
            s["up"],
            s["mid"],
            s["mlp"],
            out,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LINEAR_CHANNELS,
            LINEAR_VALUE_HEADS,
            LINEAR_KEY_DIM,
            LINEAR_VALUE_DIM,
            LINEAR_CONV_KERNEL,
            RMS_NORM_EPS,
            item.mlp_weight_dtype,
            -1,
        )
        if code != 0:
            raise RuntimeError(f"qfast linear layer failed: {code}")

    def _run_full_layer(self, item: FullLayerResident, current: int, out: int) -> None:
        layer = getattr(item, "layer", None)
        s = self._scratch
        layer_index = None
        for idx, candidate in enumerate(self._resident):
            if candidate is item:
                layer_index = idx
                break
        scratch_plan = self._selected_old_kv_scratch_layers.get(int(layer_index)) if layer_index is not None else None
        if (
            os.environ.get("QFAST_SELECTED_OLD_KV_SCRATCH") == "1"
            and scratch_plan is not None
            and self.kv_cache_dtype == "bf16"
            and item.seq.value > 0
        ):
            self._run_full_layer_selected_old_kv_scratch(item, current, out, scratch_plan)
            return
        splitseq_min_backup = None
        disable_splitseq = bool(os.environ.get("QFAST_DECODE_DISABLE_SPLITSEQ_IN_FALLBACK", ""))
        window = int(os.environ.get("QFAST_FULL_ATTN_DECODE_WINDOW", "0") or "0")
        if window > 0 and item.seq.value > window:
            item.seq.value = window
        if disable_splitseq:
            splitseq_min_backup = os.environ.get("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ")
            os.environ["QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"] = "0"
        try:
            code = self.lib.qfast_full_layer_bf16_attn_int4_mlp_f32(
                item.q,
                item.k,
                item.v,
                item.o,
                item.gate,
                item.up,
                item.down,
                current,
                item.input_norm,
                item.post_norm,
                item.q_norm,
                item.k_norm,
                item.cache_keys,
                item.cache_values,
                s["norm"],
                s["partial"],
                s["q_raw"],
                s["k_raw"],
                s["v_raw"],
                s["query"],
                s["q_gate"],
                s["gated"],
                s["attn_out"],
                s["residual"],
                s["post"],
                s["gate"],
                s["up"],
                s["mid"],
                s["mlp"],
                self._split_stats,
                self._split_partial,
                out,
                ctypes.byref(item.seq),
                self.max_seq,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                FULL_NUM_HEADS,
                FULL_NUM_KV_HEADS,
                FULL_HEAD_DIM,
                RMS_NORM_EPS,
                -1,
                self._kv_cache_dtype_code,
                item.mlp_weight_dtype,
            )
        finally:
            if disable_splitseq and splitseq_min_backup is None:
                os.environ.pop("QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ", None)
            elif disable_splitseq:
                os.environ["QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ"] = splitseq_min_backup
        if code != 0:
            raise RuntimeError(f"qfast full layer failed: {code}")

    def _run_full_layer_selected_old_kv_scratch(
        self,
        item: FullLayerResident,
        current: int,
        out: int,
        plan: SelectedOldKVScratchLayer,
    ) -> None:
        s = self._scratch
        flat = FULL_NUM_HEADS * FULL_HEAD_DIM
        dtype_bytes = self._kv_cache_bytes_per_value
        recent_tokens = min(int(self._selected_old_kv_recent_tokens), int(item.seq.value))
        if recent_tokens <= 0:
            recent_tokens = min(int(item.seq.value), 1)
        recent_start = max(0, int(item.seq.value) - recent_tokens)
        scratch_seq_value = int(plan.old_tokens + recent_tokens)
        if scratch_seq_value + 1 >= int(plan.max_scratch_tokens):
            raise RuntimeError(
                f"selected-old KV scratch is full: layer={plan.layer} seq={scratch_seq_value} "
                f"max={plan.max_scratch_tokens}"
            )
        recent_offset_bytes = recent_start * flat * dtype_bytes
        code = self.lib.qfast_selected_old_kv_scratch_gather_int8_bf16(
            plan.old_k_values,
            plan.old_v_values,
            plan.old_k_scales,
            plan.old_v_scales,
            item.cache_keys + recent_offset_bytes,
            item.cache_values + recent_offset_bytes,
            plan.scratch_keys,
            plan.scratch_values,
            int(plan.old_tokens),
            int(recent_tokens),
            FULL_NUM_HEADS,
            FULL_HEAD_DIM,
            1,
        )
        if code != 0:
            raise RuntimeError(f"qfast selected-old KV scratch gather failed: {code}")
        scratch_seq = ctypes.c_int(scratch_seq_value)
        code = self.lib.qfast_full_layer_bf16_attn_int4_mlp_f32(
            item.q,
            item.k,
            item.v,
            item.o,
            item.gate,
            item.up,
            item.down,
            current,
            item.input_norm,
            item.post_norm,
            item.q_norm,
            item.k_norm,
            plan.scratch_keys,
            plan.scratch_values,
            s["norm"],
            s["partial"],
            s["q_raw"],
            s["k_raw"],
            s["v_raw"],
            s["query"],
            s["q_gate"],
            s["gated"],
            s["attn_out"],
            s["residual"],
            s["post"],
            s["gate"],
            s["up"],
            s["mid"],
            s["mlp"],
            self._split_stats,
            self._split_partial,
            out,
            ctypes.byref(scratch_seq),
            int(plan.max_scratch_tokens),
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            FULL_NUM_HEADS,
            FULL_NUM_KV_HEADS,
            FULL_HEAD_DIM,
            RMS_NORM_EPS,
            -1,
            self._kv_cache_dtype_code,
            item.mlp_weight_dtype,
        )
        if code != 0:
            raise RuntimeError(f"qfast selected-old KV scratch full layer failed: {code}")
        new_idx = scratch_seq_value
        dst_idx = int(item.seq.value)
        bytes_count = flat * dtype_bytes
        src_k = plan.scratch_keys + new_idx * bytes_count
        src_v = plan.scratch_values + new_idx * bytes_count
        dst_k = item.cache_keys + dst_idx * bytes_count
        dst_v = item.cache_values + dst_idx * bytes_count
        code = self.lib.qfast_cuda_copy_device_to_device(dst_k, src_k, bytes_count)
        if code != 0:
            raise RuntimeError(f"copy selected-old scratch key back failed: {code}")
        code = self.lib.qfast_cuda_copy_device_to_device(dst_v, src_v, bytes_count)
        if code != 0:
            raise RuntimeError(f"copy selected-old scratch value back failed: {code}")
        item.seq.value = dst_idx + 1
        self._selected_old_kv_scratch_hits += 1


class QFastSession:
    """Stateful token session over QFastRuntime.

    The runtime owns resident weights, scratch buffers, linear recurrent state,
    and full-attention KV cache.  This wrapper owns sequence progress and keeps
    the last hidden pointer ready for the next logits call.
    """

    def __init__(self, runtime: QFastRuntime, *, eos_ids: set[int] | None = None):
        self.runtime = runtime
        self.eos_ids = set() if eos_ids is None else {int(x) for x in eos_ids}
        self.generated_ids: list[int] = []
        self.token_counts: dict[int, int] = {}
        self.last_hidden: int | None = None
        self.seq_len = 0
        self._rng = random.Random()
        self.last_context_reuse = QFastContextReusePlan(False, 0, [])

    @property
    def remaining_tokens(self) -> int:
        return self.runtime.max_seq - self.seq_len

    def require_capacity(self, count: int) -> None:
        if int(count) > self.remaining_tokens:
            raise RuntimeError(
                f"not enough sequence capacity: need={int(count)} remaining={self.remaining_tokens} "
                f"max_seq={self.runtime.max_seq}"
            )

    def reset(self) -> None:
        self.runtime.reset_sequence_state()
        self.runtime.cpp_state.reset_session()
        self.generated_ids.clear()
        self.token_counts.clear()
        self.last_hidden = None
        self.seq_len = 0
        self.last_context_reuse = QFastContextReusePlan(False, 0, [])

    def sync_cpp_tokens(self) -> None:
        self.runtime.cpp_state.restore_from_tokens(self.generated_ids)

    def plan_context_reuse(self) -> QFastContextReusePlan:
        self.last_context_reuse = self.plan_context_reuse_for(self.generated_ids)
        return self.last_context_reuse

    def plan_context_reuse_for(self, token_ids: list[int] | tuple[int, ...]) -> QFastContextReusePlan:
        return self.runtime.cpp_state.plan_context_reuse(token_ids)

    def register_prompt_cache(self, prefix_token_ids: list[int] | tuple[int, ...]) -> None:
        self.runtime.cpp_state.register_prompt_cache(prefix_token_ids, has_gpu_state=False)

    def register_current_prompt_cache(self) -> None:
        if self.generated_ids:
            if self.last_hidden is None or self.seq_len != len(self.generated_ids):
                raise RuntimeError("cannot register hot prompt cache without matching GPU state")
            self.runtime.cpp_state.register_prompt_cache(self.generated_ids, has_gpu_state=True)

    def append_token(self, token_id: int) -> int:
        if self.seq_len >= self.runtime.max_seq:
            raise RuntimeError(f"sequence is full: max_seq={self.runtime.max_seq}")
        logical_start = self.seq_len
        before = self.runtime.full_kv_seq_by_layer()
        hidden = self.runtime.embed_token_to_device(int(token_id))
        self.last_hidden = self.runtime.run_layers_from_device(hidden)
        self.generated_ids.append(int(token_id))
        self.token_counts[int(token_id)] = self.token_counts.get(int(token_id), 0) + 1
        self.seq_len += 1
        self.runtime.record_kv_block_write_from_seq_delta(
            before=before,
            logical_start=logical_start,
            logical_end=self.seq_len,
            write_path=self.runtime._last_kv_write_path,
        )
        return self.last_hidden

    def append_tokens(self, token_ids: list[int] | tuple[int, ...], *, sync_cpp: bool = True) -> int:
        if not token_ids:
            raise ValueError("empty token ids")
        self.require_capacity(len(token_ids))
        last = 0
        for token_id in token_ids:
            last = self.append_token(int(token_id))
        if sync_cpp:
            self.sync_cpp_tokens()
            self.register_current_prompt_cache()
        return last

    def prefill_ids(self, token_ids: list[int] | tuple[int, ...]) -> int:
        if not token_ids:
            raise ValueError("empty token ids")
        self.require_capacity(len(token_ids))
        if self.runtime._embed_weight_dtype == "bf16":
            logical_start = self.seq_len
            before = self.runtime.full_kv_seq_by_layer()
            self.last_hidden = self.runtime.prefill_prefix_chunks_bf16_to_current(token_ids)
            for token_id in token_ids:
                tid = int(token_id)
                self.generated_ids.append(tid)
                self.token_counts[tid] = self.token_counts.get(tid, 0) + 1
            self.seq_len += len(token_ids)
            self.runtime.record_kv_block_write_from_seq_delta(
                before=before,
                logical_start=logical_start,
                logical_end=self.seq_len,
                write_path="chunk_prefill",
            )
            self.sync_cpp_tokens()
            self.register_current_prompt_cache()
            return self.last_hidden
        return self.append_tokens(token_ids)

    def prefill_or_reuse_ids(self, token_ids: list[int] | tuple[int, ...]) -> int:
        if not token_ids:
            raise ValueError("empty token ids")
        ids = [int(x) for x in token_ids]
        plan = self.plan_context_reuse_for(ids)
        self.last_context_reuse = plan
        hot_reuse = (
            plan.prompt_cache_hit
            and plan.reused_tokens == self.seq_len
            and self.seq_len > 0
            and self.generated_ids == ids[: self.seq_len]
            and self.last_hidden is not None
        )
        if hot_reuse:
            if plan.replay_token_ids:
                return self.append_tokens(plan.replay_token_ids)
            self.sync_cpp_tokens()
            return self.last_hidden

        self.reset()
        return self.prefill_ids(ids)

    def next_token(self) -> tuple[int, float]:
        if self.last_hidden is None:
            raise RuntimeError("session has no hidden state; call prefill_ids first")
        return self.runtime.next_token_from_device(self.last_hidden)

    def sample_next_token(self, config: QFastSamplerConfig) -> tuple[int, float]:
        if self.last_hidden is None:
            raise RuntimeError("session has no hidden state; call prefill_ids first")
        if config.seed is not None:
            self._rng.seed(int(config.seed) + self.seq_len)
        candidates = self.runtime.logit_candidates_from_device(self.last_hidden, top_k=int(config.top_k))
        if not candidates:
            return self.next_token()
        adjusted: list[tuple[int, float]] = []
        penalty = float(config.repetition_penalty)
        for token_id, logit in candidates:
            value = float(logit)
            if penalty > 1.0 and token_id in self.token_counts:
                value = value / penalty if value > 0.0 else value * penalty
            adjusted.append((token_id, value))
        top_k = int(config.top_k)
        if top_k > 0 and len(adjusted) > top_k:
            if top_k < len(adjusted):
                adjusted = heapq.nlargest(top_k, adjusted, key=lambda item: item[1])
            else:
                adjusted.sort(key=lambda item: item[1], reverse=True)
        else:
            adjusted.sort(key=lambda item: item[1], reverse=True)
        raw_temperature = float(config.temperature)
        if raw_temperature <= 0.0:
            return adjusted[0]
        temperature = max(raw_temperature, 1.0e-6)
        logits = [item[1] / temperature for item in adjusted]
        max_logit = max(logits)
        weights = [math.exp(x - max_logit) for x in logits]
        total = sum(weights)
        probs = [w / total for w in weights]
        top_p = float(config.top_p)
        if 0.0 < top_p < 1.0:
            kept: list[tuple[tuple[int, float], float]] = []
            cumulative = 0.0
            for item, prob in zip(adjusted, probs):
                kept.append((item, prob))
                cumulative += prob
                if cumulative >= top_p:
                    break
            adjusted = [item for item, _ in kept]
            probs = [prob for _, prob in kept]
            prob_sum = sum(probs)
            probs = [prob / prob_sum for prob in probs]
        r = self._rng.random()
        cumulative = 0.0
        for item, prob in zip(adjusted, probs):
            cumulative += prob
            if r <= cumulative:
                return item
        return adjusted[-1]

    def generate(
        self,
        max_new_tokens: int,
        *,
        stop_ids: set[int] | None = None,
        advance_final_token: bool = True,
        sampler: QFastSamplerConfig | None = None,
        sync_cpp: bool = True,
    ) -> list[int]:
        self.plan_context_reuse()
        stops = self.eos_ids if stop_ids is None else {int(x) for x in stop_ids}
        new_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            if self.seq_len >= self.runtime.max_seq:
                break
            next_id, _ = self.next_token() if sampler is None else self.sample_next_token(sampler)
            new_ids.append(next_id)
            if next_id in stops:
                if advance_final_token and self.seq_len < self.runtime.max_seq:
                    self.append_token(next_id)
                    if sync_cpp:
                        self.sync_cpp_tokens()
                break
            self.append_token(next_id)
        if sync_cpp:
            self.sync_cpp_tokens()
            self.register_current_prompt_cache()
        return new_ids

    def generate_argmax_fast(self, max_new_tokens: int, *, use_graph: bool = False) -> list[int]:
        if self.last_hidden is None:
            raise RuntimeError("session has no hidden state; call prefill_ids first")
        count = min(int(max_new_tokens), self.remaining_tokens)
        if count <= 0:
            return []
        dispatch_max_kv_len = int(os.environ.get("QFAST_DECODE_DISPATCH_MAX_KV_LEN", "0") or "0")
        if dispatch_max_kv_len > 0 and self.runtime._current_full_kv_len() >= dispatch_max_kv_len:
            return self.generate(count, sampler=None, stop_ids=set(), advance_final_token=False)
        logical_start = self.seq_len
        before = self.runtime.full_kv_seq_by_layer()
        new_ids = self.runtime.generate_argmax_bf16_from_current(count, use_graph=use_graph)
        self.generated_ids.extend(new_ids)
        for token_id in new_ids:
            self.token_counts[int(token_id)] = self.token_counts.get(int(token_id), 0) + 1
        self.seq_len += len(new_ids)
        self.runtime.record_kv_block_write_from_seq_delta(
            before=before,
            logical_start=logical_start,
            logical_end=self.seq_len,
            write_path="graph_decode" if use_graph else "normal_dispatch_decode",
        )
        self.last_hidden = self.runtime._hidden_a
        self.sync_cpp_tokens()
        self.register_current_prompt_cache()
        return new_ids


class QFastChatSession:
    """Qwen chat-template state over a QFastSession."""

    def __init__(self, session: QFastSession, tokenizer):
        self.session = session
        self.tokenizer = tokenizer
        self.turns: list[QFastChatTurn] = []
        self._message_index = 0

    def reset(self) -> None:
        self.session.reset()
        self.turns.clear()
        self._message_index = 0

    @property
    def generated_ids(self) -> list[int]:
        return self.session.generated_ids

    @property
    def remaining_tokens(self) -> int:
        return self.session.remaining_tokens

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text).ids)

    def _decode(self, token_ids: list[int]) -> str:
        return decode_token_ids(self.tokenizer, token_ids)

    def append_user(self, text: str) -> list[int]:
        piece = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        token_ids = self._encode(piece)
        self.session.append_tokens(token_ids, sync_cpp=False)
        self._message_index += 1
        self.session.runtime.cpp_state.append_message(
            "user",
            token_ids,
            text,
            f"m{self._message_index}",
        )
        self.turns.append(QFastChatTurn("user", token_ids, text))
        return token_ids

    def generate_assistant(self, max_new_tokens: int, *, sampler: QFastSamplerConfig | None = None) -> str:
        self.session.plan_context_reuse()
        new_ids = self.session.generate(max_new_tokens, sampler=sampler, sync_cpp=False)
        text = self._decode(new_ids)
        self._message_index += 1
        self.session.runtime.cpp_state.append_message(
            "assistant",
            new_ids,
            text,
            f"m{self._message_index}",
        )
        self.turns.append(QFastChatTurn("assistant", new_ids, text))
        return text

    def append_assistant_suffix(self) -> list[int]:
        token_ids = self._encode("<|im_end|>\n")
        self.session.require_capacity(len(token_ids))
        self.session.append_tokens(token_ids, sync_cpp=False)
        self._message_index += 1
        self.session.runtime.cpp_state.append_message(
            "assistant",
            token_ids,
            "<|im_end|>\n",
            f"m{self._message_index}",
        )
        return token_ids

    def ask(
        self,
        text: str,
        max_new_tokens: int,
        *,
        close_assistant_turn: bool = True,
        sampler: QFastSamplerConfig | None = None,
    ) -> str:
        self.append_user(text)
        before = len(self.session.generated_ids)
        answer = self.generate_assistant(max_new_tokens, sampler=sampler)
        new_ids = self.session.generated_ids[before:]
        ended = bool(new_ids and new_ids[-1] in self.session.eos_ids)
        suffix_ids = self._encode("<|im_end|>\n")
        if close_assistant_turn and not ended and len(suffix_ids) <= self.remaining_tokens:
            self.append_assistant_suffix()
        return answer
