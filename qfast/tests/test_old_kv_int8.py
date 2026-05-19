from __future__ import annotations

import numpy as np

from qfast.runtime.old_kv_int8 import (
    attention_output,
    pack_fp8_e4m3,
    old_kv_int8_memory_bytes,
    pack_int8_symmetric,
    tensor_error,
    unpack_fp8_e4m3,
    unpack_int8_symmetric,
)


def test_int8_pack_unpack_preserves_shape_and_similarity():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(16, 4, 32)).astype(np.float32)

    packed = pack_int8_symmetric(x)
    restored = unpack_int8_symmetric(packed)
    err = tensor_error(x, restored)

    assert packed.values.dtype == np.int8
    assert restored.shape == x.shape
    assert err["cosine"] > 0.9999
    assert err["mean_abs"] < 0.01


def test_attention_output_error_is_small_for_random_kv():
    rng = np.random.default_rng(456)
    q = rng.normal(size=(4, 32)).astype(np.float32)
    k = rng.normal(size=(64, 4, 32)).astype(np.float32)
    v = rng.normal(size=(64, 4, 32)).astype(np.float32)

    out_ref = attention_output(q, k, v)
    out_int8 = attention_output(
        q,
        unpack_int8_symmetric(pack_int8_symmetric(k)),
        unpack_int8_symmetric(pack_int8_symmetric(v)),
    )
    err = tensor_error(out_ref, out_int8)

    assert err["cosine"] > 0.999
    assert err["mean_abs"] < 0.01


def test_int8_memory_includes_scale_overhead():
    assert old_kv_int8_memory_bytes(10, 2, 4) == 2 * 10 * 2 * 4 + 2 * 10 * 2 * 4


def test_fp8_e4m3_pack_unpack_is_reasonable_for_kv_range():
    rng = np.random.default_rng(789)
    x = np.clip(rng.normal(scale=0.25, size=(32, 4, 32)).astype(np.float32), -2.0, 2.0)

    packed = pack_fp8_e4m3(x)
    restored = unpack_fp8_e4m3(packed)
    err = tensor_error(x, restored)

    assert packed.values.dtype == np.uint8
    assert restored.shape == x.shape
    assert err["cosine"] > 0.995
    assert err["mean_abs"] < 0.02
