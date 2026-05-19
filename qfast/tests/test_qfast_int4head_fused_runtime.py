from __future__ import annotations

import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import HIDDEN_SIZE, RMS_NORM_EPS, VOCAB_SIZE, QFastRuntime


def test_int4head_fused_matches_legacy_token_once() -> None:
    pack = ROOT / "qfast" / "qwen35_4b.full_int4head.qfast"
    if not pack.exists():
        raise AssertionError("run qfast/pack/add_embedding_int4.py to build qwen35_4b.full_int4head.qfast")

    with QFastRuntime(qfast_path=pack, max_seq=16, logits_blocks=8192) as runtime:
        hidden = runtime.embed_token_to_device(3838)
        decoded = runtime.run_layers_from_device(hidden)
        legacy_index = ctypes.c_int(-1)
        legacy_value = ctypes.c_float(0.0)
        tile_count = (VOCAB_SIZE + 7) // 8
        code = runtime.lib.qfast_final_norm_logits_argmax_int4_tile8x64_f32(
            runtime._embed,
            runtime._final_norm,
            decoded,
            runtime._scratch["norm"],
            runtime._scratch["partial"],
            runtime._logit_full_values,
            runtime._logit_tile_indices,
            runtime._logit_best_value,
            runtime._logit_best_index,
            VOCAB_SIZE,
            HIDDEN_SIZE,
            tile_count,
            ctypes.byref(legacy_index),
            ctypes.byref(legacy_value),
            RMS_NORM_EPS,
        )
        assert code == 0

        fused_index, fused_value = runtime.next_token_from_device(decoded)
        assert fused_index == int(legacy_index.value)
        assert abs(fused_value - float(legacy_value.value)) < 1e-4


if __name__ == "__main__":
    test_int4head_fused_matches_legacy_token_once()
    print("int4head fused runtime test passed")
