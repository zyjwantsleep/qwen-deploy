from __future__ import annotations

import sys
import os
import ctypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import HIDDEN_SIZE, RMS_NORM_EPS, VOCAB_SIZE, QFastRuntime
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


def _run_int4head_fused_token_once(qfast_path: str | Path, token_id: int) -> int:
    with QFastRuntime(qfast_path=qfast_path, max_seq=16, logits_blocks=8192) as runtime:
        if runtime._embed_weight_dtype != "int4_tile8x64":
            raise AssertionError(f"expected int4_tile8x64 head pack, got {runtime._embed_weight_dtype}")

        hidden = runtime.embed_token_to_device(token_id)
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
        if code != 0:
            raise RuntimeError(f"legacy int4 logits failed: {code}")

        got_id, got_logit = runtime.next_token_from_device(decoded)

    expected_id = int(legacy_index.value)
    expected_logit = float(legacy_value.value)
    print("mode: qfast-run-token-once-int4head-fused-test")
    print("token_id:", token_id)
    print("expected_id:", expected_id)
    print("got_id:", got_id)
    print("expected_logit:", expected_logit)
    print("got_logit:", got_logit)
    print("logit_abs_err:", abs(expected_logit - got_logit))
    if got_id != expected_id:
        raise SystemExit("next token id mismatch")
    if abs(expected_logit - got_logit) > 1e-4:
        raise SystemExit("next token logit mismatch")
    return 0


def main() -> int:
    token_id = 3838
    qfast_path = os.environ.get("QFAST_PATH")
    if qfast_path and "int4head" in Path(qfast_path).name:
        return _run_int4head_fused_token_once(qfast_path, token_id)

    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as ref:
        expected_id, expected_logit = ref.run_token_once(token_id, max_seq=16)

    kwargs = {"qfast_path": qfast_path} if qfast_path else {}
    with QFastRuntime(max_seq=16, **kwargs) as runtime:
        got_id, got_logit = runtime.run_token_once(token_id)

    print("mode: qfast-run-token-once-test")
    print("token_id:", token_id)
    print("expected_id:", expected_id)
    print("got_id:", got_id)
    print("expected_logit:", expected_logit)
    print("got_logit:", got_logit)
    print("logit_abs_err:", abs(expected_logit - got_logit))
    if got_id != expected_id:
        raise SystemExit("next token id mismatch")
    if abs(expected_logit - got_logit) > 5e-2:
        raise SystemExit("next token logit mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
