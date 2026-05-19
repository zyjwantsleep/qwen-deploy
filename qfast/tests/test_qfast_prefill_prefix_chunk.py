from __future__ import annotations

import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import HIDDEN_SIZE, QFastRuntime


def copy_rows(runtime: QFastRuntime, ptr: int, rows: int) -> list[float]:
    arr = (ctypes.c_float * (rows * HIDDEN_SIZE))()
    code = runtime.lib.qfast_cuda_copy_device_to_host(arr, ptr, rows * HIDDEN_SIZE * 4)
    if code != 0:
        raise RuntimeError(f"copy rows failed: {code}")
    return [float(arr[i]) for i in range(rows * HIDDEN_SIZE)]


def main() -> int:
    token_ids = [9419, 11, 353, 1044]
    layers = 4
    with QFastRuntime(layers=layers, max_seq=32) as runtime:
        runtime.reset_sequence_state()
        seq_rows: list[float] = []
        for token_id in token_ids:
            hidden = runtime.embed_token_to_device(token_id)
            out = runtime.run_layers_from_device(hidden, layers=layers)
            seq_rows.extend(runtime.copy_hidden_to_host(out))

        runtime.reset_sequence_state()
        chunk_ptr = runtime.prefill_prefix_chunk_bf16_to_current(token_ids, layers=layers)
        chunk_rows = copy_rows(runtime, chunk_ptr, len(token_ids))

    err = max(abs(a - b) for a, b in zip(seq_rows, chunk_rows))
    print("mode: qfast-prefill-prefix-chunk-test")
    print("tokens:", len(token_ids))
    print("layers:", layers)
    print("max_abs_err:", err)
    if err > 1e-6:
        raise SystemExit("prefix chunk prefill mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
