from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime
from qwen35.pure.cuda_fixed_plan import HIDDEN_SIZE, NUM_LAYERS
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


def main() -> int:
    hidden = [math.sin(i * 0.005) for i in range(HIDDEN_SIZE)]
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    with QPackInt4Runtime(ROOT / "models" / "Qwen3.5-4B", qpack_path) as ref:
        expected = ref.run_decoder_once(hidden, max_seq=16)

    with QFastRuntime(max_seq=16, layers=NUM_LAYERS) as runtime:
        got = runtime.run_layers(hidden, layers=NUM_LAYERS)

    max_abs = max(abs(a - b) for a, b in zip(expected, got))
    print("mode: qfast-runtime-32layers-test")
    print("layers:", NUM_LAYERS)
    print("max_abs_err:", max_abs)
    if max_abs > 2e-3:
        raise SystemExit("qfast runtime 32-layer mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
