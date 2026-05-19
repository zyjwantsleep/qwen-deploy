from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


def main() -> int:
    token_ids = [9419, 11, 353, 1044]
    with QFastRuntime(max_seq=64) as runtime:
        seq = QFastSession(runtime)
        for token_id in token_ids:
            seq.append_token(token_id)
        seq_hidden = runtime.copy_hidden_to_host(seq.last_hidden)
        seq_next = seq.next_token()

        chunk = QFastSession(runtime)
        chunk.reset()
        chunk.prefill_ids(token_ids)
        chunk_hidden = runtime.copy_hidden_to_host(chunk.last_hidden)
        chunk_next = chunk.next_token()

    err = max(abs(a - b) for a, b in zip(seq_hidden, chunk_hidden))
    print("mode: qfast-session-chunk-prefill-test")
    print("tokens:", len(token_ids))
    print("hidden_max_abs_err:", err)
    print("seq_next:", seq_next[0])
    print("chunk_next:", chunk_next[0])
    if err > 1e-5:
        raise SystemExit("session chunk prefill hidden mismatch")
    if seq_next[0] != chunk_next[0]:
        raise SystemExit("session chunk prefill next-token mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
