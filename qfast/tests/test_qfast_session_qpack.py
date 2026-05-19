from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


def load_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def qfast_session_generate(prompt_ids: list[int], new_tokens: int, max_seq: int) -> list[int]:
    with QFastRuntime(max_seq=max_seq) as runtime:
        session = QFastSession(runtime)
        session.prefill_ids(prompt_ids)
        session.generate(new_tokens)
        return list(session.generated_ids)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--max-seq", type=int, default=128)
    args = parser.parse_args()

    model_dir = ROOT / "models" / "Qwen3.5-4B"
    qpack_path = ROOT / "qwen35" / "qpack.int4.qpack"
    tokenizer = load_tokenizer(model_dir)
    prompt_ids = list(tokenizer.encode(args.prompt).ids)
    with QPackInt4Runtime(model_dir, qpack_path) as qpack:
        qpack_ids = qpack.run_prompt_ids(prompt_ids, new_tokens=args.new_tokens)
    qfast_ids = qfast_session_generate(prompt_ids, args.new_tokens, args.max_seq)

    print("mode: qfast-session-qpack-test")
    print("prompt:", repr(args.prompt))
    print("prompt_ids:", prompt_ids)
    print("new_tokens:", args.new_tokens)
    print("qpack_new_ids:", qpack_ids[len(prompt_ids):])
    print("qfast_new_ids:", qfast_ids[len(prompt_ids):])
    print("qpack_text:", repr(tokenizer.decode(qpack_ids)))
    print("qfast_text:", repr(tokenizer.decode(qfast_ids)))
    if qfast_ids != qpack_ids:
        raise SystemExit("qfast session/qpack generated ids mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
