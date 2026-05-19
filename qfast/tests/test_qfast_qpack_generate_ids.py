from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime
from qwen35.pure.qpack_int4_runtime import QPackInt4Runtime


def load_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def qfast_generate_ids(prompt_ids: list[int], new_tokens: int, max_seq: int) -> list[int]:
    generated = list(prompt_ids)
    with QFastRuntime(max_seq=max_seq) as runtime:
        last_hidden = None
        for token_id in prompt_ids:
            hidden = runtime.embed_token_to_device(token_id)
            last_hidden = runtime.run_layers_from_device(hidden)
        if last_hidden is None:
            raise RuntimeError("missing prompt hidden")
        for index in range(new_tokens):
            next_id, _ = runtime.next_token_from_device(last_hidden)
            generated.append(next_id)
            if index + 1 < new_tokens:
                hidden = runtime.embed_token_to_device(next_id)
                last_hidden = runtime.run_layers_from_device(hidden)
    return generated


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
    qfast_ids = qfast_generate_ids(prompt_ids, args.new_tokens, args.max_seq)

    print("mode: qfast-qpack-generate-ids-test")
    print("prompt:", repr(args.prompt))
    print("prompt_ids:", prompt_ids)
    print("new_tokens:", args.new_tokens)
    print("qpack_new_ids:", qpack_ids[len(prompt_ids):])
    print("qfast_new_ids:", qfast_ids[len(prompt_ids):])
    print("qpack_text:", repr(tokenizer.decode(qpack_ids)))
    print("qfast_text:", repr(tokenizer.decode(qfast_ids)))
    if qfast_ids != qpack_ids:
        for i, (a, b) in enumerate(zip(qfast_ids, qpack_ids)):
            if a != b:
                print("first_mismatch_pos:", i)
                print("qpack_id:", b)
                print("qfast_id:", a)
                break
        raise SystemExit("qfast/qpack generated ids mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
