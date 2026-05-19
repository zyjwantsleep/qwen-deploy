from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.tests.test_qfast_qpack_generate_ids import qfast_generate_ids


def run_transformers(model_dir: Path, prompt: str, new_tokens: int) -> tuple[list[int], float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cuda")
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    ids = [int(v) for v in out[0].detach().cpu().tolist()]
    del out, inputs, model
    gc.collect()
    torch.cuda.empty_cache()
    return ids, seconds


def load_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--max-seq", type=int, default=128)
    args = parser.parse_args()

    model_dir = ROOT / "models" / "Qwen3.5-4B"
    tokenizer = load_tokenizer(model_dir)
    prompt_ids = list(tokenizer.encode(args.prompt).ids)

    tf_ids, tf_seconds = run_transformers(model_dir, args.prompt, args.new_tokens)
    qfast_start = time.perf_counter()
    qfast_ids = qfast_generate_ids(prompt_ids, args.new_tokens, args.max_seq)
    qfast_seconds = time.perf_counter() - qfast_start

    print("mode: qfast-transformers-ids-compare")
    print("prompt:", repr(args.prompt))
    print("prompt_ids:", prompt_ids)
    print("new_tokens:", args.new_tokens)
    print("transformers_new_ids:", tf_ids[len(prompt_ids):])
    print("qfast_new_ids:", qfast_ids[len(prompt_ids):])
    print("transformers_seconds:", round(tf_seconds, 6))
    print("qfast_total_seconds:", round(qfast_seconds, 6))
    print("transformers_text:", repr(tokenizer.decode(tf_ids)))
    print("qfast_text:", repr(tokenizer.decode(qfast_ids)))
    same = tf_ids == qfast_ids
    print("ids_equal:", same)
    if not same:
        for i, (tf_id, qf_id) in enumerate(zip(tf_ids, qfast_ids)):
            if tf_id != qf_id:
                print("first_mismatch_pos:", i)
                print("transformers_id:", tf_id)
                print("qfast_id:", qf_id)
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
