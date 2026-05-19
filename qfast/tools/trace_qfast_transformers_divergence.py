#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.tools.compare_transformers_qfast_text import DEFAULT_PROMPT, build_chat_prompt


def load_qfast_tokenizer(model_dir: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: tokenizers in .venv312") from exc
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def parse_layers(value: str) -> set[int]:
    if not value:
        return set()
    out: set[int] = set()
    for part in value.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            out.update(range(int(left), int(right) + 1))
        else:
            out.add(int(item))
    return out


def run_transformers_ids(model_dir: Path, prompt: str, new_tokens: int) -> tuple[list[int], float]:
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
    inputs = tokenizer(build_chat_prompt(prompt), return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    ids = [int(x) for x in out[0].detach().cpu().tolist()]
    del out, inputs, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return ids, seconds


def run_transformers_topk(model_dir: Path, prefix_ids: list[int], top_k: int) -> list[tuple[int, float]]:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cuda")
    model.eval()
    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        out = model(input_ids=input_ids)
        logits = out.logits[0, -1].float()
        values, indices = torch.topk(logits, k=top_k)
    result = [(int(i), float(v)) for i, v in zip(indices.detach().cpu().tolist(), values.detach().cpu().tolist())]
    del out, logits, values, indices, input_ids, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return result


def run_qfast_ids(
    model_dir: Path,
    prompt_ids: list[int],
    new_tokens: int,
    max_seq: int,
    *,
    capture_step: int | None = None,
    kv_cache_dtype: str = "bf16",
    bf16_mlp_layers: set[int] | None = None,
) -> tuple[list[int], float, float, list[tuple[int, float]]]:
    captured: list[tuple[int, float]] = []
    with QFastRuntime(
        model_dir=model_dir,
        max_seq=max_seq,
        kv_cache_dtype=kv_cache_dtype,
        bf16_mlp_layers=bf16_mlp_layers,
    ) as runtime:
        session = QFastSession(runtime)
        prefill_start = time.perf_counter()
        session.prefill_ids(prompt_ids)
        prefill_seconds = time.perf_counter() - prefill_start
        generate_start = time.perf_counter()
        for step in range(new_tokens):
            if capture_step is not None and step == capture_step:
                captured = sorted(
                    runtime.logit_candidates_from_device(session.last_hidden),
                    key=lambda item: item[1],
                    reverse=True,
                )[:20]
            next_id, _ = session.next_token()
            session.append_token(next_id)
        generate_seconds = time.perf_counter() - generate_start
        return list(session.generated_ids), prefill_seconds, generate_seconds, captured


def token_piece(tokenizer, token_id: int) -> str:
    return tokenizer.decode([int(token_id)])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--bf16-mlp-layers", default="")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    tokenizer = load_qfast_tokenizer(model_dir)
    prompt_text = build_chat_prompt(args.prompt)
    prompt_ids = list(tokenizer.encode(prompt_text).ids)
    bf16_mlp_layers = parse_layers(args.bf16_mlp_layers)

    tf_ids, tf_seconds = run_transformers_ids(model_dir, args.prompt, args.new_tokens)
    qf_ids, qf_prefill, qf_seconds, _ = run_qfast_ids(
        model_dir,
        prompt_ids,
        args.new_tokens,
        args.max_seq,
        kv_cache_dtype=args.kv_cache_dtype,
        bf16_mlp_layers=bf16_mlp_layers,
    )

    tf_new = tf_ids[len(prompt_ids):]
    qf_new = qf_ids[len(prompt_ids):]
    first_mismatch = None
    for i, (tf_id, qf_id) in enumerate(zip(tf_new, qf_new)):
        if tf_id != qf_id:
            first_mismatch = i
            break

    print("mode: qfast-transformers-divergence-trace")
    print("prompt_token_len:", len(prompt_ids))
    print("new_tokens:", args.new_tokens)
    print("kv_cache_dtype:", args.kv_cache_dtype)
    print("bf16_mlp_layers:", sorted(bf16_mlp_layers))
    print("transformers_generate_seconds:", round(tf_seconds, 6))
    print("qfast_prefill_seconds:", round(qf_prefill, 6))
    print("qfast_generate_seconds:", round(qf_seconds, 6))
    print("first_mismatch_new_token_index:", first_mismatch)
    print("step\tmatch\ttransformers_id\tqfast_id\ttransformers_piece\tqfast_piece")
    rows = min(args.limit, len(tf_new), len(qf_new))
    for i in range(rows):
        tf_id = tf_new[i]
        qf_id = qf_new[i]
        print(
            f"{i}\t{tf_id == qf_id}\t{tf_id}\t{qf_id}\t"
            f"{token_piece(tokenizer, tf_id)!r}\t{token_piece(tokenizer, qf_id)!r}"
        )
    print("transformers_text:")
    print(tokenizer.decode(tf_ids))
    print("qfast_text:")
    print(tokenizer.decode(qf_ids))
    if first_mismatch is not None:
        _, _, _, candidates = run_qfast_ids(
            model_dir,
            prompt_ids,
            first_mismatch + 1,
            args.max_seq,
            capture_step=first_mismatch,
            kv_cache_dtype=args.kv_cache_dtype,
            bf16_mlp_layers=bf16_mlp_layers,
        )
        print("qfast_top20_at_first_mismatch:")
        tf_target = tf_new[first_mismatch]
        qf_target = qf_new[first_mismatch]
        for rank, (token_id, logit) in enumerate(candidates, start=1):
            marker = ""
            if token_id == tf_target:
                marker += " transformers"
            if token_id == qf_target:
                marker += " qfast"
            print(f"{rank}\t{token_id}\t{round(logit, 6)}\t{token_piece(tokenizer, token_id)!r}{marker}")
        prefix_ids = prompt_ids + qf_new[:first_mismatch]
        tf_candidates = run_transformers_topk(model_dir, prefix_ids, 20)
        print("transformers_top20_at_same_prefix:")
        for rank, (token_id, logit) in enumerate(tf_candidates, start=1):
            marker = ""
            if token_id == tf_target:
                marker += " transformers"
            if token_id == qf_target:
                marker += " qfast"
            print(f"{rank}\t{token_id}\t{round(logit, 6)}\t{token_piece(tokenizer, token_id)!r}{marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
