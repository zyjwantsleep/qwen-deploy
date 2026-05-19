#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession


OP_NAMES = {
    0: "embedding",
    1: "layer_total",
    2: "input_norm",
    3: "int4_qkv_z_proj",
    4: "int4_ab_proj",
    5: "linear_scan",
    6: "int4_o_proj",
    7: "residual_norm",
    8: "int4_gate_up_silu",
    9: "int4_down",
    10: "down_residual",
    11: "full_qkv_proj",
    12: "rope_kv_write_attention",
    13: "full_int4_o_proj",
    14: "copy_back",
    15: "full_qk_norm",
    16: "full_kv_write",
    17: "full_qk_scores",
    18: "full_softmax",
    19: "full_v_accumulate",
    20: "decode_final_norm",
    21: "decode_lm_head",
    22: "decode_sampling",
    23: "decode_token_embed",
    24: "decode_layers_total",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="三句话总结大语言模型是什么。")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--max-seq", type=int, default=1024)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    with QFastRuntime(model_dir=args.model_dir, qfast_path=args.qfast_path, max_seq=args.max_seq) as runtime:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
        prompt_ids = list(tokenizer.encode(args.prompt).ids)
        if not prompt_ids:
            raise SystemExit("empty prompt")

        runtime.prefill_profile_reset()
        runtime.prefill_profile_enable(True)
        session = QFastSession(runtime)
        session.prefill_ids(prompt_ids)
        runtime.prefill_profile_enable(False)

        records = runtime.prefill_profile_records()

    by_op = defaultdict(float)
    by_layer = defaultdict(float)
    for rec in records:
        op_name = OP_NAMES.get(int(rec["op"]), f"op_{int(rec['op'])}")
        by_op[op_name] += float(rec["ms"])
        by_layer[int(rec["layer"])] += float(rec["ms"])

    print("mode: qfast-prefill-op-profile")
    print("prompt_len:", len(prompt_ids))
    print("prompt:", repr(args.prompt))
    print("record_count:", len(records))
    print("by_op_ms:")
    for name, total in sorted(by_op.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {name}: {round(total, 6)}")
    print("by_layer_ms:")
    for layer, total in sorted(by_layer.items()):
        print(f"  layer_{layer}: {round(total, 6)}")
    print("records:")
    for rec in records[:200]:
        print(
            f"  layer={rec['layer']} type={rec['layer_type']} op={OP_NAMES.get(int(rec['op']), rec['op'])} "
            f"tokens={rec['tokens']} ms={rec['ms']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
