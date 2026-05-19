#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "qfast" / "profiles" / "local.json"


def run(args: list[str]) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT)


def number(label: str, text: str) -> float:
    match = re.search(rf"^{re.escape(label)}:\s*([0-9.]+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"missing {label} in output:\n{text}")
    return float(match.group(1))


def main() -> int:
    py = sys.executable
    profile: dict[str, object] = {
        "created_unix": round(time.time()),
        "python": py,
    }
    try:
        smi = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
        profile["nvidia_smi"] = smi.strip()
    except Exception as exc:
        profile["nvidia_smi_error"] = str(exc)

    logits_results = []
    for blocks in [1024, 4096, 8192, 16384, 32768]:
        out = run([py, "qfast/bench/bench_logits.py", "--repeat", "10", "--logits-blocks", str(blocks)])
        logits_results.append({"blocks": blocks, "ms": number("ms_per_logits", out)})
    best_logits = min(logits_results, key=lambda item: item["ms"])

    mlp_out = run([py, "qfast/bench/bench_real_mlp.py", "--layer", "0", "--repeat", "200"])
    decoder_out = run([py, "qfast/bench/bench_runtime_layers.py", "--layers", "32", "--repeat", "10", "--max-seq", "1024"])
    token_out = run([
        py,
        "qfast/bench/bench_run_token_once.py",
        "--repeat",
        "3",
        "--max-seq",
        "128",
        "--logits-blocks",
        str(best_logits["blocks"]),
    ])
    prefill_out = run([
        py,
        "qfast/bench/bench_prefill.py",
        "--prompt-file",
        "qfast/bench/long_agent_prompt.txt",
        "--max-seq",
        "1024",
    ])
    generate_out = run([
        py,
        "qfast/bench/bench_session_generate.py",
        "--prompt-file",
        "qfast/bench/long_agent_prompt.txt",
        "--new-tokens",
        "128",
        "--max-seq",
        "1024",
        "--logits-blocks",
        str(best_logits["blocks"]),
    ])
    profile.update(
        {
            "logits_results": logits_results,
            "best_logits_blocks": best_logits["blocks"],
            "best_logits_ms": best_logits["ms"],
            "mlp_ms": number("ms_per_mlp", mlp_out),
            "decoder_ms": number("ms_per_pass", decoder_out),
            "decoder_tokens_per_s": number("estimated_tokens_per_s_for_decoder_only", decoder_out),
            "token_ms": number("ms_per_token", token_out),
            "tokens_per_s": number("tokens_per_s", token_out),
            "prefill_tokens_per_s": number("tokens_per_second", prefill_out),
            "generate_tokens_per_s": number("generate_tokens_per_second", generate_out),
            "enabled_optimizations": {
                "int4_gate_up_dual_gemv": True,
                "linear_a_b_dual_gemv": True,
                "logits_gpu_reduce": True,
                "c_prefill_bf16": True,
            },
        }
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(profile, indent=2, sort_keys=True), encoding="utf-8")
    print("profile_path:", OUT)
    print(json.dumps(profile, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
