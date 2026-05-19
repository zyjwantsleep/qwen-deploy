#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "qfast" / "profiles"


def parse_number(label: str, text: str) -> float | None:
    match = re.search(rf"^{re.escape(label)}:\s*([-+0-9.eE]+)", text, re.MULTILINE)
    return float(match.group(1)) if match else None


def parse_int(label: str, text: str) -> int | None:
    value = parse_number(label, text)
    return int(value) if value is not None else None


def nvidia_memory_used_mib() -> int | None:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except Exception:
        return None
    values = []
    for line in out.splitlines():
        line = line.strip()
        if line:
            try:
                values.append(int(line))
            except ValueError:
                pass
    return max(values) if values else None


def query_gpu_info() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return {"available": False}
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        )
        return {"available": True, "raw": out.strip()}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def run_monitored(args: list[str], *, timeout: int) -> dict[str, Any]:
    peak_mib = nvidia_memory_used_mib()
    samples: list[int] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            used = nvidia_memory_used_mib()
            if used is not None:
                samples.append(used)
            time.sleep(0.05)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            args,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        returncode = proc.returncode
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        returncode = 124
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        output += f"\nTIMEOUT after {timeout}s"
    finally:
        seconds = time.perf_counter() - start
        stop.set()
        thread.join(timeout=1)
    if samples:
        peak_mib = max(samples) if peak_mib is None else max(peak_mib, max(samples))
    return {
        "cmd": args,
        "returncode": returncode,
        "seconds": seconds,
        "gpu_memory_peak_mib": peak_mib,
        "stdout": output,
    }


def run_py(script: str, *args: str, timeout: int = 240) -> dict[str, Any]:
    return run_monitored([sys.executable, script, *args], timeout=timeout)


def summarize_endpoint(result: dict[str, Any]) -> dict[str, Any]:
    out = result["stdout"]
    return {
        "returncode": result["returncode"],
        "wall_seconds": result["seconds"],
        "gpu_memory_peak_mib": result["gpu_memory_peak_mib"],
        "prompt_len": parse_int("prompt_len", out),
        "new_tokens": parse_int("new_tokens", out),
        "prefill_seconds": parse_number("prefill_seconds", out),
        "generate_seconds": parse_number("generate_seconds", out),
        "generate_tokens_per_second": parse_number("generate_tokens_per_second", out),
        "ttft_seconds_mean": parse_number("ttft_seconds_mean", out),
        "prefill_seconds_mean": parse_number("prefill_seconds_mean", out),
        "first_logits_seconds_mean": parse_number("first_logits_seconds_mean", out),
        "raw": out,
    }


def summarize_latency(result: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    out = result["stdout"]
    data: dict[str, Any] = {
        "returncode": result["returncode"],
        "wall_seconds": result["seconds"],
        "gpu_memory_peak_mib": result["gpu_memory_peak_mib"],
        "raw": out,
    }
    for label in labels:
        data[label] = parse_number(label, out)
    return data


def make_prompt_file(tokenizer_path: Path, target_tokens: int, out_path: Path) -> int:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    unit = (
        "This is a profiling prompt for qfast long context. "
        "It repeats stable technical text about KV cache, prompt cache, "
        "INT4 GEMV, attention latency, and local long-running agent sessions.\n"
    )
    text = unit
    while len(tokenizer.encode(text).ids) < target_tokens:
        text += unit
    ids = tokenizer.encode(text).ids[:target_tokens]
    # Decode back to valid text near the target length.
    text = tokenizer.decode(ids)
    out_path.write_text(text, encoding="utf-8")
    return len(tokenizer.encode(text).ids)


def optional_ncu(command: list[str], *, kernel_name: str, timeout: int) -> dict[str, Any]:
    ncu = shutil.which("ncu")
    if ncu is None:
        return {"available": False, "reason": "ncu not found"}
    metrics = [
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "lts__t_sectors_hit_rate.pct",
        "smsp__warps_active.avg.pct_of_peak_sustained_active",
    ]
    args = [
        ncu,
        "--target-processes",
        "all",
        "--kernel-name-base",
        "function",
        "--kernel-name",
        kernel_name,
        "--metrics",
        ",".join(metrics),
        *command,
    ]
    result = run_monitored(args, timeout=timeout)
    return {
        "available": True,
        "kernel_name": kernel_name,
        "metrics": metrics,
        "returncode": result["returncode"],
        "raw": result["stdout"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile qfast INT4 Qwen hardware behavior.")
    parser.add_argument("--out", default="qfast/profiles/hardware_profile_latest.json")
    parser.add_argument("--quick", action="store_true", help="use short repeats and smaller context lengths")
    parser.add_argument("--ncu", action="store_true", help="run optional Nsight Compute metric captures when ncu is available")
    parser.add_argument("--context-lengths", default=None, help="comma-separated prompt lengths, e.g. 1024,2048,4096")
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    py = sys.executable
    out_path = ROOT / args.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    context_lengths = [1024, 2048] if args.quick else [1024, 2048, 4096, 8192, 16384]
    if args.context_lengths:
        context_lengths = [int(x) for x in args.context_lengths.split(",") if x.strip()]
    repeats = {
        "logits": "3" if args.quick else "10",
        "layer": "20" if args.quick else "128",
        "mlp": "50" if args.quick else "300",
        "proj": "50" if args.quick else "300",
    }

    profile: dict[str, Any] = {
        "created_unix": round(time.time()),
        "python": py,
        "gpu": query_gpu_info(),
        "notes": [
            "Nsight metrics require --ncu and a working ncu install.",
            "Kernel launch count is not inferred here; use nsys for true launch counts.",
            "GPU memory peak is sampled with nvidia-smi around each subprocess.",
        ],
    }

    endpoint = run_py(
        "qfast/bench/bench_session_generate.py",
        "--prompt-file",
        "qfast/bench/long_agent_prompt.txt",
        "--new-tokens",
        str(args.decode_tokens),
        "--max-seq",
        "1024",
        timeout=args.timeout,
    )
    profile["endpoint_generate"] = summarize_endpoint(endpoint)

    ttft = run_py(
        "qfast/bench/bench_prefill_ttft.py",
        "--prompt-file",
        "qfast/bench/long_agent_prompt.txt",
        "--max-seq",
        "1024",
        "--repeat",
        "3" if args.quick else "5",
        timeout=args.timeout,
    )
    profile["endpoint_ttft"] = summarize_endpoint(ttft)

    profile["operators"] = {
        "linear_attention_layer": summarize_latency(
            run_py("qfast/bench/bench_real_linear_layer.py", "--repeat", repeats["layer"], timeout=args.timeout),
            ["ms_per_layer"],
        ),
        "full_attention_layer": summarize_latency(
            run_py("qfast/bench/bench_real_full_layer.py", "--repeat", repeats["layer"], timeout=args.timeout),
            ["ms_per_layer_avg"],
        ),
        "linear_attention_projection_group": summarize_latency(
            run_py("qfast/bench/bench_real_linear_attention_proj.py", "--repeat", repeats["proj"], timeout=args.timeout),
            ["ms_per_projection_group"],
        ),
        "gate_up_down_mlp": summarize_latency(
            run_py("qfast/bench/bench_real_mlp.py", "--repeat", repeats["mlp"], timeout=args.timeout),
            ["ms_per_mlp"],
        ),
        "lm_head_logits": summarize_latency(
            run_py("qfast/bench/bench_logits.py", "--repeat", repeats["logits"], "--logits-blocks", "8192", timeout=args.timeout),
            ["ms_per_logits"],
        ),
    }

    long_context = []
    with tempfile.TemporaryDirectory(prefix="qfast_profile_") as tmp:
        tmp_path = Path(tmp)
        for length in context_lengths:
            prompt_path = tmp_path / f"prompt_{length}.txt"
            actual_len = make_prompt_file(ROOT / "models" / "Qwen3.5-4B" / "tokenizer.json", length, prompt_path)
            max_seq = max(actual_len + args.decode_tokens + 16, length + args.decode_tokens + 16)
            ttft_result = run_py(
                "qfast/bench/bench_prefill_ttft.py",
                "--prompt-file",
                str(prompt_path),
                "--max-seq",
                str(max_seq),
                "--repeat",
                "1",
                timeout=args.timeout,
            )
            gen_result = run_py(
                "qfast/bench/bench_session_generate.py",
                "--prompt-file",
                str(prompt_path),
                "--new-tokens",
                str(min(args.decode_tokens, 64 if args.quick else args.decode_tokens)),
                "--max-seq",
                str(max_seq),
                timeout=args.timeout,
            )
            long_context.append(
                {
                    "target_prompt_tokens": length,
                    "actual_prompt_tokens": actual_len,
                    "max_seq": max_seq,
                    "ttft": summarize_endpoint(ttft_result),
                    "generate": summarize_endpoint(gen_result),
                }
            )
    profile["long_context"] = long_context

    if args.ncu:
        profile["ncu"] = {
            "int4_tile8x64_gemv": optional_ncu(
                [py, "qfast/bench/bench_int4_tile8x64_gemv.py", "--repeat", "5"],
                kernel_name="qfast_int4_tile8x64_gemv_kernel",
                timeout=args.timeout,
            ),
            "logits": optional_ncu(
                [py, "qfast/bench/bench_logits.py", "--repeat", "2", "--logits-blocks", "8192"],
                kernel_name="qfast_bf16_blockmax_kernel",
                timeout=args.timeout,
            ),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2, sort_keys=True), encoding="utf-8")
    print("mode: qfast-hardware-profile")
    print("profile_path:", out_path)
    print("endpoint_generate_tps:", profile["endpoint_generate"].get("generate_tokens_per_second"))
    print("endpoint_ttft_seconds:", profile["endpoint_ttft"].get("ttft_seconds_mean"))
    for name, item in profile["operators"].items():
        compact = {k: v for k, v in item.items() if k.startswith("ms_") or k == "gpu_memory_peak_mib"}
        print("operator:", name, json.dumps(compact, sort_keys=True))
    for item in long_context:
        print(
            "context:",
            item["actual_prompt_tokens"],
            "ttft:",
            item["ttft"].get("ttft_seconds_mean"),
            "tps:",
            item["generate"].get("generate_tokens_per_second"),
            "mem_mib:",
            item["generate"].get("gpu_memory_peak_mib"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
