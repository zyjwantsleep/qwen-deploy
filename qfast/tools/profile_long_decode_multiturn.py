#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.tools.profile_decode_events import add_names, recommendation, summarize_decode
from qfast.tools.profile_prefill_chunks import load_tokenizer


def parse_ints(text: str) -> list[int]:
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError(f"length must be positive: {value}")
        values.append(value)
    if not values:
        raise ValueError("no targets provided")
    return values


def set_qkvz_grouped_decode(mode: str) -> None:
    if mode == "v1":
        os.environ["QFAST_QKVZ_GROUPED_DECODE"] = "1"
    elif mode == "v2":
        os.environ["QFAST_QKVZ_GROUPED_DECODE"] = "2"
    else:
        os.environ.pop("QFAST_QKVZ_GROUPED_DECODE", None)


def set_mlp_decode_mode(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_MLP_DECODE_MODE", None)
    else:
        os.environ["QFAST_MLP_DECODE_MODE"] = mode


def set_mlp_down_mode(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_MLP_DOWN_MODE", None)
    else:
        os.environ["QFAST_MLP_DOWN_MODE"] = mode


def set_linear_proj_profile(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_LINEAR_PROJ_DECODE_PROFILE", None)
    else:
        os.environ["QFAST_LINEAR_PROJ_DECODE_PROFILE"] = mode


def set_mlp_gate_up_kernel(mode: str) -> None:
    if mode == "default":
        os.environ.pop("QFAST_MLP_GATE_UP_DECODE_KERNEL", None)
    else:
        os.environ["QFAST_MLP_GATE_UP_DECODE_KERNEL"] = mode


def build_text(tokenizer, target_tokens: int, *, prefix: str) -> tuple[str, list[int]]:
    unit = (
        f"{prefix} This benchmark tracks long decode, multi-turn context growth, "
        "full-attention KV length, splitseq routing, MLP INT4 cost, "
        "linear-attention projection, and stable session reuse.\n"
    )
    text = unit
    while len(tokenizer.encode(text).ids) < target_tokens:
        text += unit
    ids = tokenizer.encode(text).ids[:target_tokens]
    text = tokenizer.decode(ids)
    return text, list(tokenizer.encode(text).ids)


def chat_user_ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n").ids)


def chat_assistant_suffix_ids(tokenizer) -> list[int]:
    return list(tokenizer.encode("<|im_end|>\n").ids)


def smi_memory() -> dict[str, int] | None:
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    except Exception:
        return None
    total, used, free = [int(item.strip()) for item in out.split(",")]
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def select_milestone(rows: list[dict[str, Any]], target: int) -> dict[str, Any] | None:
    for row in rows:
        if int(row["kv_len_before"]) >= int(target):
            result = dict(row)
            result["reached_target"] = True
            result["seq_overshoot"] = int(row["kv_len_before"]) - int(target)
            return result
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile long-decode multi-turn qfast sessions.")
    parser.add_argument("--model-dir", default="models/Qwen3.5-4B")
    parser.add_argument("--qfast-path", default="qfast/qwen35_4b.qfast")
    parser.add_argument("--targets", default="8192,16384,24576")
    parser.add_argument("--initial-prompt-tokens", type=int, default=256)
    parser.add_argument("--user-turn-tokens", type=int, default=64)
    parser.add_argument("--assistant-turn-tokens", type=int, default=128)
    parser.add_argument("--max-turns", type=int, default=128)
    parser.add_argument("--max-seq-margin", type=int, default=512)
    parser.add_argument("--kv-cache-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--graph-argmax", action="store_true")
    parser.add_argument("--qkvz-grouped-decode", choices=["off", "v1", "v2"], default="off")
    parser.add_argument("--mlp-decode-mode", choices=["default", "fused", "split"], default="default")
    parser.add_argument("--mlp-down-mode", choices=["default", "fused", "split"], default="default")
    parser.add_argument("--linear-proj-profile", choices=["default", "split"], default="default")
    parser.add_argument("--mlp-gate-up-kernel", choices=["default", "sharedx", "fastsilu"], default="default")
    parser.add_argument("--out", default="qfast/profiles/long_decode_multiturn_latest.json")
    args = parser.parse_args()

    targets = parse_ints(args.targets)
    set_qkvz_grouped_decode(args.qkvz_grouped_decode)
    set_mlp_decode_mode(args.mlp_decode_mode)
    set_mlp_down_mode(args.mlp_down_mode)
    set_linear_proj_profile(args.linear_proj_profile)
    set_mlp_gate_up_kernel(args.mlp_gate_up_kernel)

    model_dir = Path(args.model_dir)
    tokenizer = load_tokenizer(model_dir)
    initial_text, initial_ids = build_text(tokenizer, args.initial_prompt_tokens, prefix="system")
    user_text, user_ids = build_text(tokenizer, args.user_turn_tokens, prefix="user")
    initial_chat_ids = chat_user_ids(tokenizer, initial_text)
    user_chat_ids = chat_user_ids(tokenizer, user_text)
    suffix_ids = chat_assistant_suffix_ids(tokenizer)
    max_seq = max(targets) + args.max_seq_margin
    if len(initial_chat_ids) + len(user_chat_ids) + len(suffix_ids) + args.assistant_turn_tokens >= max_seq:
        raise SystemExit("max_seq too small for initial/user/suffix layout")

    runtime = QFastRuntime(
        model_dir=model_dir,
        qfast_path=args.qfast_path,
        max_seq=max_seq,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    turn_rows: list[dict[str, Any]] = []
    milestone_rows: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    try:
        session = QFastSession(runtime)
        session.prefill_ids(initial_chat_ids)
        completed_targets: set[int] = set()

        for turn_index in range(1, args.max_turns + 1):
            if session.remaining_tokens < len(user_chat_ids) + len(suffix_ids) + args.assistant_turn_tokens:
                break

            try:
                session.append_tokens(user_chat_ids, sync_cpp=True)
            except Exception as exc:
                failure = {
                    "stage": "append_user",
                    "turn_index": turn_index,
                    "seq_len": session.seq_len,
                    "remaining_tokens": session.remaining_tokens,
                    "error": str(exc),
                    "nvidia_smi": smi_memory(),
                    "decode_strategy": runtime.decode_strategy_snapshot(
                        use_graph=bool(args.graph_argmax),
                        batch=1,
                        q_len=1,
                    ),
                }
                break
            kv_len_before = session.seq_len
            strategy_before = runtime.decode_strategy_snapshot(
                use_graph=bool(args.graph_argmax),
                batch=1,
                q_len=1,
            )

            runtime.prefill_profile_reset()
            runtime.splitseq_reset_hit_count()
            runtime.prefill_profile_enable(True)
            start = time.perf_counter()
            try:
                new_ids = session.generate_argmax_fast(args.assistant_turn_tokens, use_graph=bool(args.graph_argmax))
                seconds = time.perf_counter() - start
            except Exception as exc:
                runtime.prefill_profile_enable(False)
                failure = {
                    "stage": "generate_assistant",
                    "turn_index": turn_index,
                    "kv_len_before": kv_len_before,
                    "seq_len": session.seq_len,
                    "remaining_tokens": session.remaining_tokens,
                    "error": str(exc),
                    "nvidia_smi": smi_memory(),
                    "decode_strategy": strategy_before,
                }
                break
            runtime.prefill_profile_enable(False)

            records = add_names(runtime.prefill_profile_records())
            summary = summarize_decode(records, len(new_ids))
            turn_row = {
                "turn_index": turn_index,
                "kv_len_before": kv_len_before,
                "kv_len_after": session.seq_len,
                "assistant_tokens": len(new_ids),
                "decode_strategy": strategy_before,
                "wall_seconds": seconds,
                "wall_ms_per_token": seconds * 1000 / len(new_ids) if new_ids else None,
                "wall_tokens_per_second": len(new_ids) / seconds if seconds > 0 else None,
                "event_measured_ms_per_token": summary["measured_ms_per_token"],
                "splitseq_hit_count": runtime.splitseq_hit_count(),
                "first_generated_ids": new_ids[:8],
                "last_generated_ids": new_ids[-8:],
                "top_event_ops": summary["by_op"][:8],
                "kernel_launch_estimate_top": summary["kernel_launch_estimate_by_op"][:8],
                "recommendation": recommendation(summary),
            }
            turn_rows.append(turn_row)

            for target in targets:
                if target in completed_targets:
                    continue
                if kv_len_before >= target:
                    milestone = dict(turn_row)
                    milestone["target_seq"] = target
                    milestone["seq_overshoot"] = kv_len_before - target
                    milestone["reached_target"] = True
                    milestone_rows.append(milestone)
                    completed_targets.add(target)

            if session.remaining_tokens <= len(suffix_ids):
                break
            try:
                session.append_tokens(suffix_ids, sync_cpp=True)
            except Exception as exc:
                failure = {
                    "stage": "append_assistant_suffix",
                    "turn_index": turn_index,
                    "seq_len": session.seq_len,
                    "remaining_tokens": session.remaining_tokens,
                    "error": str(exc),
                    "nvidia_smi": smi_memory(),
                    "decode_strategy": runtime.decode_strategy_snapshot(
                        use_graph=bool(args.graph_argmax),
                        batch=1,
                        q_len=1,
                    ),
                }
                break

            if len(completed_targets) == len(targets):
                break
    finally:
        final_smi = smi_memory()
        runtime.close()

    for target in targets:
        if target in completed_targets:
            continue
        row = select_milestone(turn_rows, target)
        if row is not None:
            milestone = dict(row)
            milestone["target_seq"] = target
            milestone_rows.append(milestone)
        else:
            milestone_rows.append(
                {
                    "target_seq": target,
                    "reached_target": False,
                    "kv_len_before": turn_rows[-1]["kv_len_before"] if turn_rows else 0,
                    "kv_len_after": turn_rows[-1]["kv_len_after"] if turn_rows else 0,
                    "assistant_tokens": turn_rows[-1]["assistant_tokens"] if turn_rows else 0,
                    "wall_ms_per_token": None,
                    "event_measured_ms_per_token": None,
                    "splitseq_hit_count": None,
                }
            )

    milestone_rows.sort(key=lambda row: int(row["target_seq"]))

    result = {
        "mode": "qfast-long-decode-multiturn-profile",
        "targets": targets,
        "initial_prompt_tokens": len(initial_ids),
        "user_turn_tokens": len(user_ids),
        "assistant_turn_tokens": args.assistant_turn_tokens,
        "max_turns": args.max_turns,
        "max_seq": max_seq,
        "kv_cache_dtype": args.kv_cache_dtype,
        "graph_argmax": bool(args.graph_argmax),
        "qkvz_grouped_decode": args.qkvz_grouped_decode,
        "mlp_decode_mode": args.mlp_decode_mode,
        "mlp_down_mode": args.mlp_down_mode,
        "linear_proj_profile": args.linear_proj_profile,
        "mlp_gate_up_kernel": args.mlp_gate_up_kernel,
        "nvidia_smi_before": smi_memory(),
        "nvidia_smi_after_run_before_close": final_smi,
        "failure": failure,
        "turns": turn_rows,
        "milestones": milestone_rows,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("mode:", result["mode"])
    print("profile_path:", out_path)
    print("targets:", ",".join(str(item) for item in targets))
    print("turns:", len(turn_rows))
    print("milestones:", len(milestone_rows))
    if failure is not None:
        print("failure_stage:", failure.get("stage"))
        print("failure_error:", failure.get("error"))
    for row in milestone_rows:
        if row.get("reached_target"):
            print(
                f"target={row['target_seq']} kv_len_before={row['kv_len_before']} "
                f"wall_ms/token={row['wall_ms_per_token']:.6f} "
                f"event_ms/token={row['event_measured_ms_per_token']:.6f} "
                f"splitseq_hits={row['splitseq_hit_count']}"
            )
        else:
            print(
                f"target={row['target_seq']} not_reached kv_len_before={row['kv_len_before']} "
                f"last_turn_ms/token={row['wall_ms_per_token']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
