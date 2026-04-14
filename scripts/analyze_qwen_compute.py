import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time

import torch
from openpyxl import Workbook
from openpyxl.styles import Font
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


MODEL_PATHS = {
    "base": "/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B",
    "awq": "/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B-AWQ-4bit",
}
DEFAULT_MODEL_VARIANT = "base"
DEFAULT_PROMPT = "\u8bf7\u7528\u4e09\u53e5\u8bdd\u4ecb\u7ecd\u4ec0\u4e48\u662f\u5927\u8bed\u8a00\u6a21\u578b\u3002"
DEFAULT_OUTPUT = "qwen_compute_analysis.xlsx"
DEFAULT_AWQ_OUTPUT = "qwen_compute_analysis_awq.xlsx"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@dataclass
class LayerStepSummary:
    mode: str
    phase: str
    step_index: int
    layer_index: int
    layer_type: str
    query_len: int
    kv_len: int
    hidden_shape: str
    cache_increment_bytes: int
    cache_total_bytes: int
    projection_flops: int
    mixing_flops: int
    norm_flops: int
    total_flops: int


@dataclass
class StepSummary:
    mode: str
    phase: str
    step_index: int
    batch_size: int
    query_len: int
    kv_len: int
    hidden_size: int
    elapsed_seconds: float
    total_cache_increment_bytes: int
    total_cache_bytes: int
    total_flops: int
    generated_token_id: int | None = None
    generated_token_text: str | None = None
    layers: list[LayerStepSummary] | None = None


@dataclass
class RunResult:
    mode: str
    prompt: str
    enable_thinking: bool
    prompt_length: int
    generated_text: str
    steps: list[StepSummary]


def linear_flops(tokens: int, in_features: int, out_features: int, batch_size: int) -> int:
    return 2 * batch_size * tokens * in_features * out_features


def rmsnorm_flops(tokens: int, hidden_size: int, batch_size: int) -> int:
    return 5 * batch_size * tokens * hidden_size


def get_text_config(model):
    return getattr(model.config, "text_config", model.config)


def infer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise RuntimeError("Cannot find text decoder layers on the loaded model.")


def estimate_self_attn_layer(layer, batch_size: int, query_len: int, kv_len: int, hidden_size: int, head_dim: int, dtype: torch.dtype):
    attn = layer.self_attn
    q_proj = attn.q_proj
    k_proj = attn.k_proj
    v_proj = attn.v_proj
    o_proj = attn.o_proj

    num_heads = q_proj.out_features // head_dim
    num_kv_heads = k_proj.out_features // head_dim
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()

    projection_flops = (
        linear_flops(query_len, q_proj.in_features, q_proj.out_features, batch_size)
        + linear_flops(query_len, k_proj.in_features, k_proj.out_features, batch_size)
        + linear_flops(query_len, v_proj.in_features, v_proj.out_features, batch_size)
        + linear_flops(query_len, o_proj.in_features, o_proj.out_features, batch_size)
    )
    attn_scores = 2 * batch_size * num_heads * query_len * kv_len * head_dim
    attn_reduce = 2 * batch_size * num_heads * query_len * kv_len * head_dim
    mixing_flops = attn_scores + attn_reduce
    norm_flops = 2 * rmsnorm_flops(query_len, hidden_size, batch_size)

    cache_increment_bytes = 2 * batch_size * query_len * num_kv_heads * head_dim * bytes_per_elem
    cache_total_bytes = 2 * batch_size * kv_len * num_kv_heads * head_dim * bytes_per_elem

    return projection_flops, mixing_flops, norm_flops, cache_increment_bytes, cache_total_bytes


def estimate_linear_attn_layer(layer, batch_size: int, query_len: int, kv_len: int, hidden_size: int, head_dim: int):
    linear_attn = layer.linear_attn
    in_proj_qkv = linear_attn.in_proj_qkv
    in_proj_z = linear_attn.in_proj_z
    in_proj_b = linear_attn.in_proj_b
    in_proj_a = linear_attn.in_proj_a
    out_proj = linear_attn.out_proj
    conv1d = linear_attn.conv1d

    projection_flops = (
        linear_flops(query_len, in_proj_qkv.in_features, in_proj_qkv.out_features, batch_size)
        + linear_flops(query_len, in_proj_z.in_features, in_proj_z.out_features, batch_size)
        + linear_flops(query_len, in_proj_b.in_features, in_proj_b.out_features, batch_size)
        + linear_flops(query_len, in_proj_a.in_features, in_proj_a.out_features, batch_size)
        + linear_flops(query_len, out_proj.in_features, out_proj.out_features, batch_size)
    )

    channels = conv1d.in_channels
    kernel = conv1d.kernel_size[0]
    depthwise_conv_flops = 2 * batch_size * query_len * channels * kernel
    recurrent_mix_flops = 2 * batch_size * query_len * kv_len * head_dim
    mixing_flops = depthwise_conv_flops + recurrent_mix_flops
    norm_flops = 2 * rmsnorm_flops(query_len, hidden_size, batch_size)

    return projection_flops, mixing_flops, norm_flops, 0, 0


def estimate_mlp_flops(layer, batch_size: int, query_len: int):
    mlp = layer.mlp
    return (
        linear_flops(query_len, mlp.gate_proj.in_features, mlp.gate_proj.out_features, batch_size)
        + linear_flops(query_len, mlp.up_proj.in_features, mlp.up_proj.out_features, batch_size)
        + linear_flops(query_len, mlp.down_proj.in_features, mlp.down_proj.out_features, batch_size)
    )


def estimate_step(model, layers, mode: str, batch_size: int, query_len: int, kv_len: int, phase: str, step_index: int, elapsed_seconds: float, generated_token_id=None, generated_token_text=None):
    text_config = get_text_config(model)
    hidden_size = text_config.hidden_size
    head_dim = text_config.head_dim

    per_layer = []
    total_cache_increment = 0
    total_cache_bytes = 0
    total_flops = 0

    for layer_index, layer in enumerate(layers):
        if hasattr(layer, "self_attn"):
            layer_type = "self_attn"
            projection_flops, mixing_flops, norm_flops, cache_increment_bytes, cache_total_bytes = estimate_self_attn_layer(
                layer, batch_size, query_len, kv_len, hidden_size, head_dim, model.dtype
            )
        elif hasattr(layer, "linear_attn"):
            layer_type = "linear_attn"
            projection_flops, mixing_flops, norm_flops, cache_increment_bytes, cache_total_bytes = estimate_linear_attn_layer(
                layer, batch_size, query_len, kv_len, hidden_size, head_dim
            )
        else:
            raise RuntimeError(f"Unsupported layer structure at index {layer_index}.")

        mlp_flops = estimate_mlp_flops(layer, batch_size, query_len)
        layer_total = projection_flops + mixing_flops + norm_flops + mlp_flops
        total_cache_increment += cache_increment_bytes
        total_cache_bytes += cache_total_bytes
        total_flops += layer_total

        per_layer.append(
            LayerStepSummary(
                mode=mode,
                phase=phase,
                step_index=step_index,
                layer_index=layer_index,
                layer_type=layer_type,
                query_len=query_len,
                kv_len=kv_len,
                hidden_shape=f"[{batch_size}, {query_len}, {hidden_size}]",
                cache_increment_bytes=cache_increment_bytes,
                cache_total_bytes=cache_total_bytes,
                projection_flops=projection_flops + mlp_flops,
                mixing_flops=mixing_flops,
                norm_flops=norm_flops,
                total_flops=layer_total,
            )
        )

    lm_head = getattr(model, "lm_head")
    total_flops += linear_flops(query_len, lm_head.in_features, lm_head.out_features, batch_size)

    return StepSummary(
        mode=mode,
        phase=phase,
        step_index=step_index,
        batch_size=batch_size,
        query_len=query_len,
        kv_len=kv_len,
        hidden_size=hidden_size,
        elapsed_seconds=elapsed_seconds,
        total_cache_increment_bytes=total_cache_increment,
        total_cache_bytes=total_cache_bytes,
        total_flops=total_flops,
        generated_token_id=generated_token_id,
        generated_token_text=generated_token_text,
        layers=per_layer,
    )


def build_inputs(processor, prompt: str, enable_thinking: bool):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return processor(text=[text], return_tensors="pt")


def should_stop(token_id: int, eos_token_ids: set[int]) -> bool:
    return token_id in eos_token_ids if eos_token_ids else False


def autosize(sheet):
    for column_cells in sheet.columns:
        length = 0
        col_letter = column_cells[0].column_letter
        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            if len(value) > length:
                length = len(value)
        sheet.column_dimensions[col_letter].width = min(max(length + 2, 12), 48)


def write_sheet(ws, headers, rows):
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in rows:
        ws.append(row)
    autosize(ws)
    ws.freeze_panes = "A2"



def safe_divide(numerator: float, denominator: float) -> float:    return numerator / denominator if denominator > 0 else 0.0


def summarize_run_metrics(result: RunResult):
    prefill_elapsed_seconds = sum(step.elapsed_seconds for step in result.steps if step.phase == "prefill")
    decode_steps = [step for step in result.steps if step.phase == "decode"]
    decode_elapsed_seconds = sum(step.elapsed_seconds for step in decode_steps)
    total_elapsed_seconds = prefill_elapsed_seconds + decode_elapsed_seconds
    generated_tokens = len(decode_steps)

    return {
        "generated_tokens": generated_tokens,
        "prefill_tokens_per_second": safe_divide(result.prompt_length, prefill_elapsed_seconds),
        "decode_tokens_per_second": safe_divide(generated_tokens, decode_elapsed_seconds),
        "overall_tokens_per_second": safe_divide(generated_tokens, total_elapsed_seconds),
    }


def run_mode(model, processor, layers, prompt: str, enable_thinking: bool, max_new_tokens: int | None) -> RunResult:
    mode = "thinking" if enable_thinking else "non_thinking"
    inputs = build_inputs(processor, prompt, enable_thinking)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    batch_size = inputs["input_ids"].shape[0]
    prompt_len = inputs["input_ids"].shape[1]
    eos_token_ids = set()
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None and generation_config.eos_token_id is not None:
        eos = generation_config.eos_token_id
        if isinstance(eos, int):
            eos_token_ids.add(eos)
        else:
            eos_token_ids.update(eos)
    tokenizer_eos = getattr(processor.tokenizer, "eos_token_id", None)
    if tokenizer_eos is not None:
        eos_token_ids.add(int(tokenizer_eos))

    steps = []

    # Run one untimed prefill first so AWQ decompression / runtime warmup does
    # not inflate the recorded prefill latency in the export.
    with torch.inference_mode():
        _ = model(**inputs, use_cache=True, return_dict=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_start = time.perf_counter()
    with torch.inference_mode():
        outputs = model(**inputs, use_cache=True, return_dict=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_elapsed = time.perf_counter() - prefill_start
    steps.append(estimate_step(model, layers, mode, batch_size, prompt_len, prompt_len, "prefill", 0, prefill_elapsed))

    past_key_values = outputs.past_key_values
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    total_kv_len = prompt_len
    generated = [next_token]
    step_idx = 1

    while True:
        decode_start = time.perf_counter()
        with torch.inference_mode():
            outputs = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True, return_dict=True)
        decode_elapsed = time.perf_counter() - decode_start
        total_kv_len += 1
        token_id = int(next_token.item())
        token_text = processor.tokenizer.decode([token_id], skip_special_tokens=False)
        steps.append(
            estimate_step(
                model,
                layers,
                mode,
                batch_size,
                1,
                total_kv_len,
                "decode",
                step_idx,
                decode_elapsed,
                generated_token_id=token_id,
                generated_token_text=token_text,
            )
        )

        if should_stop(token_id, eos_token_ids):
            break
        if max_new_tokens is not None and step_idx >= max_new_tokens:
            break

        past_key_values = outputs.past_key_values
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)
        step_idx += 1

    generated_text = processor.batch_decode(torch.cat(generated, dim=1), skip_special_tokens=True)[0]
    return RunResult(
        mode=mode,
        prompt=prompt,
        enable_thinking=enable_thinking,
        prompt_length=prompt_len,
        generated_text=generated_text,
        steps=steps,
    )
def export_excel(output_path: Path, model_path: str, model, results: list[RunResult]):
    layers = infer_layers(model)
    text_config = get_text_config(model)
    wb = Workbook()

    ws_summary = wb.active
    ws_summary.title = "\u6c47\u603b\u4fe1\u606f"
    summary_rows = [
        ["created_at", datetime.now().isoformat(timespec="seconds")],
        ["model_path", model_path],
        ["model_type", model.config.model_type],
        ["text_hidden_size", text_config.hidden_size],
        ["num_layers", len(layers)],
        ["num_attention_heads", text_config.num_attention_heads],
        ["num_key_value_heads", text_config.num_key_value_heads],
        ["head_dim", text_config.head_dim],
        ["intermediate_size", text_config.intermediate_size],
        ["dtype", str(model.dtype).replace("torch.", "")],
    ]
    write_sheet(ws_summary, ["\u5b57\u6bb5", "\u503c"], summary_rows)

    ws_overview = wb.create_sheet("\u603b\u89c8")
    overview_rows = []
    for result in results:
        total_elapsed_seconds = sum(step.elapsed_seconds for step in result.steps)
        total_flops = sum(step.total_flops for step in result.steps)
        final_cache_bytes = result.steps[-1].total_cache_bytes if result.steps else 0
        prefill_steps = sum(1 for step in result.steps if step.phase == "prefill")
        decode_steps = sum(1 for step in result.steps if step.phase == "decode")
        generated_preview = result.generated_text.replace("\n", " ").strip()
        if len(generated_preview) > 120:
            generated_preview = generated_preview[:117] + "..."
        overview_rows.append([
            result.mode,
            result.enable_thinking,
            result.prompt_length,
            prefill_steps,
            decode_steps,
            len(result.steps),
            total_elapsed_seconds,
            total_flops,
            final_cache_bytes,
            generated_preview,
        ])
    write_sheet(
        ws_overview,
        [
            "\u6a21\u5f0f",
            "\u662f\u5426\u601d\u8003",
            "\u63d0\u793a\u8bcd\u957f\u5ea6",
            "Prefill\u6b65\u6570",
            "Decode\u6b65\u6570",
            "\u603b\u6b65\u6570",
            "\u603b\u8017\u65f6(\u79d2)",
            "\u603bFLOPs",
            "\u6700\u7ec8Cache\u5b57\u8282\u6570",
            "\u751f\u6210\u5185\u5bb9\u9884\u89c8",
        ],
        overview_rows,
    )

    ws_runs = wb.create_sheet("\u8fd0\u884c\u7ed3\u679c")
    run_rows = []
    for result in results:
        metrics = summarize_run_metrics(result)
        run_rows.append([
            result.mode,
            result.enable_thinking,
            result.prompt,
            result.prompt_length,
            metrics["generated_tokens"],
            metrics["prefill_tokens_per_second"],
            metrics["decode_tokens_per_second"],
            metrics["overall_tokens_per_second"],
            len(result.steps),
            result.generated_text,
        ])
    write_sheet(
        ws_runs,
        [
            "\u6a21\u5f0f",
            "\u662f\u5426\u601d\u8003",
            "\u63d0\u793a\u8bcd",
            "\u63d0\u793a\u8bcd\u957f\u5ea6",
            "\u751f\u6210Token\u6570",
            "Prefill token/s",
            "Decode token/s",
            "Overall token/s",
            "\u8bb0\u5f55\u6b65\u6570",
            "\u751f\u6210\u6587\u672c",
        ],
        run_rows,
    )

    ws_steps = wb.create_sheet("\u9010\u6b65\u7edf\u8ba1")
    step_rows = []
    for result in results:
        for step in result.steps:
            step_rows.append([
                step.mode,
                step.phase,
                step.step_index,
                step.batch_size,
                step.query_len,
                step.kv_len,
                step.hidden_size,
                step.elapsed_seconds,
                step.total_cache_increment_bytes,
                step.total_cache_bytes,
                step.total_flops,
                step.generated_token_id,
                step.generated_token_text,
            ])
    write_sheet(
        ws_steps,
        [
            "\u6a21\u5f0f",
            "\u9636\u6bb5",
            "\u6b65\u5e8f\u53f7",
            "Batch\u5927\u5c0f",
            "Query\u957f\u5ea6",
            "KV\u957f\u5ea6",
            "Hidden\u5927\u5c0f",
            "\u8017\u65f6(\u79d2)",
            "Cache\u589e\u91cf\u5b57\u8282\u6570",
            "Cache\u603b\u5b57\u8282\u6570",
            "\u603bFLOPs",
            "\u751f\u6210Token ID",
            "\u751f\u6210Token\u6587\u672c",
        ],
        step_rows,
    )

    ws_layers = wb.create_sheet("\u9010\u5c42\u7edf\u8ba1")
    layer_rows = []
    for result in results:
        for step in result.steps:
            for layer in step.layers or []:
                layer_rows.append([
                    layer.mode,
                    layer.phase,
                    layer.step_index,
                    layer.layer_index,
                    layer.layer_type,
                    layer.query_len,
                    layer.kv_len,
                    layer.hidden_shape,
                    layer.cache_increment_bytes,
                    layer.cache_total_bytes,
                    layer.projection_flops,
                    layer.mixing_flops,
                    layer.norm_flops,
                    layer.total_flops,
                ])
    write_sheet(
        ws_layers,
        [
            "\u6a21\u5f0f",
            "\u9636\u6bb5",
            "\u6b65\u5e8f\u53f7",
            "\u5c42\u5e8f\u53f7",
            "\u5c42\u7c7b\u578b",
            "Query\u957f\u5ea6",
            "KV\u957f\u5ea6",
            "Hidden\u5f62\u72b6",
            "Cache\u589e\u91cf\u5b57\u8282\u6570",
            "Cache\u603b\u5b57\u8282\u6570",
            "\u6295\u5f71FLOPs",
            "\u6df7\u5408FLOPs",
            "Norm FLOPs",
            "\u603bFLOPs",
        ],
        layer_rows,
    )

    wb.save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Analyze Qwen compute in both thinking and non-thinking modes and export to Excel.")
    parser.add_argument("--model-variant", choices=sorted(MODEL_PATHS), default=DEFAULT_MODEL_VARIANT, help="Select which local model variant to analyze.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Optional explicit output cap. If omitted, decode until EOS.")
    parser.add_argument("--output", default=None, help="Excel output path (.xlsx)")
    args = parser.parse_args()

    model_path = MODEL_PATHS[args.model_variant]
    default_output = DEFAULT_AWQ_OUTPUT if args.model_variant == "awq" else DEFAULT_OUTPUT

    print(f"Using model variant: {args.model_variant}")
    print(f"Resolved model path: {model_path}")
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    print("Loading model...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    layers = infer_layers(model)

    results = []
    for enable_thinking in [False, True]:
        mode = "thinking" if enable_thinking else "non_thinking"
        print(f"Running mode: {mode}")
        results.append(run_mode(model, processor, layers, args.prompt, enable_thinking, args.max_new_tokens))

    output_path = (RESULTS_DIR / default_output) if args.output is None else Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_excel(output_path, model_path, model, results)

    print(f"Excel written to: {output_path}")
    for result in results:
        print(f"Mode={result.mode}, steps={len(result.steps)}, prompt_length={result.prompt_length}, generated_preview={result.generated_text[:80]}")


if __name__ == "__main__":
    main()
