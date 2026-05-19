# qfast

`qfast` is the speed-first runtime branch for the local Qwen3.5-4B model.

Current implementation status, measured speed, known gaps, and next steps are
tracked in [`status.md`](status.md).

Operator-level bottleneck classification and optimization triage are tracked in
[`operator_ledger.md`](operator_ledger.md).

Decode routing, default-vs-experimental path rules, and the current DS4-style
state machine are tracked in [`decode_strategy.md`](decode_strategy.md).

Chinese notes for long-conversation runtime direction are tracked in
[`long_conversation_runtime_zh.md`](long_conversation_runtime_zh.md).

Chinese notes for qfast hardware profiling are tracked in
[`hardware_profile_plan_zh.md`](hardware_profile_plan_zh.md).

The goal is not to build a generic vLLM clone. The goal is a fixed-shape,
fixed-model, fixed-GPU inference engine:

- Qwen3.5-4B only at first.
- Batch 1 first.
- INT4 resident weights.
- C++/CUDA owns the decode loop.
- Python is limited to tokenization, packaging, tests, and benchmarks.
- Workspace, KV cache, recurrent state, and small weights stay resident on GPU.

The existing `qwen35/` runtime remains the correctness/reference path. Use it
to validate math. Use `qfast/` to build the high-speed path.

## Phases

1. Pack weights into a kernel-friendly INT4 tiled layout.
2. Load all resident tensors once.
3. Run one-token decode from C++ with CUDA kernels.
4. Compare one-token outputs against `qwen35/`.
5. Add warm generation benchmark.
6. Add prefill batching and KV/cache paging.

## Initial Targets

- Warm decode target: 20+ tok/s first.
- Later target: 40+ tok/s if the INT4 kernels and logits path are good enough.
- Context target: start with 4k/8k, then add paged cache and compression.
