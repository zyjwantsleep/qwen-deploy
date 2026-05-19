# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `8192`
- seq_len_after_decode: `8194`
- status_counts: `{'quantized_candidate': 72, 'recent_raw': 40, 'spilled': 24}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.0001899701455840841, 'min_gpu_int8_scratch_cosine': 0.9999997019767761, 'max_recent_only_mean_abs': 0.06397716701030731, 'mean_gpu_gather_ms_per_kernel': 0.36848833406111225, 'mean_gpu_int8_scratch_attention_ms_per_kernel': 0.5142637492099311, 'mean_gpu_int8_scratch_gather_plus_attention_ms': 0.8827520832710433, 'mean_gpu_raw_selected_recent_attention_ms_per_kernel': 0.5756864587359208, 'mean_gpu_recent_only_attention_ms_per_kernel': 0.2997855832897282, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | gather ms | int8 attn ms | full ms | int8 mean abs | int8 cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1024 | 1024 | 0.348253 | 0.512140 | 0.860392 | 0.000190 | 0.99999988 | 0.030529 |
| 7 | 1024 | 1024 | 0.374887 | 0.522762 | 0.897649 | 0.000190 | 0.99999970 | 0.044586 |
| 11 | 1024 | 1024 | 0.375503 | 0.511717 | 0.887220 | 0.000138 | 0.99999994 | 0.048328 |
| 15 | 1024 | 1024 | 0.375311 | 0.510437 | 0.885748 | 0.000173 | 0.99999988 | 0.063977 |
