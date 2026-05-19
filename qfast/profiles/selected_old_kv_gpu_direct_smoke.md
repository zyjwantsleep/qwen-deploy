# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `1024`
- seq_len_after_decode: `1025`
- status_counts: `{'quantized_candidate': 8, 'recent_raw': 16}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.00018219187040813267, 'min_gpu_int8_scratch_cosine': 0.9999997019767761, 'max_recent_only_mean_abs': 0.035485345870256424, 'mean_gpu_gather_ms_per_kernel': 0.15978399945500618, 'mean_gpu_int8_scratch_attention_ms_per_kernel': 0.27326166552181047, 'mean_gpu_int8_scratch_gather_plus_attention_ms': 0.4330456649768166, 'mean_gpu_selected_old_int8_direct_attention_ms_per_kernel': 0.287378500312722, 'mean_gpu_raw_selected_recent_attention_ms_per_kernel': 0.3381421677962256, 'mean_gpu_recent_only_attention_ms_per_kernel': 0.17423483222955838, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | scratch full ms | direct ms | direct mean abs | direct cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 512 | 512 | 0.433046 | 0.287379 | 0.000180 | 0.99999982 | 0.035485 |
