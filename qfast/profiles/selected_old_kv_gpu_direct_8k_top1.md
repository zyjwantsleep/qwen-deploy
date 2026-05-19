# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `8192`
- seq_len_after_decode: `8194`
- status_counts: `{'quantized_candidate': 72, 'recent_raw': 40, 'spilled': 24}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.00015722982061561197, 'min_gpu_int8_scratch_cosine': 0.9999997615814209, 'max_recent_only_mean_abs': 0.07265068590641022, 'mean_gpu_gather_ms_per_kernel': 0.27976454233188025, 'mean_gpu_int8_scratch_attention_ms_per_kernel': 0.40488383334983763, 'mean_gpu_int8_scratch_gather_plus_attention_ms': 0.684648375681718, 'mean_gpu_selected_old_int8_direct_attention_ms_per_kernel': 0.42661579148746875, 'mean_gpu_raw_selected_recent_attention_ms_per_kernel': 0.44883879187788506, 'mean_gpu_recent_only_attention_ms_per_kernel': 0.32845254281710373, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | scratch full ms | direct ms | direct mean abs | direct cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 512 | 1024 | 0.669491 | 0.441799 | 0.000128 | 0.99999982 | 0.035691 |
| 7 | 512 | 1024 | 0.702114 | 0.423795 | 0.000132 | 0.99999994 | 0.052599 |
| 11 | 512 | 1024 | 0.691647 | 0.425318 | 0.000127 | 0.99999994 | 0.051359 |
| 15 | 512 | 1024 | 0.675342 | 0.415551 | 0.000156 | 0.99999982 | 0.072651 |
