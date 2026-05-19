# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `8192`
- seq_len_after_decode: `8194`
- status_counts: `{'quantized_candidate': 72, 'recent_raw': 40, 'spilled': 24}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.0001899701455840841, 'min_gpu_int8_scratch_cosine': 0.9999997019767761, 'max_recent_only_mean_abs': 0.06397716701030731, 'mean_gpu_gather_ms_per_kernel': 0.3938988756999607, 'mean_gpu_int8_scratch_attention_ms_per_kernel': 0.5403789176246694, 'mean_gpu_int8_scratch_gather_plus_attention_ms': 0.93427779332463, 'mean_gpu_selected_old_int8_direct_attention_ms_per_kernel': 0.6207017504493707, 'mean_gpu_raw_selected_recent_attention_ms_per_kernel': 0.6178729593860529, 'mean_gpu_recent_only_attention_ms_per_kernel': 0.2868221654352965, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | scratch full ms | direct ms | direct mean abs | direct cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1024 | 1024 | 0.913253 | 0.620970 | 0.000188 | 0.99999982 | 0.030529 |
| 7 | 1024 | 1024 | 0.913965 | 0.621578 | 0.000186 | 0.99999976 | 0.044586 |
| 11 | 1024 | 1024 | 0.911787 | 0.623313 | 0.000135 | 0.99999988 | 0.048328 |
| 15 | 1024 | 1024 | 0.998106 | 0.616946 | 0.000170 | 0.99999988 | 0.063977 |
