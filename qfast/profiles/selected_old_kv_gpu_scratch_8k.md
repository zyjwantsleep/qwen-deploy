# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `8192`
- seq_len_after_decode: `8194`
- status_counts: `{'quantized_candidate': 72, 'recent_raw': 40, 'spilled': 24}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.0001899701455840841, 'min_gpu_int8_scratch_cosine': 0.9999997019767761, 'max_recent_only_mean_abs': 0.06397716701030731, 'mean_gpu_gather_ms_per_kernel': 0.2637490584068777, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | GPU gather ms | int8 mean abs | int8 cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1024 | 1024 | 0.243714 | 0.000190 | 0.99999982 | 0.030529 |
| 7 | 1024 | 1024 | 0.272843 | 0.000190 | 0.99999970 | 0.044586 |
| 11 | 1024 | 1024 | 0.268312 | 0.000138 | 0.99999982 | 0.048328 |
| 15 | 1024 | 1024 | 0.270127 | 0.000173 | 0.99999970 | 0.063977 |
