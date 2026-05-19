# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `8192`
- seq_len_after_decode: `8194`
- status_counts: `{'quantized_candidate': 72, 'recent_raw': 40, 'spilled': 24}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.00019581658125389367, 'min_gpu_int8_scratch_cosine': 0.9999997615814209, 'max_recent_only_mean_abs': 0.06414330005645752, 'mean_gpu_gather_ms_per_kernel': 0.5972889575787121, 'mean_gpu_int8_scratch_attention_ms_per_kernel': 1.4062639159722796, 'mean_gpu_int8_scratch_gather_plus_attention_ms': 2.003552873550992, 'mean_gpu_selected_old_int8_direct_attention_ms_per_kernel': 1.3846203740589167, 'mean_gpu_raw_selected_recent_attention_ms_per_kernel': 1.5055925008103563, 'mean_gpu_recent_only_attention_ms_per_kernel': 0.3042352497383642, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | scratch full ms | direct ms | direct mean abs | direct cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2048 | 1024 | 2.022873 | 1.383121 | 0.000194 | 0.99999982 | 0.027500 |
| 7 | 2048 | 1024 | 1.972938 | 1.361077 | 0.000176 | 0.99999994 | 0.040329 |
| 11 | 2048 | 1024 | 1.978330 | 1.392477 | 0.000131 | 0.99999988 | 0.052253 |
| 15 | 2048 | 1024 | 2.040070 | 1.401806 | 0.000168 | 0.99999982 | 0.064143 |
