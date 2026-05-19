# selected old KV GPU scratch profile

- mode: `env-gated-selected-old-kv-gpu-scratch`
- prompt_tokens: `1024`
- seq_len_after_decode: `1025`
- status_counts: `{'quantized_candidate': 8, 'recent_raw': 16}`
- summary: `{'max_gpu_int8_scratch_mean_abs': 0.00018219187040813267, 'min_gpu_int8_scratch_cosine': 0.9999997019767761, 'max_recent_only_mean_abs': 0.035485345870256424, 'mean_gpu_gather_ms_per_kernel': 0.15257549966918305, 'mean_gpu_int8_scratch_attention_ms_per_kernel': 0.2602351669338532, 'mean_gpu_int8_scratch_gather_plus_attention_ms': 0.4128106666030362, 'mean_gpu_raw_selected_recent_attention_ms_per_kernel': 0.2926654973028538, 'mean_gpu_recent_only_attention_ms_per_kernel': 0.16443966645359373, 'mean_old_int8_ratio_vs_bf16': 0.5078125}`

| layer | old tokens | recent tokens | gather ms | int8 attn ms | full ms | int8 mean abs | int8 cosine | recent-only mean abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 512 | 512 | 0.152575 | 0.260235 | 0.412811 | 0.000182 | 0.99999982 | 0.035485 |
