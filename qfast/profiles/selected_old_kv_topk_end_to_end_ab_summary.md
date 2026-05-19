# selected old KV top-k end-to-end A/B

固定设置：

- recent window: `2048`
- question: `old_fact`
- generated cap: `16`
- modes: `retrieved_text`, `selected_scratch`, `retrieved_plus_selected_scratch`

重要边界：

- `selected_scratch` 是真实 decode-time old-KV read candidate，但仍走 scratch-gather。
- direct-read kernel 目前仍是 profile-only，尚未安全接入 full-layer decode 生成路径。
- 所以下表是端到端 runtime A/B，不是 direct-read 端到端最终结果。

| top-k | mode | prompt tokens | ms/token | answer hits | old INT8 MiB | BF16 equivalent MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | retrieved_text | 3023 | 26.575 | 2/2 | 0.0 | 0.0 |
| 1 | selected_scratch | 5774 | 29.101 | 1/2 | 32.5 | 64.0 |
| 1 | retrieved_plus_selected_scratch | 7330 | 29.784 | 2/2 | 32.5 | 64.0 |
| 2 | retrieved_text | 3851 | 26.943 | 2/2 | 0.0 | 0.0 |
| 2 | selected_scratch | 5774 | 29.033 | 1/2 | 97.5 | 192.0 |
| 2 | retrieved_plus_selected_scratch | 8158 | 30.251 | 2/2 | 97.5 | 192.0 |
| 4 | retrieved_text | 4796 | 27.323 | 2/2 | 0.0 | 0.0 |
| 4 | selected_scratch | 5774 | 29.031 | 1/2 | 162.5 | 320.0 |
| 4 | retrieved_plus_selected_scratch | OOM/capacity | - | failed | - | - |

结论：

- `retrieved_text` 仍然是当前默认最稳候选。
- `selected_scratch` 端到端能跑，但这轮生成 cap 太短，答案在负责人字段处截断，所以只命中 `1/2`。
- `retrieved_plus_selected_scratch` 可以答对，但 prompt/KV 容量压力明显，top-4 已经失败。
- top-1/top-2 比 top-4 更适合作为继续研究的 selected-old KV 档位。
- 下一步如果要做真正 direct-read 端到端，必须先把 full-layer decode 中的 attention 子路径拆出来，让 direct-read kernel 产出的 gated 向量继续走 o_proj/residual/MLP。
