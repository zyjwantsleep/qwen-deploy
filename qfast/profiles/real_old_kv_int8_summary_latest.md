# Real Old KV INT8 Summary

## 8192 Prompt Tokens

- source: `qfast/profiles/real_old_kv_int8_profile_8k_latest.json`
- seq after decode: `8200`
- fill used: `None`

| label | valid blocks | attn mean max | cos min | k mean max | v mean max | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| recent | 24 | 0.004467 | 0.99998617 | 0.017126 | 0.025232 | 0.5078 |
| selected_old | 32 | 0.004499 | 0.99998522 | 0.016843 | 0.025401 | 0.5078 |
| unrelated_old | 24 | 0.009443 | 0.99993718 | 0.016808 | 0.025362 | 0.5078 |

## 16384 Prompt Tokens

- source: `qfast/profiles/real_old_kv_int8_profile_16k_latest.json`
- seq after decode: `16392`
- fill used: `token`

| label | valid blocks | attn mean max | cos min | k mean max | v mean max | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| selected_old | 32 | 0.004499 | 0.99998522 | 0.016844 | 0.025404 | 0.5078 |
| unrelated_old | 16 | 0.004757 | 0.99998271 | 0.017254 | 0.025263 | 0.5078 |
| recent | 0 | n/a | n/a | n/a | n/a | n/a |

## Read

- 8k covers recent, selected_old, and unrelated_old with stable INT8 error.
- 16k selected_old/unrelated_old are stable, but recent blocks in this run were empty because the safe windowed/token fill path did not map physical KV linearly to the final positions.
- Do not build runtime quant from the 16k recent rows until physical KV position mapping is made explicit.
