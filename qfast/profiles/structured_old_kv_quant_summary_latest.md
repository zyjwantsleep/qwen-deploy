# Structured Old KV Quantization Profile

## Scope

This is an offline/env-gated validation step.  It does not change attention,
CUDA kernels, or the default decode path.

Structured retrieval marks old KV blocks as:

- `quantized_candidate`
- `recent_raw`
- `spilled`

Only table-entry physical KV ranges are dumped.  No logical range guessing is
used.

## 8k Profile

Output:

- `qfast/profiles/structured_old_kv_quant_profile_latest.json`

KV status counts:

- `quantized_candidate`: 72
- `recent_raw`: 40
- `spilled`: 24

Sampled attention output error:

| status | layer | logical range | INT8 mean abs | INT8 cosine | FP8 mean abs | FP8 cosine |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| quantized_candidate | 3 | 0-512 | 0.000314 | 0.99999934 | 0.000991 | 0.99999464 |
| quantized_candidate | 15 | 5120-5632 | 0.000625 | 0.99999797 | 0.001832 | 0.99998015 |
| spilled | 3 | 2048-2560 | 0.000548 | 0.99999839 | 0.001831 | 0.99998134 |
| spilled | 15 | 5632-6144 | 0.000606 | 0.99999809 | 0.001700 | 0.99998111 |

Recent raw rows were sampled as a comparison only.  The runtime policy should
keep recent KV in BF16.

## Decision

Structured retrieval-selected old KV blocks are stable under the offline INT8
reference path.  FP8 is also usable in this sample but has larger error than
per-vector INT8.

Next safe step:

1. Keep default runtime unchanged.
2. Add an env-gated old-KV quant candidate that only targets
   `quantized_candidate` / selected old blocks.
3. Continue to keep recent KV BF16.
4. Start with INT8 before FP8 because this profile shows lower attention error.
