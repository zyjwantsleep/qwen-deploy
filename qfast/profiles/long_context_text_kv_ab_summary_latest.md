# Long-context raw vs retrieval+KV-state A/B

## Scope

This regression compares:

- A: raw long-context prompt/session
- B: recent raw + retrieved old text + KV block state plan

It does not change attention, CUDA kernels, or the default decode path.

## Results

| target | raw prompt tokens | B prompt tokens | raw status | B status | B KV state |
| ---: | ---: | ---: | --- | --- | --- |
| 12288 | 12277 | 4331 | fail: prefill 2191 | pass | quantized_candidate 56, spilled 160, recent_raw 40 |
| 16384 | 16384 | 4331 | fail: prefill 2191 | pass | quantized_candidate 56, spilled 160, recent_raw 40 |
| 24576 | 17614 | 4331 | fail: prefill 2191 | pass | quantized_candidate 56, spilled 160, recent_raw 40 |

## Prompt evidence

B prompt evidence contains all four requested facts at every target:

- old codename
- old secret
- old KV policy
- recent optimization focus

Raw prompt evidence varies because the raw builder fills toward the target and
can exclude the final recent fact at 12k/16k.

## Runtime notes

B path prefill/decode ran successfully at all target budgets because the actual
prompt is shortened to 4331 tokens.  Raw path fails before decode with
`qfast prefix chunk prefill failed: 2191`.

Short argmax decode output did not answer the factual question (`quality=0/4`),
so this pass validates retrieval evidence and runtime stability, not final chat
quality.  A separate sampling/answer-quality pass is still needed before
claiming user-visible old-fact recall.

## Decision

The text retrieval -> KV block state plan is useful as a stability and memory
pressure strategy: it makes 12k/16k/24k long-session scenarios runnable without
feeding the entire raw history.  The next step is to add a quality-focused A/B
with sampling or teacher-forced scoring, then attach `quantized_candidate` to an
env-gated old KV INT8/FP8 experiment.
