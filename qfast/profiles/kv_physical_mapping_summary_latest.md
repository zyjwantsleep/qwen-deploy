# qfast KV logical-to-physical mapping trace

## Scope

This pass only traces full-attention KV cache position mapping.  It does not
change CUDA kernels, attention dispatch, or the default runtime path.

## Artifacts

- `qfast/profiles/kv_physical_mapping_trace_linear_latest.json`
- `qfast/profiles/kv_physical_mapping_trace_window_latest.json`
- `qfast/tools/trace_kv_physical_mapping.py`

## Findings

### Normal token decode

With dispatch enabled and no decode window clamp, logical token positions match
physical full-attention KV slots.

| target tokens | layer | session seq | item seq | dispatch full seq | physical nonzero |
| --- | ---: | ---: | ---: | ---: | --- |
| 512 | 3 | 512 | 512 | 512 | 0..512 |
| 512 | 7 | 512 | 512 | 512 | 0..512 |
| 1024 | 3 | 1024 | 1024 | 1024 | 0..1024 |
| 1024 | 7 | 1024 | 1024 | 1024 | 0..1024 |

Mapping mode: `linear`.

### Fallback/window decode

With `QFAST_DECODE_DISPATCH_MAX_KV_LEN=1024` and
`QFAST_FULL_ATTN_DECODE_WINDOW=1024`, logical sequence length keeps increasing,
but full-attention layer sequence state is clamped near the decode window.

| target tokens | layer | session seq | item seq | dispatch full seq | physical nonzero |
| --- | ---: | ---: | ---: | ---: | --- |
| 1024 | 3 | 1024 | 1024 | 1024 | 0..1024 |
| 1536 | 3 | 1536 | 1025 | 1024 | 0..1280 |
| 2048 | 3 | 2048 | 1025 | 1024 | 0..1280 |
| 3072 | 3 | 3072 | 1025 | 1024 | 0..1280 |

Mapping mode after the threshold: `nonlinear_or_windowed`.

## Decision

The current physical KV dump helpers must treat `token_start/token_end` as
physical cache slots, not logical token positions.  On the normal linear path,
old / selected / recent logical ranges can be dumped directly.  On the
fallback/window path, logical ranges such as recent `[seq-2048, seq)` do not map
to the same physical slot range.

Therefore `QFAST_OLD_KV_QUANT=int8` should not be wired into runtime yet.  The
next safe step is an explicit logical-to-physical KV block table that records:

- logical token range
- physical cache slot range
- layer id
- block state: recent, selected old, unrelated old, released, or spilled
- path that wrote the block: dispatch, fallback, chunk prefill, or windowed

Only after that table can correctly identify old / selected / recent physical
blocks should env-gated old KV INT8 be attached.
