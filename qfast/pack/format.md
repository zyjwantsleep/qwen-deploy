# qfast Pack Format

This format is separate from `qpack`.

`qpack` is useful for correctness and inspection. `qfast` pack files are allowed
to reorder weights for CUDA kernels.

## Required Properties

- Fixed model: Qwen3.5-4B.
- Fixed shapes from `models/Qwen3.5-4B/config.json`.
- INT4 weights stored in tiled GPU-friendly order.
- Scales are stored next to the tile data used by the kernel.
- Small vectors can be stored as FP32 or BF16 and uploaded once.

## First Layout

The first implementation should prioritize GEMV decode:

```text
QFastHeader
TensorDirectory[]
TensorPayload[]
```

For INT4 matrices:

```text
matrix:
  rows
  cols
  tile_rows
  tile_cols
  group_size
  payload_offset
  payload_bytes
  scale_offset
  scale_bytes
```

The exact tile layout is intentionally not frozen yet. Kernel design decides
the final layout.

