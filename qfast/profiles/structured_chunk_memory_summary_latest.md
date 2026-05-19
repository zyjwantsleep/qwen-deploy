# Structured chunk memory update

## Scope

This pass improves the Python-layer long-context memory format.  It does not
change attention, CUDA kernels, KV runtime behavior, or the default decode path.

## Added Structured Fields

Archived chunks now keep structured facts in addition to summary, keywords,
entities, and key facts:

- `key_decisions`
- `default_strategy`
- `excluded_paths`
- `experiment_results`
- `numeric_results`
- `files_tools`

Retrieved context now prints these fields explicitly so answers can use exact
policy details instead of relying on a lossy natural-language summary.

## Regression

Tests added/updated:

- structured default strategy extraction includes `fused MLP` and `qkvz off`
- excluded path extraction includes `graph` and `split projection`
- retrieved prompt includes `default_strategy`

Command:

```bash
python -m pytest -q qfast/tests/test_long_context_retrieval.py qfast/tests/test_long_context_block_index.py
```

Result: `9 passed`

## Manual Quality Probe

Output:

- `qfast/profiles/manual_long_context_quality_probe_structured_latest.json`

Before structured facts:

- middle_state: `4/6`
- multi_fact_combo: `6/7`

After structured facts:

- old_fact: `2/2`
- middle_state: `6/6`
- recent_context: `3/3`
- multi_fact_combo: `7/7`

This directly fixes the previous misses around `fused MLP` and `qkvz off`.
