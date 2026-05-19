from __future__ import annotations

from qfast.runtime.qfast_runtime import QFastRuntime, QFastSession
from qfast.runtime.real_kv_dump import (
    chunk_ranges_for_tokens,
    dump_full_attn_cache_block,
    dump_full_attn_cache_entry,
    full_layer_seq_snapshot,
    scan_full_attn_cache_nonzero,
)


def test_chunk_ranges_cover_tokens():
    assert chunk_ranges_for_tokens(0, 8) == []
    assert chunk_ranges_for_tokens(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_dump_full_attention_cache_block_smoke():
    # This smoke only checks the accessor wiring; it does not assert values from
    # a particular run.  It requires a live runtime, so keep it tiny.
    runtime = QFastRuntime(max_seq=32)
    try:
        session = QFastSession(runtime)
        session.prefill_ids([1, 2, 3, 4])
        dump = dump_full_attn_cache_block(runtime, 3, 0, 1)
        assert dump.token_count == 1
        assert dump.cache_keys.shape[0] == 1
        assert dump.cache_values.shape[0] == 1
        snapshot = full_layer_seq_snapshot(runtime)
        assert any(row["layer"] == 3 and row["item_seq"] >= 4 for row in snapshot)
        blocks = scan_full_attn_cache_nonzero(runtime, 3, token_start=0, token_end=8, block_tokens=4)
        assert blocks[0].valid_nonzero
        entry = next(item for item in runtime.kv_block_table.entries if item.layer == 3 and item.valid)
        entry_dump = dump_full_attn_cache_entry(runtime, entry)
        assert entry_dump.token_count == entry.physical_tokens
    finally:
        runtime.close()
