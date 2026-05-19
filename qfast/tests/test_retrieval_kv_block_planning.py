from __future__ import annotations

from qfast.tools.plan_retrieval_kv_blocks import block_ids_for_range, chunk_range


def test_block_ids_for_chunk_range_crossing_boundaries():
    assert block_ids_for_range(0, 1, 512) == [0]
    assert block_ids_for_range(511, 513, 512) == [0, 1]
    assert block_ids_for_range(1024, 1536, 512) == [2]


def test_chunk_range_prefers_explicit_fields():
    item = {"chunk_id": "chunk_000001_0_512", "token_start": 128, "token_end": 256}
    assert chunk_range(item) == (128, 256)


def test_chunk_range_can_parse_existing_chunk_id_format():
    item = {"chunk_id": "chunk_000002_761_1088", "token_count": 327}
    assert chunk_range(item) == (761, 1088)
