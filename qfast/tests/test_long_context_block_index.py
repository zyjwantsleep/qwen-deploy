from __future__ import annotations

from qfast.runtime.kv_block_table import KVBlockTable
from qfast.runtime.long_context_block_index import build_text_block_index, plan_text_kv_blocks
from qfast.runtime.long_context_retrieval import LongConversationMemory


def token_count(text: str) -> int:
    return len(text.split())


def make_memory() -> LongConversationMemory:
    memory = LongConversationMemory(token_counter=token_count, chunk_token_target=10, raw_recent_tokens=6)
    memory.add_message("user", "remember fp8 kv cache selected old block")
    memory.add_message("assistant", "fp8 kv cache halves memory")
    memory.add_message("user", "unrelated styling note")
    memory.add_message("assistant", "interface controls stay compact")
    memory.add_message("user", "recent tail question")
    memory.archive_stable_prefix()
    return memory


def make_table() -> KVBlockTable:
    table = KVBlockTable(block_tokens=10)
    table.record_write(layer=3, logical_start=0, logical_end=10, physical_start=0, physical_end=10, write_path="chunk_prefill")
    table.record_write(layer=7, logical_start=0, logical_end=10, physical_start=0, physical_end=10, write_path="chunk_prefill")
    table.record_write(layer=3, logical_start=10, logical_end=20, physical_start=10, physical_end=20, write_path="chunk_prefill")
    table.record_write(layer=7, logical_start=10, logical_end=20, physical_start=10, physical_end=20, write_path="chunk_prefill")
    table.record_write(layer=3, logical_start=20, logical_end=30, physical_start=20, physical_end=30, write_path="chunk_prefill")
    table.record_write(layer=7, logical_start=20, logical_end=30, physical_start=20, physical_end=30, write_path="chunk_prefill")
    return table


def test_text_block_index_maps_chunks_to_kv_entries():
    memory = make_memory()
    table = make_table()

    rows = build_text_block_index(memory.archived_chunks, table)

    assert rows
    assert rows[0].kv_block_ids
    assert rows[0].keywords


def test_plan_marks_retrieved_old_blocks_as_quantized_candidates():
    memory = make_memory()
    table = make_table()
    retrieved = memory.retrieve("should fp8 kv cache old block be selected", top_k=1)

    plan = plan_text_kv_blocks(
        chunks=memory.archived_chunks,
        retrieved=retrieved,
        table=table,
        total_logical_tokens=40,
        recent_tokens=6,
    )

    assert plan.selected_chunk_ids
    assert any(item.action == "quantize_candidate" for item in plan.decisions)
    assert any(entry.status == "quantized_candidate" for entry in table.entries)
    assert any(entry.status == "spilled" for entry in table.entries)
