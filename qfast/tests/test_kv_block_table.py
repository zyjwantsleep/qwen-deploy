from __future__ import annotations

from qfast.runtime.kv_block_table import KVBlockTable


def test_record_seq_deltas_preserves_logical_and_physical_ranges():
    table = KVBlockTable()
    table.record_seq_deltas(
        before={3: 1024, 7: 1024},
        after={3: 1025, 7: 1025},
        logical_start=2048,
        logical_end=2049,
        write_path="windowed_decode",
    )

    rows = table.entries
    assert len(rows) == 2
    assert rows[0].logical_start == 2048
    assert rows[0].physical_start == 1024
    assert rows[0].physical_end == 1025
    assert rows[0].write_path == "windowed_decode"
    assert not rows[0].linear


def test_relabel_marks_recent_selected_and_invalid_entries():
    table = KVBlockTable()
    old = table.record_write(
        layer=3,
        logical_start=0,
        logical_end=512,
        physical_start=0,
        physical_end=512,
        write_path="chunk_prefill",
    )
    table.record_write(
        layer=3,
        logical_start=4096,
        logical_end=4608,
        physical_start=4096,
        physical_end=4608,
        write_path="normal_dispatch_decode",
    )
    invalid = table.record_write(
        layer=3,
        logical_start=512,
        logical_end=1024,
        physical_start=512,
        physical_end=512,
        write_path="windowed_decode",
        valid=False,
    )

    table.relabel(total_logical_tokens=4608, recent_tokens=1024, selected_block_ids=[old.block_id])
    rows = {entry.block_id: entry for entry in table.entries}
    assert rows[old.block_id].status == "selected_old"
    assert rows[invalid.block_id].status == "released"
    assert any(entry.status == "recent_raw" for entry in rows.values())


def test_physical_overwrite_releases_old_entry():
    table = KVBlockTable()
    first = table.record_write(
        layer=3,
        logical_start=0,
        logical_end=1,
        physical_start=8,
        physical_end=9,
        write_path="normal_dispatch_decode",
    )
    second = table.record_write(
        layer=3,
        logical_start=100,
        logical_end=101,
        physical_start=8,
        physical_end=9,
        write_path="windowed_decode",
    )

    rows = {entry.block_id: entry for entry in table.entries}
    assert rows[first.block_id].status == "released"
    assert not rows[first.block_id].valid
    assert rows[second.block_id].valid
