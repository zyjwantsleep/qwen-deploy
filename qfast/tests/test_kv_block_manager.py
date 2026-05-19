from __future__ import annotations

from qfast.runtime.kv_block_manager import KVBlockManager, kv_bytes_per_token


def test_bytes_per_token_matches_expected_bf16_scale():
    assert kv_bytes_per_token(kv_cache_dtype="bf16") > 0
    assert kv_bytes_per_token(kv_cache_dtype="fp8") * 2 == kv_bytes_per_token(kv_cache_dtype="bf16")


def test_plan_keeps_pinned_recent_and_selected_blocks():
    manager = KVBlockManager(block_tokens=4, kv_cache_dtype="bf16")
    manager.append_tokens(4, label="system", pinned=True)
    manager.append_tokens(12, label="old", priority=1)
    manager.append_tokens(8, label="recent")

    plan = manager.plan(
        budget_mib=manager.raw_bytes_per_token * 16 / (1024 * 1024),
        recent_window_tokens=8,
        selected_block_ids=[1],
    )

    decisions = {item.block.block_id: item for item in plan.decisions}
    assert decisions[0].action == "keep_raw"
    assert decisions[0].reason == "pinned"
    assert decisions[1].action == "keep_raw"
    assert decisions[1].reason == "selected_reuse"
    assert decisions[4].action == "keep_raw"
    assert decisions[4].reason == "recent_window"
    assert decisions[5].action == "keep_raw"
    assert decisions[5].reason == "recent_window"


def test_old_reusable_blocks_compress_or_evict_under_budget():
    manager = KVBlockManager(block_tokens=8, kv_cache_dtype="bf16", compression_ratio=0.25)
    manager.append_tokens(8, label="system", pinned=True)
    manager.append_tokens(32, label="old", priority=0)
    manager.append_tokens(8, label="recent")

    plan = manager.plan(
        budget_mib=manager.raw_bytes_per_token * 16 / (1024 * 1024),
        recent_window_tokens=8,
        allow_compress=True,
    )

    actions = [item.action for item in plan.decisions]
    assert actions.count("keep_raw") >= 2
    assert "compress" in actions or "evict" in actions
    assert plan.total_effective_bytes <= plan.budget_bytes


def test_non_reusable_old_blocks_are_evicted():
    manager = KVBlockManager(block_tokens=4, kv_cache_dtype="bf16")
    manager.append_tokens(4, label="old-tool-output", reusable=False)
    manager.append_tokens(4, label="recent")

    plan = manager.plan(
        budget_mib=manager.raw_bytes_per_token * 4 / (1024 * 1024),
        recent_window_tokens=4,
    )

    assert plan.decisions[0].action == "evict"
    assert plan.decisions[1].action == "keep_raw"
