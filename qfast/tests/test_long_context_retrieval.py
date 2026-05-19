from __future__ import annotations

from qfast.runtime.long_context_retrieval import LongConversationMemory


def token_count(text: str) -> int:
    return len(text.split())


def test_archives_old_messages_and_keeps_recent_raw_window():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=18,
        raw_recent_tokens=20,
    )
    for i in range(10):
        memory.add_message("user", f"turn {i} alpha beta project notes")
        memory.add_message("assistant", f"answer {i} with stable details")

    chunks = memory.archive_stable_prefix()

    assert chunks
    assert memory.archived_chunks
    assert memory._recent_messages()
    assert sum(token_count(f"{m.role}: {m.text}") for m in memory._recent_messages()) <= 25


def test_retrieves_relevant_old_chunk_by_keyword():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=16,
        raw_recent_tokens=8,
    )
    memory.add_message("user", "we discussed kv cache fp8 quantization and page tables")
    memory.add_message("assistant", "kv fp8 halves cache memory for long context")
    memory.add_message("user", "unrelated frontend color palette work")
    memory.add_message("assistant", "the interface uses compact controls")
    memory.add_message("user", "current tail stays raw")
    memory.archive_stable_prefix()

    retrieved = memory.retrieve("should we use fp8 kv cache for long decode", top_k=2)

    assert retrieved
    assert "fp8" in retrieved[0].chunk.keywords
    assert "kv" in retrieved[0].chunk.text


def test_chunk_extracts_key_facts():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=20,
        raw_recent_tokens=4,
    )
    memory.add_message("user", "Remember project codename AURORA-17 and secret number 7319.")
    memory.add_message("assistant", "Recorded the fact for later use.")
    memory.add_message("user", "recent tail")
    memory.archive_stable_prefix()

    assert memory.archived_chunks
    facts = " ".join(memory.archived_chunks[0].key_facts)
    assert "AURORA-17" in facts


def test_chunk_extracts_structured_default_strategy_and_exclusions():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=80,
        raw_recent_tokens=4,
    )
    memory.add_message(
        "user",
        (
            "Decision: keep default path normal loop + splitseq tile64 + fused MLP + qkvz off. "
            "Do not default graph, qkvz v1/v2, split projection, or split down/residual. "
            "Result: 12k/16k retrieval path passed."
        ),
    )
    memory.add_message("assistant", "Recorded the default strategy and excluded paths.")
    memory.add_message("user", "recent tail")
    memory.archive_stable_prefix()

    facts = memory.archived_chunks[0].structured_facts
    default_text = " ".join(facts.get("default_strategy", ())).lower()
    excluded_text = " ".join(facts.get("excluded_paths", ())).lower()
    result_text = " ".join(facts.get("experiment_results", ())).lower()

    assert "fused mlp" in default_text
    assert "qkvz off" in default_text
    assert "split projection" in excluded_text
    assert "graph" in excluded_text
    assert "12k" in result_text


def test_compose_prompt_caps_budget_and_reports_plan():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=20,
        raw_recent_tokens=30,
    )
    for i in range(12):
        memory.add_message("user", f"old topic {i} linear attention projection qfast")
        memory.add_message("assistant", f"old answer {i} about grouped projection launch")

    plan = memory.compose_prompt(
        system_prompt="You are qfast.",
        current_user="Compare linear attention projection launch options.",
        top_k=3,
        max_prompt_tokens=400,
    )

    assert plan.prompt_tokens_est <= 400
    assert plan.archived_chunk_count > 0
    assert plan.retrieved
    assert "Retrieved older context" in plan.prompt
    assert plan.raw_recent_messages


def test_retrieved_prompt_includes_structured_facts():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=80,
        raw_recent_tokens=4,
    )
    memory.add_message(
        "user",
        "Decision: keep default path normal loop + splitseq tile64 + fused MLP + qkvz off.",
    )
    memory.add_message("assistant", "Recorded default path with fused MLP and qkvz off.")
    memory.add_message("user", "recent tail")

    plan = memory.compose_prompt(
        system_prompt="You are qfast.",
        current_user="What is the default path and qkvz setting?",
        top_k=2,
        max_prompt_tokens=240,
    )

    assert "default_strategy:" in plan.prompt
    assert "fused MLP" in plan.prompt
    assert "qkvz off" in plan.prompt


def test_compose_prompt_can_drop_retrieval_when_budget_is_tight():
    memory = LongConversationMemory(
        token_counter=token_count,
        chunk_token_target=20,
        raw_recent_tokens=30,
    )
    for i in range(12):
        memory.add_message("user", f"old topic {i} linear attention projection qfast")
        memory.add_message("assistant", f"old answer {i} about grouped projection launch")

    plan = memory.compose_prompt(
        system_prompt="You are qfast.",
        current_user="Compare linear attention projection launch options.",
        top_k=3,
        max_prompt_tokens=90,
    )

    assert plan.prompt_tokens_est <= 90
    assert plan.archived_chunk_count > 0
    assert plan.raw_recent_messages
