from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from qfast.runtime.kv_block_table import KVBlockTable, KVBlockTableEntry
from qfast.runtime.long_context_retrieval import MemoryChunk, RetrievedChunk


@dataclass(frozen=True)
class TextBlockIndexEntry:
    chunk_id: str
    token_start: int
    token_end: int
    token_count: int
    summary: str
    keywords: tuple[str, ...]
    entities: tuple[str, ...]
    key_facts: tuple[str, ...]
    structured_facts: dict[str, tuple[str, ...]]
    time_range: tuple[int, int]
    kv_block_ids: tuple[int, ...]
    status: str = "unrelated_old"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "token_count": self.token_count,
            "summary": self.summary,
            "keywords": list(self.keywords),
            "entities": list(self.entities),
            "key_facts": list(self.key_facts),
            "structured_facts": {key: list(value) for key, value in self.structured_facts.items()},
            "time_range": list(self.time_range),
            "kv_block_ids": list(self.kv_block_ids),
            "status": self.status,
        }


@dataclass(frozen=True)
class KVTextBlockDecision:
    chunk_id: str
    action: str
    reason: str
    token_start: int
    token_end: int
    kv_block_ids: tuple[int, ...]
    physical_ranges: tuple[tuple[int, int, int], ...]
    retrieval_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "action": self.action,
            "reason": self.reason,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "kv_block_ids": list(self.kv_block_ids),
            "physical_ranges": [
                {"layer": layer, "physical_start": start, "physical_end": end}
                for layer, start, end in self.physical_ranges
            ],
            "retrieval_score": self.retrieval_score,
        }


@dataclass(frozen=True)
class KVTextBlockPlan:
    total_logical_tokens: int
    recent_tokens: int
    selected_chunk_ids: tuple[str, ...]
    text_blocks: tuple[TextBlockIndexEntry, ...]
    decisions: tuple[KVTextBlockDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_logical_tokens": self.total_logical_tokens,
            "recent_tokens": self.recent_tokens,
            "selected_chunk_ids": list(self.selected_chunk_ids),
            "text_blocks": [item.to_dict() for item in self.text_blocks],
            "decisions": [item.to_dict() for item in self.decisions],
            "decision_counts": self.decision_counts(),
        }

    def decision_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.decisions:
            counts[item.action] = counts.get(item.action, 0) + 1
        return counts


def _chunk_range(chunk: MemoryChunk) -> tuple[int, int]:
    return int(chunk.token_start), int(chunk.token_end)


def _valid_entries_for_chunk(table: KVBlockTable, chunk: MemoryChunk) -> list[KVBlockTableEntry]:
    start, end = _chunk_range(chunk)
    return [entry for entry in table.entries_for_logical_range(start, end) if entry.valid]


def build_text_block_index(chunks: Iterable[MemoryChunk], table: KVBlockTable) -> list[TextBlockIndexEntry]:
    rows: list[TextBlockIndexEntry] = []
    for chunk in chunks:
        entries = _valid_entries_for_chunk(table, chunk)
        rows.append(
            TextBlockIndexEntry(
                chunk_id=chunk.chunk_id,
                token_start=int(chunk.token_start),
                token_end=int(chunk.token_end),
                token_count=int(chunk.token_count),
                summary=chunk.summary,
                keywords=tuple(chunk.keywords),
                entities=tuple(chunk.entities),
                key_facts=tuple(chunk.key_facts),
                structured_facts={key: tuple(value) for key, value in chunk.structured_facts.items()},
                time_range=tuple(chunk.time_range),
                kv_block_ids=tuple(sorted({entry.block_id for entry in entries})),
            )
        )
    return rows


def plan_text_kv_blocks(
    *,
    chunks: Iterable[MemoryChunk],
    retrieved: Iterable[RetrievedChunk],
    table: KVBlockTable,
    total_logical_tokens: int,
    recent_tokens: int,
    keep_selected_raw: bool = False,
    spill_unselected: bool = True,
) -> KVTextBlockPlan:
    chunk_rows = build_text_block_index(chunks, table)
    retrieved_by_id = {item.chunk.chunk_id: float(item.score) for item in retrieved}
    selected_chunk_ids = tuple(retrieved_by_id)
    recent_start = max(0, int(total_logical_tokens) - int(recent_tokens))
    decisions: list[KVTextBlockDecision] = []
    selected_block_ids: set[int] = set()
    quantized_candidate_ids: set[int] = set()
    spilled_ids: set[int] = set()

    chunk_by_id = {item.chunk_id: item for item in chunk_rows}
    for row in chunk_rows:
        entries = [entry for entry in table.entries_for_logical_range(row.token_start, row.token_end) if entry.valid]
        physical_ranges = tuple((entry.layer, entry.physical_start, entry.physical_end) for entry in entries)
        block_ids = tuple(sorted({entry.block_id for entry in entries}))
        is_recent = row.token_end > recent_start
        is_selected = row.chunk_id in retrieved_by_id
        if is_recent:
            action = "keep_recent_raw"
            reason = "inside_recent_window"
        elif is_selected and keep_selected_raw:
            action = "keep_selected_raw"
            reason = "retrieval_selected_raw_policy"
            selected_block_ids.update(block_ids)
        elif is_selected:
            action = "quantize_candidate"
            reason = "retrieval_selected_old"
            selected_block_ids.update(block_ids)
            quantized_candidate_ids.update(block_ids)
        elif spill_unselected:
            action = "spill_or_summary_only"
            reason = "unselected_old"
            spilled_ids.update(block_ids)
        else:
            action = "summary_only"
            reason = "unselected_old"
        decisions.append(
            KVTextBlockDecision(
                chunk_id=row.chunk_id,
                action=action,
                reason=reason,
                token_start=row.token_start,
                token_end=row.token_end,
                kv_block_ids=block_ids,
                physical_ranges=physical_ranges,
                retrieval_score=retrieved_by_id.get(row.chunk_id, 0.0),
            )
        )

    table.relabel(
        total_logical_tokens=total_logical_tokens,
        recent_tokens=recent_tokens,
        selected_block_ids=selected_block_ids,
    )
    recent_block_ids = {entry.block_id for entry in table.entries if entry.status == "recent_raw"}
    spilled_ids.difference_update(selected_block_ids)
    spilled_ids.difference_update(quantized_candidate_ids)
    spilled_ids.difference_update(recent_block_ids)
    table.set_status(spilled_ids, "spilled")
    table.set_status(quantized_candidate_ids, "quantized_candidate")
    updated_rows = []
    status_by_block = {entry.block_id: entry.status for entry in table.entries}
    for row in chunk_rows:
        statuses = {status_by_block.get(block_id, "released") for block_id in row.kv_block_ids}
        status = "mixed" if len(statuses) > 1 else next(iter(statuses), row.status)
        updated_rows.append(
            TextBlockIndexEntry(
                chunk_id=row.chunk_id,
                token_start=row.token_start,
                token_end=row.token_end,
                token_count=row.token_count,
                summary=row.summary,
                keywords=row.keywords,
                entities=row.entities,
                key_facts=row.key_facts,
                structured_facts=row.structured_facts,
                time_range=row.time_range,
                kv_block_ids=row.kv_block_ids,
                status=status,
            )
        )
    return KVTextBlockPlan(
        total_logical_tokens=int(total_logical_tokens),
        recent_tokens=int(recent_tokens),
        selected_chunk_ids=selected_chunk_ids,
        text_blocks=tuple(updated_rows),
        decisions=tuple(decisions),
    )
