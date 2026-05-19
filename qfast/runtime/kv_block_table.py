from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable


KV_BLOCK_STATUSES = {
    "recent_raw",
    "selected_old",
    "unrelated_old",
    "released",
    "spilled",
    "quantized_candidate",
}


@dataclass(frozen=True)
class KVBlockTableEntry:
    block_id: int
    layer: int
    logical_start: int
    logical_end: int
    physical_start: int
    physical_end: int
    write_path: str
    valid: bool = True
    status: str = "unrelated_old"

    @property
    def logical_tokens(self) -> int:
        return max(0, self.logical_end - self.logical_start)

    @property
    def physical_tokens(self) -> int:
        return max(0, self.physical_end - self.physical_start)

    @property
    def linear(self) -> bool:
        return (
            self.logical_tokens == self.physical_tokens
            and self.logical_start == self.physical_start
            and self.logical_end == self.physical_end
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "block_id": self.block_id,
            "layer": self.layer,
            "logical_start": self.logical_start,
            "logical_end": self.logical_end,
            "logical_tokens": self.logical_tokens,
            "physical_start": self.physical_start,
            "physical_end": self.physical_end,
            "physical_tokens": self.physical_tokens,
            "write_path": self.write_path,
            "valid": self.valid,
            "status": self.status,
            "linear": self.linear,
        }


class KVBlockTable:
    """Python-side ledger for logical KV ranges and physical cache slots.

    This table is metadata only.  It does not own GPU memory and it does not
    change attention behavior.  Consumers should use it as the source of truth
    before dumping, compressing, releasing, or planning selected KV blocks.
    """

    def __init__(self, *, block_tokens: int = 512) -> None:
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        self.block_tokens = int(block_tokens)
        self._entries: list[KVBlockTableEntry] = []
        self._next_block_id = 0

    @property
    def entries(self) -> tuple[KVBlockTableEntry, ...]:
        return tuple(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._next_block_id = 0

    def record_write(
        self,
        *,
        layer: int,
        logical_start: int,
        logical_end: int,
        physical_start: int,
        physical_end: int,
        write_path: str,
        valid: bool = True,
        status: str = "unrelated_old",
    ) -> KVBlockTableEntry:
        if status not in KV_BLOCK_STATUSES:
            raise ValueError(f"unsupported KV block status: {status}")
        if valid and int(physical_end) > int(physical_start):
            updated: list[KVBlockTableEntry] = []
            for old in self._entries:
                overlaps = (
                    old.valid
                    and old.layer == int(layer)
                    and old.physical_start < int(physical_end)
                    and old.physical_end > int(physical_start)
                )
                updated.append(replace(old, valid=False, status="released") if overlaps else old)
            self._entries = updated
        entry = KVBlockTableEntry(
            block_id=self._next_block_id,
            layer=int(layer),
            logical_start=int(logical_start),
            logical_end=int(logical_end),
            physical_start=int(physical_start),
            physical_end=int(physical_end),
            write_path=str(write_path),
            valid=bool(valid),
            status=status,
        )
        self._next_block_id += 1
        self._entries.append(entry)
        return entry

    def record_seq_deltas(
        self,
        *,
        before: dict[int, int],
        after: dict[int, int],
        logical_start: int,
        logical_end: int,
        write_path: str,
    ) -> list[KVBlockTableEntry]:
        made: list[KVBlockTableEntry] = []
        for layer in sorted(after):
            physical_start = int(before.get(layer, after[layer]))
            physical_end = int(after[layer])
            valid = physical_end > physical_start
            logical_tokens = int(logical_end) - int(logical_start)
            physical_tokens = physical_end - physical_start
            if valid and logical_tokens == physical_tokens and logical_tokens > self.block_tokens:
                offset = 0
                while offset < logical_tokens:
                    take = min(self.block_tokens, logical_tokens - offset)
                    made.append(
                        self.record_write(
                            layer=layer,
                            logical_start=int(logical_start) + offset,
                            logical_end=int(logical_start) + offset + take,
                            physical_start=physical_start + offset,
                            physical_end=physical_start + offset + take,
                            write_path=write_path,
                            valid=True,
                        )
                    )
                    offset += take
                continue
            made.append(
                self.record_write(
                    layer=layer,
                    logical_start=logical_start,
                    logical_end=logical_end,
                    physical_start=physical_start,
                    physical_end=physical_end,
                    write_path=write_path,
                    valid=valid,
                )
            )
        return made

    def relabel(
        self,
        *,
        total_logical_tokens: int,
        recent_tokens: int,
        selected_block_ids: Iterable[int] = (),
    ) -> None:
        selected = {int(item) for item in selected_block_ids}
        recent_start = max(0, int(total_logical_tokens) - int(recent_tokens))
        updated: list[KVBlockTableEntry] = []
        for entry in self._entries:
            status = "selected_old" if entry.block_id in selected else "unrelated_old"
            if entry.logical_end > recent_start:
                status = "recent_raw"
            if not entry.valid:
                status = "released"
            updated.append(replace(entry, status=status))
        self._entries = updated

    def entries_for_status(self, status: str) -> list[KVBlockTableEntry]:
        return [entry for entry in self._entries if entry.status == status and entry.valid]

    def entries_for_logical_range(self, start: int, end: int, *, layer: int | None = None) -> list[KVBlockTableEntry]:
        rows = []
        for entry in self._entries:
            if layer is not None and entry.layer != int(layer):
                continue
            if entry.logical_end <= int(start) or entry.logical_start >= int(end):
                continue
            rows.append(entry)
        return rows

    def set_status(self, block_ids: Iterable[int], status: str) -> None:
        if status not in KV_BLOCK_STATUSES:
            raise ValueError(f"unsupported KV block status: {status}")
        selected = {int(item) for item in block_ids}
        self._entries = [
            replace(entry, status=status) if entry.block_id in selected else entry
            for entry in self._entries
        ]

    def block_ids_for_logical_range(self, start: int, end: int, *, layer: int | None = None) -> list[int]:
        return [entry.block_id for entry in self.entries_for_logical_range(start, end, layer=layer)]

    def to_dict(self) -> dict[str, object]:
        return {
            "block_tokens": self.block_tokens,
            "entry_count": len(self._entries),
            "entries": [entry.to_dict() for entry in self._entries],
        }
