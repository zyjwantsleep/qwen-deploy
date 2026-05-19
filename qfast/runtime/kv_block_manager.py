from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from qwen35.pure.cuda_fixed_plan import FULL_HEAD_DIM, FULL_NUM_HEADS, LAYER_TYPES


KV_DTYPE_BYTES = {"bf16": 2, "fp32": 4, "fp8": 1, "int8": 1}


def bytes_to_mib(value: int | float) -> float:
    return float(value) / (1024.0 * 1024.0)


def full_attn_layers() -> int:
    return sum(1 for item in LAYER_TYPES if item == "full_attention")


def kv_bytes_per_token(*, kv_cache_dtype: str = "bf16") -> int:
    if kv_cache_dtype not in KV_DTYPE_BYTES:
        raise ValueError(f"unsupported kv_cache_dtype: {kv_cache_dtype}")
    flat = FULL_NUM_HEADS * FULL_HEAD_DIM
    return full_attn_layers() * 2 * flat * KV_DTYPE_BYTES[kv_cache_dtype]


@dataclass(frozen=True)
class KVBlock:
    block_id: int
    token_start: int
    token_end: int
    priority: int = 0
    label: str = ""
    reusable: bool = True
    pinned: bool = False
    selected: bool = False
    compressed: bool = False

    @property
    def token_count(self) -> int:
        return max(0, self.token_end - self.token_start)


@dataclass(frozen=True)
class KVBlockDecision:
    block: KVBlock
    action: str
    reason: str
    raw_bytes: int
    effective_bytes: int

    @property
    def effective_mib(self) -> float:
        return bytes_to_mib(self.effective_bytes)


@dataclass(frozen=True)
class KVBlockPlan:
    max_raw_tokens: int
    recent_window_tokens: int
    budget_bytes: int
    budget_mib: float
    raw_bytes_per_token: int
    decisions: tuple[KVBlockDecision, ...]

    @property
    def raw_resident_tokens(self) -> int:
        return sum(item.block.token_count for item in self.decisions if item.action == "keep_raw")

    @property
    def compressed_tokens(self) -> int:
        return sum(item.block.token_count for item in self.decisions if item.action == "compress")

    @property
    def evicted_tokens(self) -> int:
        return sum(item.block.token_count for item in self.decisions if item.action == "evict")

    @property
    def total_effective_bytes(self) -> int:
        return sum(item.effective_bytes for item in self.decisions)

    @property
    def total_effective_mib(self) -> float:
        return bytes_to_mib(self.total_effective_bytes)

    @property
    def over_budget_bytes(self) -> int:
        return max(0, self.total_effective_bytes - self.budget_bytes)

    def to_dict(self) -> dict[str, object]:
        return {
            "max_raw_tokens": self.max_raw_tokens,
            "recent_window_tokens": self.recent_window_tokens,
            "budget_bytes": self.budget_bytes,
            "budget_mib": self.budget_mib,
            "raw_bytes_per_token": self.raw_bytes_per_token,
            "raw_resident_tokens": self.raw_resident_tokens,
            "compressed_tokens": self.compressed_tokens,
            "evicted_tokens": self.evicted_tokens,
            "total_effective_bytes": self.total_effective_bytes,
            "total_effective_mib": self.total_effective_mib,
            "over_budget_bytes": self.over_budget_bytes,
            "decisions": [
                {
                    "block_id": item.block.block_id,
                    "token_start": item.block.token_start,
                    "token_end": item.block.token_end,
                    "token_count": item.block.token_count,
                    "label": item.block.label,
                    "priority": item.block.priority,
                    "pinned": item.block.pinned,
                    "selected": item.block.selected,
                    "action": item.action,
                    "reason": item.reason,
                    "effective_mib": item.effective_mib,
                }
                for item in self.decisions
            ],
        }


class KVBlockManager:
    """Simplified vLLM-inspired KV accounting for qfast.

    This manager does not implement paged attention.  It only records token
    blocks and produces a raw/compress/evict plan that the conversation/runtime
    layer can use before any kernel work is touched.
    """

    def __init__(
        self,
        *,
        block_tokens: int = 512,
        kv_cache_dtype: str = "bf16",
        compression_ratio: float = 0.25,
    ) -> None:
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        if not (0.0 < compression_ratio <= 1.0):
            raise ValueError("compression_ratio must be in (0, 1]")
        self.block_tokens = int(block_tokens)
        self.kv_cache_dtype = kv_cache_dtype
        self.raw_bytes_per_token = kv_bytes_per_token(kv_cache_dtype=kv_cache_dtype)
        self.compression_ratio = float(compression_ratio)
        self.blocks: list[KVBlock] = []
        self._next_token = 0

    def append_tokens(
        self,
        token_count: int,
        *,
        label: str = "",
        priority: int = 0,
        reusable: bool = True,
        pinned: bool = False,
        selected: bool = False,
    ) -> list[KVBlock]:
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        made: list[KVBlock] = []
        remaining = int(token_count)
        while remaining > 0:
            take = min(self.block_tokens, remaining)
            block = KVBlock(
                block_id=len(self.blocks),
                token_start=self._next_token,
                token_end=self._next_token + take,
                priority=int(priority),
                label=label,
                reusable=bool(reusable),
                pinned=bool(pinned),
                selected=bool(selected),
            )
            self.blocks.append(block)
            made.append(block)
            self._next_token += take
            remaining -= take
        return made

    def mark_selected(self, block_ids: Iterable[int]) -> None:
        selected = {int(item) for item in block_ids}
        self.blocks = [
            KVBlock(
                block_id=block.block_id,
                token_start=block.token_start,
                token_end=block.token_end,
                priority=block.priority,
                label=block.label,
                reusable=block.reusable,
                pinned=block.pinned,
                selected=(block.selected or block.block_id in selected),
                compressed=block.compressed,
            )
            for block in self.blocks
        ]

    def plan(
        self,
        *,
        budget_mib: float,
        recent_window_tokens: int,
        selected_block_ids: Sequence[int] = (),
        allow_compress: bool = True,
    ) -> KVBlockPlan:
        if budget_mib <= 0:
            raise ValueError("budget_mib must be positive")
        if recent_window_tokens < 0:
            raise ValueError("recent_window_tokens must be non-negative")
        budget_bytes = int(float(budget_mib) * 1024 * 1024)
        selected_ids = {int(item) for item in selected_block_ids}
        total_tokens = self._next_token
        recent_start = max(0, total_tokens - int(recent_window_tokens))
        max_raw_tokens = budget_bytes // self.raw_bytes_per_token

        keep_raw: set[int] = set()
        reasons: dict[int, str] = {}
        for block in self.blocks:
            if block.pinned:
                keep_raw.add(block.block_id)
                reasons[block.block_id] = "pinned"
            elif block.token_end > recent_start:
                keep_raw.add(block.block_id)
                reasons[block.block_id] = "recent_window"
            elif block.selected or block.block_id in selected_ids:
                keep_raw.add(block.block_id)
                reasons[block.block_id] = "selected_reuse"

        raw_tokens = sum(block.token_count for block in self.blocks if block.block_id in keep_raw)
        candidates = sorted(
            (block for block in self.blocks if block.block_id not in keep_raw and block.reusable),
            key=lambda item: (-item.priority, item.token_start),
        )
        for block in candidates:
            if raw_tokens + block.token_count > max_raw_tokens:
                continue
            keep_raw.add(block.block_id)
            reasons[block.block_id] = "budget_reuse"
            raw_tokens += block.token_count

        decisions: list[KVBlockDecision] = []
        for block in self.blocks:
            raw_bytes = block.token_count * self.raw_bytes_per_token
            if block.block_id in keep_raw:
                decisions.append(KVBlockDecision(block, "keep_raw", reasons.get(block.block_id, "keep_raw"), raw_bytes, raw_bytes))
            elif allow_compress and block.reusable:
                effective = int(math.ceil(raw_bytes * self.compression_ratio))
                decisions.append(KVBlockDecision(block, "compress", "old_reusable", raw_bytes, effective))
            else:
                decisions.append(KVBlockDecision(block, "evict", "not_reusable_or_over_budget", raw_bytes, 0))

        plan = KVBlockPlan(
            max_raw_tokens=max_raw_tokens,
            recent_window_tokens=int(recent_window_tokens),
            budget_bytes=budget_bytes,
            budget_mib=float(budget_mib),
            raw_bytes_per_token=self.raw_bytes_per_token,
            decisions=tuple(decisions),
        )
        if plan.over_budget_bytes > 0 and allow_compress:
            plan = self._evict_compressed_until_budget(plan)
        return plan

    def _evict_compressed_until_budget(self, plan: KVBlockPlan) -> KVBlockPlan:
        decisions = list(plan.decisions)
        compressed_indexes = [
            idx for idx, item in enumerate(decisions) if item.action == "compress"
        ]
        compressed_indexes.sort(key=lambda idx: (decisions[idx].block.priority, decisions[idx].block.token_start))
        for idx in compressed_indexes:
            if sum(item.effective_bytes for item in decisions) <= plan.budget_bytes:
                break
            item = decisions[idx]
            decisions[idx] = KVBlockDecision(
                item.block,
                "evict",
                "compressed_over_budget",
                item.raw_bytes,
                0,
            )
        return KVBlockPlan(
            max_raw_tokens=plan.max_raw_tokens,
            recent_window_tokens=plan.recent_window_tokens,
            budget_bytes=plan.budget_bytes,
            budget_mib=plan.budget_mib,
            raw_bytes_per_token=plan.raw_bytes_per_token,
            decisions=tuple(decisions),
        )
