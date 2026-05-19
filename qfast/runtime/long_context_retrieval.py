from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence


TokenCounter = Callable[[str], int]

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
_STOP_TERMS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "in",
    "is",
    "of",
    "or",
    "the",
    "to",
    "use",
    "we",
    "with",
    "about",
    "answer",
    "assistant",
    "current",
    "discussed",
    "notes",
    "please",
    "turn",
    "user",
}


def _default_token_count(text: str) -> int:
    # Conservative fallback for tests and planning when a model tokenizer is not
    # available.  Qwen token counts vary by language, so production callers
    # should pass tokenizer-backed counting.
    return max(1, math.ceil(len(text) / 4))


def _terms(text: str) -> list[str]:
    return [item.lower() for item in _WORD_RE.findall(text) if item.lower() not in _STOP_TERMS]


def _keyword_terms(text: str, *, limit: int) -> list[str]:
    counts = Counter(term for term in _terms(text) if len(term) > 1 or not term.isascii())
    return [term for term, _ in counts.most_common(limit)]


def _shorten(text: str, *, max_chars: int) -> str:
    normalized = " ".join(text.strip().split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max(0, max_chars - 3)].rstrip() + "..."


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    text: str
    turn_index: int


@dataclass
class MemoryChunk:
    chunk_id: str
    messages: list[ConversationMessage]
    token_start: int
    token_end: int
    summary: str
    keywords: tuple[str, ...]
    entities: tuple[str, ...]
    key_facts: tuple[str, ...]
    time_range: tuple[int, int]
    structured_facts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    term_counts: Counter[str] = field(default_factory=Counter)

    @property
    def token_count(self) -> int:
        return max(0, self.token_end - self.token_start)

    @property
    def text(self) -> str:
        return "\n".join(f"{msg.role}: {msg.text}" for msg in self.messages)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: MemoryChunk
    score: float


@dataclass
class PromptPlan:
    prompt: str
    prompt_tokens_est: int
    recent_tokens_est: int
    retrieved_tokens_est: int
    summary_tokens_est: int
    archived_chunk_count: int
    retrieved: list[RetrievedChunk]
    raw_recent_messages: list[ConversationMessage]
    trimmed_recent_messages: int


class LongConversationMemory:
    """Recent-raw plus old-chunk retrieval planner for long qfast chats.

    This class deliberately sits above the CUDA runtime: it decides what text to
    put into a fresh prompt, while the existing qfast decode path remains
    unchanged.  The first target is stable long multi-turn sessions under fixed
    VRAM, not full-context equivalence.
    """

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        chunk_token_target: int = 768,
        raw_recent_tokens: int = 4096,
        summary_max_chars: int = 360,
        keyword_limit: int = 16,
        entity_limit: int = 16,
    ) -> None:
        if chunk_token_target <= 0:
            raise ValueError("chunk_token_target must be positive")
        if raw_recent_tokens <= 0:
            raise ValueError("raw_recent_tokens must be positive")
        self.token_counter = token_counter or _default_token_count
        self.chunk_token_target = int(chunk_token_target)
        self.raw_recent_tokens = int(raw_recent_tokens)
        self.summary_max_chars = int(summary_max_chars)
        self.keyword_limit = int(keyword_limit)
        self.entity_limit = int(entity_limit)
        self.messages: list[ConversationMessage] = []
        self.archived_chunks: list[MemoryChunk] = []
        self._archive_cursor = 0
        self._token_cursor = 0
        self._chunk_counter = 0

    def add_message(self, role: str, text: str) -> ConversationMessage:
        if not role:
            raise ValueError("role is required")
        msg = ConversationMessage(role=role, text=text, turn_index=len(self.messages) + 1)
        self.messages.append(msg)
        return msg

    def archive_stable_prefix(self) -> list[MemoryChunk]:
        """Archive old messages while preserving the configured raw tail."""

        cutoff = self._recent_start_index()
        new_chunks: list[MemoryChunk] = []
        pending: list[ConversationMessage] = []
        pending_tokens = 0

        while self._archive_cursor < cutoff:
            msg = self.messages[self._archive_cursor]
            msg_tokens = self._count_message(msg)
            if pending and pending_tokens + msg_tokens > self.chunk_token_target:
                new_chunks.append(self._make_chunk(pending, pending_tokens))
                pending = []
                pending_tokens = 0
            pending.append(msg)
            pending_tokens += msg_tokens
            self._archive_cursor += 1

        if pending:
            new_chunks.append(self._make_chunk(pending, pending_tokens))
        self.archived_chunks.extend(new_chunks)
        return new_chunks

    def retrieve(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        query_terms = Counter(_terms(query))
        if not query_terms:
            return []
        total_chunks = max(1, len(self.archived_chunks))
        results: list[RetrievedChunk] = []
        for chunk in self.archived_chunks:
            score = 0.0
            chunk_len = sum(chunk.term_counts.values()) or 1
            for term, qtf in query_terms.items():
                tf = chunk.term_counts.get(term, 0)
                if tf <= 0:
                    continue
                doc_freq = sum(1 for item in self.archived_chunks if item.term_counts.get(term, 0) > 0)
                idf = math.log(1.0 + (total_chunks - doc_freq + 0.5) / (doc_freq + 0.5))
                score += qtf * idf * (tf / (tf + 0.5 + 1.5 * chunk_len / 256.0))
            if score > 0.0:
                results.append(RetrievedChunk(chunk=chunk, score=score))
        results.sort(key=lambda item: (-item.score, item.chunk.time_range))
        return results[:top_k]

    def compose_prompt(
        self,
        *,
        system_prompt: str,
        current_user: str,
        top_k: int = 4,
        max_prompt_tokens: int = 12288,
        include_global_summary: bool = True,
    ) -> PromptPlan:
        self.archive_stable_prefix()
        retrieved = self.retrieve(current_user, top_k=top_k)
        recent = self._recent_messages()
        recent_parts = [self._format_message(msg) for msg in recent]
        summary_enabled = bool(include_global_summary and self.archived_chunks)
        trimmed = 0
        while True:
            parts, summary_text, retrieved_text = self._context_parts(
                system_prompt=system_prompt,
                retrieved=retrieved,
                summary_enabled=summary_enabled,
            )
            candidate = "\n".join(parts + recent_parts + [self._format_user_open(current_user)])
            if self.token_counter(candidate) <= max_prompt_tokens:
                prompt = candidate
                break
            if retrieved:
                retrieved = retrieved[:-1]
                continue
            if summary_enabled:
                summary_enabled = False
                continue
            if recent_parts:
                recent_parts.pop(0)
                trimmed += 1
                continue
            prompt = candidate
            break
        return PromptPlan(
            prompt=prompt,
            prompt_tokens_est=self.token_counter(prompt),
            recent_tokens_est=sum(self._count_message(msg) for msg in recent[trimmed:]),
            retrieved_tokens_est=self.token_counter(retrieved_text) if retrieved_text else 0,
            summary_tokens_est=self.token_counter(summary_text) if summary_text else 0,
            archived_chunk_count=len(self.archived_chunks),
            retrieved=retrieved,
            raw_recent_messages=recent[trimmed:],
            trimmed_recent_messages=trimmed,
        )

    def _context_parts(
        self,
        *,
        system_prompt: str,
        retrieved: Sequence[RetrievedChunk],
        summary_enabled: bool,
    ) -> tuple[list[str], str, str]:
        parts: list[str] = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
        summary_text = ""
        if summary_enabled:
            summary_text = self._global_summary()
            parts.append(f"<|im_start|>system\nOlder conversation summary:\n{summary_text}<|im_end|>")
        retrieved_text = self._format_retrieved(retrieved)
        if retrieved_text:
            parts.append(f"<|im_start|>system\nRetrieved older context:\n{retrieved_text}<|im_end|>")
        return parts, summary_text, retrieved_text

    def _recent_start_index(self) -> int:
        total = 0
        for idx in range(len(self.messages) - 1, -1, -1):
            total += self._count_message(self.messages[idx])
            if total > self.raw_recent_tokens:
                return idx + 1
        return 0

    def _recent_messages(self) -> list[ConversationMessage]:
        return self.messages[self._recent_start_index() :]

    def _count_message(self, msg: ConversationMessage) -> int:
        return self.token_counter(f"{msg.role}: {msg.text}")

    def _make_chunk(self, messages: Sequence[ConversationMessage], token_count: int) -> MemoryChunk:
        text = "\n".join(f"{msg.role}: {msg.text}" for msg in messages)
        keywords = tuple(_keyword_terms(text, limit=self.keyword_limit))
        entities = tuple(self._entities(text)[: self.entity_limit])
        token_start = self._token_cursor
        token_end = token_start + token_count
        self._token_cursor = token_end
        self._chunk_counter += 1
        return MemoryChunk(
            chunk_id=f"chunk_{self._chunk_counter:06d}_{token_start}_{token_end}",
            messages=list(messages),
            token_start=token_start,
            token_end=token_end,
            summary=_shorten(text, max_chars=self.summary_max_chars),
            keywords=keywords,
            entities=entities,
            key_facts=tuple(self._key_facts(text)),
            structured_facts=self._structured_facts(text),
            time_range=(messages[0].turn_index, messages[-1].turn_index),
            term_counts=Counter(_terms(text)),
        )

    def _entities(self, text: str) -> list[str]:
        seen: set[str] = set()
        values: list[str] = []
        for item in re.findall(r"\b[A-Z][A-Za-z0-9_./-]{2,}\b|[\u4e00-\u9fff]{2,}", text):
            if item not in seen:
                seen.add(item)
                values.append(item)
        return values

    def _key_facts(self, text: str) -> list[str]:
        facts: list[str] = []
        patterns = (
            r"[^.\n]*(?:remember|recorded|fact|codename|secret|policy|ticket|decision|deadline|owner)[^.\n]*[.\n]",
            r"[^。\n]*(?:记住|事实|代号|编号|策略|决定|负责人|截止)[^。\n]*[。\n]",
        )
        for pattern in patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                value = _shorten(match.strip(), max_chars=220)
                if value and value not in facts:
                    facts.append(value)
        if not facts:
            for entity in self._entities(text)[:4]:
                facts.append(f"entity: {entity}")
        return facts[:8]

    def _structured_facts(self, text: str) -> dict[str, tuple[str, ...]]:
        rows = {
            "key_decisions": self._extract_labeled_facts(
                text,
                (
                    "decision",
                    "decide",
                    "decided",
                    "default",
                    "policy",
                    "keep",
                    "prefer",
                    "route",
                    "strategy",
                    "决定",
                    "默认",
                    "策略",
                    "保持",
                    "优先",
                ),
            ),
            "default_strategy": self._extract_labeled_facts(
                text,
                (
                    "default",
                    "normal loop",
                    "splitseq",
                    "tile64",
                    "fused mlp",
                    "qkvz off",
                    "默认",
                    "当前默认",
                ),
            ),
            "excluded_paths": self._extract_labeled_facts(
                text,
                (
                    "exclude",
                    "excluded",
                    "disable",
                    "not default",
                    "do not default",
                    "graph",
                    "qkvz v1",
                    "qkvz v2",
                    "split projection",
                    "split down",
                    "排除",
                    "不要默认",
                    "暂时不",
                ),
            ),
            "experiment_results": self._extract_labeled_facts(
                text,
                (
                    "pass",
                    "fail",
                    "failed",
                    "result",
                    "regression",
                    "quality",
                    "correctness",
                    "stable",
                    "unstable",
                    "通过",
                    "失败",
                    "结果",
                    "稳定",
                ),
            ),
            "numeric_results": self._extract_numeric_facts(text),
            "files_tools": self._extract_file_tool_facts(text),
        }
        return {name: tuple(values[:6]) for name, values in rows.items() if values}

    def _extract_labeled_facts(self, text: str, needles: Sequence[str]) -> list[str]:
        facts: list[str] = []
        for sentence in self._sentences(text):
            lower = sentence.lower()
            if any(needle.lower() in lower for needle in needles):
                value = _shorten(sentence, max_chars=260)
                if value and value not in facts:
                    facts.append(value)
        return facts

    def _extract_numeric_facts(self, text: str) -> list[str]:
        facts: list[str] = []
        numeric = re.compile(r"\b\d+(?:\.\d+)?\s*(?:k|K|tokens?|MiB|ms/token|ms|tok/s|x|%)?\b")
        for sentence in self._sentences(text):
            if numeric.search(sentence):
                value = _shorten(sentence, max_chars=240)
                if value and value not in facts:
                    facts.append(value)
        return facts[:8]

    def _extract_file_tool_facts(self, text: str) -> list[str]:
        facts: list[str] = []
        pattern = re.compile(r"\b[\w./-]+\.(?:py|json|md|cu|cpp|h|toml|txt)\b|\bQFAST_[A-Z0-9_]+\b")
        for sentence in self._sentences(text):
            if pattern.search(sentence):
                value = _shorten(sentence, max_chars=240)
                if value and value not in facts:
                    facts.append(value)
        return facts[:8]

    def _sentences(self, text: str) -> list[str]:
        rows = []
        for part in re.split(r"(?<=[.!?。！？])\s+|[\n\r]+", text):
            value = part.strip(" -\t")
            if value:
                rows.append(value)
        return rows

    def _global_summary(self) -> str:
        rows = []
        for chunk in self.archived_chunks[-8:]:
            labels = ", ".join(chunk.keywords[:6])
            rows.append(f"- turns {chunk.time_range[0]}-{chunk.time_range[1]}: {chunk.summary} keywords=[{labels}]")
        return "\n".join(rows)

    def _format_structured_facts(self, chunk: MemoryChunk) -> str:
        if not chunk.structured_facts:
            return ""
        rows = []
        labels = {
            "key_decisions": "key_decisions",
            "default_strategy": "default_strategy",
            "excluded_paths": "excluded_paths",
            "experiment_results": "experiment_results",
            "numeric_results": "numeric_results",
            "files_tools": "files_tools",
        }
        for name in labels:
            values = chunk.structured_facts.get(name)
            if values:
                rows.append(f"{labels[name]}: {'; '.join(values[:4])}")
        return "\n".join(rows)

    def _format_retrieved(self, retrieved: Iterable[RetrievedChunk]) -> str:
        rows = []
        for item in retrieved:
            chunk = item.chunk
            labels = ", ".join(chunk.keywords[:8])
            rows.append(
                f"[{chunk.chunk_id} turns {chunk.time_range[0]}-{chunk.time_range[1]} score={item.score:.3f}]\n"
                f"summary: {chunk.summary}\nkeywords: {labels}"
                + (f"\nkey_facts: {'; '.join(chunk.key_facts[:4])}" if chunk.key_facts else "")
                + (f"\n{self._format_structured_facts(chunk)}" if chunk.structured_facts else "")
            )
        return "\n\n".join(rows)

    def _format_message(self, msg: ConversationMessage) -> str:
        return f"<|im_start|>{msg.role}\n{msg.text}<|im_end|>"

    def _format_user_open(self, text: str) -> str:
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
