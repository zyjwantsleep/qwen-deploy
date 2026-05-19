from __future__ import annotations

from typing import Sequence


def decode_token_ids(tokenizer, token_ids: Sequence[int]) -> str:
    """Decode token ids to Python text.

    Keep this as the single qfast decode entrypoint.  The local WSL/PowerShell
    terminal bridge can display UTF-8 text as mojibake, but tokenizer.decode()
    returns correct Python Unicode for Qwen token ids.
    """

    return tokenizer.decode([int(token_id) for token_id in token_ids])


def unicode_escape_for_terminal(text: str) -> str:
    """ASCII-safe representation for terminals that mangle UTF-8 output."""

    return text.encode("unicode_escape").decode("ascii")
