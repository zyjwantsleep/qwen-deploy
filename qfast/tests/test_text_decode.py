from __future__ import annotations

from pathlib import Path

from qfast.runtime.text_decode import decode_token_ids, unicode_escape_for_terminal
from qfast.tools.profile_prefill_chunks import load_tokenizer


def test_qwen_chinese_roundtrip_decodes_to_unicode_text():
    tokenizer = load_tokenizer(Path("models/Qwen3.5-4B"))
    text = "你好！我是 Qwen3.5，阿里巴巴推出的大语言模型。"
    ids = tokenizer.encode(text).ids

    decoded = decode_token_ids(tokenizer, ids)

    assert decoded == text
    assert "你好" in decoded
    assert "ä½" not in decoded


def test_unicode_escape_for_terminal_is_ascii_safe():
    assert unicode_escape_for_terminal("你好") == "\\u4f60\\u597d"
