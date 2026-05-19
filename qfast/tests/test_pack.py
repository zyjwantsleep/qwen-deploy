from __future__ import annotations

from pathlib import Path


def test_source_qpack_exists() -> None:
    assert Path("qwen35/qpack.int4.qpack").exists()


def test_format_doc_exists() -> None:
    assert Path("qfast/pack/format.md").exists()

