from __future__ import annotations

from pathlib import Path


def test_runtime_header_exists() -> None:
    assert Path("qfast/runtime/qfast.h").exists()


def test_decode_scaffold_exists() -> None:
    assert Path("qfast/runtime/decode.cpp").exists()

