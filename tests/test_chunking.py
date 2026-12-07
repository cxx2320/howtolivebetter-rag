"""切块逻辑单元测试。"""

from __future__ import annotations

import pytest

import config
import init_chroma


def unique_text(n: int) -> str:
    """n 个互不相同、无空白的中文字符，便于精确断言重叠。"""
    return "".join(chr(0x4E00 + i) for i in range(n))


def test_short_text_single_chunk():
    assert init_chroma.split_text("生病了先看医生", 100, 10) == ["生病了先看医生"]


def test_empty_and_blank_text():
    assert init_chroma.split_text("") == []
    assert init_chroma.split_text("   \n\n\t  ") == []


def test_chunk_size_respected_and_content_covered():
    text = unique_text(1000)
    chunks = init_chroma.split_text(text, size=200, overlap=30)

    assert len(chunks) >= 5
    assert all(0 < len(c) <= 200 for c in chunks)
    # 首块从开头起，末块到结尾止
    assert chunks[0][0] == text[0]
    assert chunks[-1][-1] == text[-1]
    # 逐块拼接后应覆盖全文（相邻块有重叠，用起点推进验证覆盖）
    rebuilt = chunks[0]
    for chunk in chunks[1:]:
        rebuilt += chunk[30:]
    assert rebuilt == text


def test_overlap_is_exact_for_non_boundary_text():
    text = unique_text(500)
    chunks = init_chroma.split_text(text, size=100, overlap=20)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev[-20:] == nxt[:20]


def test_break_at_paragraph_boundary():
    text = "甲" * 100 + "\n" + "乙" * 100
    chunks = init_chroma.split_text(text, size=150, overlap=10)
    assert chunks[0] == "甲" * 100


def test_default_size_from_config():
    assert init_chroma.split_text.__defaults__ == (config.CHUNK_SIZE, config.CHUNK_OVERLAP)


@pytest.mark.parametrize(
    "size,overlap",
    [(0, 0), (-1, 0), (100, 100), (100, 120), (100, -1)],
)
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        init_chroma.split_text(unique_text(50), size=size, overlap=overlap)


def test_large_overlap_terminates_and_covers():
    text = unique_text(300)
    chunks = init_chroma.split_text(text, size=100, overlap=99)
    assert 0 < len(chunks) <= len(text)
    assert chunks[0][0] == text[0]
    assert chunks[-1][-1] == text[-1]


def test_chunk_id_is_stable_and_distinct():
    a = init_chroma.chunk_id("book/01-不要早死.md", 0)
    b = init_chroma.chunk_id("book/01-不要早死.md", 0)
    c = init_chroma.chunk_id("book/01-不要早死.md", 1)
    d = init_chroma.chunk_id("book/02-不要慢慢死.md", 0)
    assert a == b
    assert len({a, c, d}) == 3
    assert len(a) == 32
