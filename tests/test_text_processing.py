"""
Unit tests for text extraction and the two chunking strategies.
These are plain functions, so no database or API is needed.
"""

import pytest

from app.core.exceptions import BadRequestError, UnsupportedFileError
from app.models.enums import ChunkingStrategy
from app.services.chunking import chunk_text, split_sentences
from app.services.text_extraction import clean_text, extract_text
from tests.pdf_helper import make_pdf

# ---------- extraction ----------


def test_extract_txt() -> None:
    assert extract_text("notes.txt", b"Hello   world\r\n\r\n\r\nBye") == "Hello world\n\nBye"


def test_extract_txt_with_bom_and_latin1() -> None:
    assert extract_text("a.TXT", "﻿Café".encode()) == "Café"
    assert extract_text("b.txt", "Café".encode("latin-1")) == "Café"


def test_extract_pdf_reads_every_page() -> None:
    pdf = make_pdf(["First page text.", "Second page text."])
    text = extract_text("doc.pdf", pdf)
    assert "First page text." in text
    assert "Second page text." in text


def test_broken_pdf_is_a_bad_request() -> None:
    with pytest.raises(BadRequestError):
        extract_text("broken.pdf", b"this is not a pdf")


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileError):
        extract_text("photo.png", b"...")


def test_clean_text_keeps_paragraphs() -> None:
    assert clean_text("  a \t b \n\n\n\n c  ") == "a b\n\nc"


# ---------- fixed chunking ----------


def test_fixed_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(400))  # about 3,000 characters
    chunks = chunk_text(text, ChunkingStrategy.FIXED, chunk_size=200, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    # Overlap: the end of one chunk appears again at the start of the next
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert first.split()[-1] in second
    # Nothing is lost: every word is in some chunk
    assert all(any(f"word{i}" in c.split() for c in chunks) for i in range(400))


def test_fixed_does_not_cut_words() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta"
    chunks = chunk_text(text, ChunkingStrategy.FIXED, chunk_size=20, chunk_overlap=0)
    words = set(text.split())
    for chunk in chunks:
        assert set(chunk.split()) <= words


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("Just one line.", ChunkingStrategy.FIXED, 100, 10) == ["Just one line."]
    assert chunk_text("Just one line.", ChunkingStrategy.SENTENCE, 100, 10) == ["Just one line."]


# ---------- sentence chunking ----------


def test_split_sentences() -> None:
    text = "Hi there. How are you? Great!\n\nNew paragraph"
    assert split_sentences(text) == ["Hi there.", "How are you?", "Great!", "New paragraph"]


def test_sentence_chunks_keep_sentences_whole() -> None:
    sentences = [f"This is sentence number {i}." for i in range(30)]
    chunks = chunk_text(" ".join(sentences), ChunkingStrategy.SENTENCE, chunk_size=120, chunk_overlap=0)

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    # Every chunk is made only of complete sentences
    for chunk in chunks:
        for part in split_sentences(chunk):
            assert part in sentences


def test_sentence_chunks_overlap_repeats_last_sentence() -> None:
    sentences = [f"Sentence {i} is here." for i in range(20)]
    chunks = chunk_text(" ".join(sentences), ChunkingStrategy.SENTENCE, chunk_size=100, chunk_overlap=30)
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert split_sentences(first)[-1] == split_sentences(second)[0]


def test_very_long_sentence_is_still_split() -> None:
    long_sentence = "x" * 50 + " " + "y" * 50 + " " + "z" * 50  # no full stops at all
    chunks = chunk_text(long_sentence, ChunkingStrategy.SENTENCE, chunk_size=60, chunk_overlap=0)
    assert all(len(chunk) <= 60 for chunk in chunks)


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("text", ChunkingStrategy.FIXED, size, overlap)
