"""
The two chunking strategies.

Why chunk at all? An embedding is one vector for a whole piece of text. If the
piece is a 40-page PDF, the vector is a blurry average and search gets poor.
Small chunks give sharp vectors, so a question finds the exact paragraph.

1. FIXED:    cut every `chunk_size` characters. The next chunk starts
             `chunk_overlap` characters before the previous one ended, so a
             sentence cut at the border still appears whole in one chunk.
             Simple and predictable, but it can cut sentences in half.

2. SENTENCE: split into sentences, then add whole sentences to a chunk until
             it would pass `chunk_size`. Overlap = the last sentences of the
             previous chunk (up to `chunk_overlap` characters). Chunks are
             cleaner to read, but their sizes vary.
"""

import re

from app.models.enums import ChunkingStrategy

# A sentence ends at . ! or ? followed by whitespace, or at a blank line
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk_text(text: str, strategy: ChunkingStrategy, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks using the chosen strategy."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")

    if strategy == ChunkingStrategy.FIXED:
        return fixed_size_chunks(text, chunk_size, chunk_overlap)
    return sentence_chunks(text, chunk_size, chunk_overlap)


def fixed_size_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Don't cut a word in half: move the end back to the last space,
        # as long as that still leaves a reasonable chunk.
        if end < len(text):
            last_space = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        # Step back by the overlap for the next chunk, but always move forward
        start = max(end - chunk_overlap, start + 1)

    return chunks


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in _SENTENCE_BREAK.split(text) if sentence.strip()]


def sentence_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    # A single "sentence" longer than a chunk (e.g. a table with no full stops)
    # is cut with the fixed strategy, so no chunk is ever too big.
    sentences: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) > chunk_size:
            sentences.extend(fixed_size_chunks(sentence, chunk_size, 0))
        else:
            sentences.append(sentence)

    chunks: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        if current and _joined_length([*current, sentence]) > chunk_size:
            chunks.append(" ".join(current))
            # Start the next chunk with the tail of this one (the overlap),
            # dropping overlap sentences if the new sentence wouldn't fit.
            current = _overlap_tail(current, chunk_overlap)
            while current and _joined_length([*current, sentence]) > chunk_size:
                current.pop(0)
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return chunks


def _joined_length(sentences: list[str]) -> int:
    # Length of the sentences joined with single spaces
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def _overlap_tail(sentences: list[str], max_chars: int) -> list[str]:
    """The last few sentences whose total length fits in max_chars."""
    tail: list[str] = []
    for sentence in reversed(sentences):
        if _joined_length([sentence, *tail]) > max_chars:
            break
        tail.insert(0, sentence)
    return tail
