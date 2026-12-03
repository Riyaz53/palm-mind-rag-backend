"""
Fake versions of the external services, used only in tests.

They follow the same interfaces (Protocols) as the real classes, which is why
the app accepts them without any change.
"""

import hashlib
import re
from collections.abc import Sequence

DIMENSIONS = 64


class FakeEmbedder:
    """
    A "bag of words" embedder: each word adds 1 to a slot chosen by its hash.
    Texts sharing words get similar vectors, so search really works in tests,
    without calling Gemini.
    """

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vector[slot] += 1.0
        vector[0] += 0.01  # never an all-zero vector (cosine needs a length)
        return vector
