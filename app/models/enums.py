"""
Fixed lists of allowed values, shared by models, schemas and services.
"""

from enum import StrEnum


class ChunkingStrategy(StrEnum):
    # Cut the text every N characters (with some overlap)
    FIXED = "fixed"
    # Group whole sentences together until the chunk is about N characters
    SENTENCE = "sentence"
