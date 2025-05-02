# src/chunker.py
"""
Text chunking abstractions for the RAG ingestion pipeline.

Classes
-------
    Chunker
        Abstract base class.  One method: split(text) -> list[str].
    FixedSizeChunker
        Splits text into overlapping character windows that respect
        word boundaries (never cuts a word in half).

Usage
-----
    from src.chunker import FixedSizeChunker
    chunker = FixedSizeChunker(chunk_size=512, overlap=64)
    chunks = chunker.split("Long document text here ...")
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from src.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class Chunker(ABC):
    """
    Abstract base class for text chunkers.

    A Chunker converts a single string of text into a list of
    smaller strings (chunks) suitable for embedding and retrieval.

    Sub-classes implement split() with whatever strategy they need
    (fixed size, sentence-aware, semantic, etc.).  The rest of the
    pipeline only depends on this interface, making chunkers swappable.
    """

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """
        Split text into a list of non-empty chunk strings.

        Parameters
        ----------
        text : str
            The full document text to chunk.

        Returns
        -------
        list[str]
            Ordered list of text chunks.  Each chunk is a non-empty
            string.  Returns an empty list if text is empty or
            whitespace-only.
        """


# ---------------------------------------------------------------------------
# Fixed-size chunker
# ---------------------------------------------------------------------------

class FixedSizeChunker(Chunker):
    """
    Splits text into overlapping fixed-size character windows.

    The chunker advances through the text in steps of
    (chunk_size - overlap) characters.  At each position it takes
    chunk_size characters, then walks backwards to the nearest
    whitespace so that no chunk ends mid-word.

    Parameters
    ----------
    chunk_size : int
        Target maximum length of each chunk in characters.
        Defaults to settings.CHUNK_SIZE (512).
    overlap : int
        Number of characters shared between adjacent chunks.
        Defaults to settings.CHUNK_OVERLAP (64).
        Must be strictly less than chunk_size.
    """

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        overlap: int = settings.CHUNK_OVERLAP,
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be less than chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._stride = chunk_size - overlap

    def split(self, text: str) -> list[str]:
        """
        Split text into overlapping word-boundary-respecting chunks.

        Algorithm
        ---------
        1. Start at position 0.
        2. Take up to chunk_size characters ending at the nearest
           whitespace (walking back from chunk_size).
        3. Emit that as a chunk.
        4. Advance start by stride (chunk_size - overlap).
        5. Repeat until the end of the text.

        Parameters
        ----------
        text : str
            Document text to split.

        Returns
        -------
        list[str]
            List of chunk strings, each at most chunk_size characters.
        """
        text = text.strip()
        if not text:
            return []

        chunks: list[str] = []
        text_len = len(text)
        start = 0

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            if end == text_len:
                # Last (or only) chunk — take whatever remains.
                chunk = text[start:end].strip()
                if chunk:
                    chunks.append(chunk)
                break

            # Walk backwards from end to the nearest whitespace so we
            # do not cut in the middle of a word.
            boundary = end
            while boundary > start and not text[boundary - 1].isspace():
                boundary -= 1

            if boundary == start:
                # No whitespace found in the entire window (e.g. a URL
                # or minified code).  Hard-cut at chunk_size.
                boundary = end

            chunk = text[start:boundary].strip()
            if chunk:
                chunks.append(chunk)

            # Advance by stride; the overlap rewinds us by `overlap` chars.
            start += self._stride

        logger.debug(
            "FixedSizeChunker: %d chars → %d chunks "
            "(chunk_size=%d, overlap=%d).",
            text_len,
            len(chunks),
            self.chunk_size,
            self.overlap,
        )
        return chunks
