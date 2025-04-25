# src/config.py
"""
Centralised configuration management for the RAG pipeline.
Usage
-----
    from src.config import settings
    print(settings.QDRANT_URL)
    print(settings.COLLECTION_MAP[".pdf"])
Never call os.getenv() directly in other modules.
Always go through this module so that:
  1. All variables are documented in one place.
  2. Type conversion (str -> int) happens once.
  3. Validation and defaults are consistent.
  4. Tests can substitute a different Settings instance easily.
"""
from __future__ import annotations
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict
logger = logging.getLogger(__name__)
def _get_int(key: str, default: int) -> int:
    """
    Read an environment variable and convert it to int.
    If the variable is missing, return default.
    If the variable is set but not a valid integer, log a warning
    and return default rather than crashing.
    Parameters
    ----------
    key : str
        Environment variable name, e.g. "CHUNK_SIZE".
    default : int
        Fallback value when the variable is absent or invalid.
    Returns
    -------
    int
        The resolved integer value.
    """
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Environment variable %s='%s' is not a valid integer. "
            "Using default %d.",
            key,
            raw,
            default,
        )
        return default
def _get_path(key: str, default: str) -> Path:
    """
    Read an environment variable and convert it to a Path.
    Parameters
    ----------
    key : str
        Environment variable name, e.g. "INBOX_DIR".
    default : str
        Fallback string path when variable is absent.
    Returns
    -------
    Path
        Resolved Path object.
    """
    return Path(os.getenv(key, default))
def _build_collection_map() -> Dict[str, str]:
    """
    Return the file-extension-to-Qdrant-collection routing map.
    Each key is a lowercase file extension including the leading dot.
    Each value is the Qdrant collection name that stores those documents.
    Keeping all extensions that belong to the same logical category
    pointing at the same collection means retrieval queries run against
    a focused set of vectors rather than mixing all document types.
    Returns
    -------
    Dict[str, str]
        Mapping of file extension to collection name.
    """
    return {
        # Plain text and Markdown → notes
        ".txt":  "notes",
        ".md":   "notes",
        # PDFs → pdfs
        ".pdf":  "pdfs",
        # Word and PowerPoint → docs
        ".docx": "docs",
        ".pptx": "docs",
        # Spreadsheets → sheets
        ".xlsx": "sheets",
        ".csv":  "sheets",
        # Web → web
        ".html": "web",
        ".htm":  "web",
        # Code (AST-extractable and config/data files) → code
        ".py":   "code",
        ".js":   "code",
        ".ts":   "code",
        ".go":   "code",
        ".java": "code",
        ".c":    "code",
        ".cpp":  "code",
        ".h":    "code",
        ".sh":   "code",
        ".bash": "code",
        ".sql":  "code",
        ".yaml": "code",
        ".yml":  "code",
        ".json": "code",
        ".toml": "code",
    }
@dataclass(frozen=True)
class Settings:
    """
    Immutable application settings resolved from environment variables.
    frozen=True prevents accidental mutation after construction.
    All fields have defaults so the app starts without any .env file,
    which is useful for local development and unit tests.
    Attributes
    ----------
    EMBEDDING_URL : str
        Base URL of the llama.cpp embedding server.
        Embeddings module POSTs to {EMBEDDING_URL}/v1/embeddings.
    EMBEDDING_MODEL_NAME : str
        Model name sent in the /v1/embeddings request body.
        The llama.cpp server validates this field even though only one
        model is loaded at a time.
    QDRANT_URL : str
        Base URL of the Qdrant REST API.
    INBOX_DIR : Path
        Directory where new documents arrive for processing.
    PROCESSED_DIR : Path
        Directory where successfully processed documents are moved.
    UNPROCESSED_DIR : Path
        Directory where failed documents are moved for inspection.
    CHUNK_SIZE : int
        Target size of each text chunk in characters.
        512 is a good starting point for most embedding models.
        Larger = more context per chunk but lower retrieval precision.
        Smaller = higher retrieval precision but may lose context.
    CHUNK_OVERLAP : int
        Characters shared between adjacent chunks.
        Prevents information loss at chunk boundaries.
        64 is ~12% of 512, a commonly used heuristic.
    EMBEDDING_DIM : int
        Output dimension of the active embedding model.
        MUST match the model exactly or Qdrant will reject vectors.
        Qwen3-Embedding-0.6B outputs 1024 dimensions.
    COLLECTION_MAP : Dict[str, str]
        Routes file extensions to Qdrant collection names.
    """
    # ------------------------------------------------------------------
    # Service URLs
    # ------------------------------------------------------------------
    EMBEDDING_URL: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_URL", "http://embedding-server:8081"
        )
    )
    EMBEDDING_MODEL_NAME: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL_NAME", "Qwen3-Embedding-0.6B-Q8_0"
        )
    )
    QDRANT_URL: str = field(
        default_factory=lambda: os.getenv(
            "QDRANT_URL", "http://qdrant:6333"
        )
    )
    # ------------------------------------------------------------------
    # Directory paths
    # ------------------------------------------------------------------
    INBOX_DIR: Path = field(
        default_factory=lambda: _get_path("INBOX_DIR", "./data/inbox")
    )
    PROCESSED_DIR: Path = field(
        default_factory=lambda: _get_path("PROCESSED_DIR", "./data/processed")
    )
    UNPROCESSED_DIR: Path = field(
        default_factory=lambda: _get_path("UNPROCESSED_DIR", "./data/unprocessed")
    )
    # ------------------------------------------------------------------
    # Chunking parameters
    # ------------------------------------------------------------------
    CHUNK_SIZE: int = field(
        default_factory=lambda: _get_int("CHUNK_SIZE", 512)
    )
    CHUNK_OVERLAP: int = field(
        default_factory=lambda: _get_int("CHUNK_OVERLAP", 64)
    )
    # ------------------------------------------------------------------
    # Embedding parameters
    # ------------------------------------------------------------------
    EMBEDDING_DIM: int = field(
        default_factory=lambda: _get_int("EMBEDDING_DIM", 1024)
    )
    # ------------------------------------------------------------------
    # Collection routing
    # ------------------------------------------------------------------
    COLLECTION_MAP: Dict[str, str] = field(
        default_factory=_build_collection_map
    )
    # ------------------------------------------------------------------
    # Post-init validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        """
        Validate settings after construction and log a summary.
        dataclass frozen=True means we cannot assign to fields here,
        but we can read them for validation purposes.
        Raises ValueError for any setting that would cause a runtime
        failure later, so problems surface at startup rather than
        mid-processing.
        """
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be less than "
                f"CHUNK_SIZE ({self.CHUNK_SIZE}). "
                f"Overlap greater than or equal to chunk size would cause "
                f"infinite loops in chunking logic."
            )
        if self.EMBEDDING_DIM <= 0:
            raise ValueError(
                f"EMBEDDING_DIM ({self.EMBEDDING_DIM}) must be a positive integer."
            )
        if not self.EMBEDDING_URL.startswith(("http://", "https://")):
            raise ValueError(
                f"EMBEDDING_URL ('{self.EMBEDDING_URL}') must start with "
                f"http:// or https://"
            )
        if not self.QDRANT_URL.startswith(("http://", "https://")):
            raise ValueError(
                f"QDRANT_URL ('{self.QDRANT_URL}') must start with "
                f"http:// or https://"
            )
        logger.info(
            "Settings loaded — EMBEDDING_URL=%s | QDRANT_URL=%s | "
            "CHUNK_SIZE=%d | CHUNK_OVERLAP=%d | EMBEDDING_DIM=%d",
            self.EMBEDDING_URL,
            self.QDRANT_URL,
            self.CHUNK_SIZE,
            self.CHUNK_OVERLAP,
            self.EMBEDDING_DIM,
        )
# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------
# Instantiated once when the module is first imported.
# Every other module does:
#
#     from src.config import settings
#
# and gets this exact same object — Python's import system caches
# module objects so __post_init__ only runs once per process.
# ------------------------------------------------------------------
settings = Settings()