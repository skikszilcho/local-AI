# src/__init__.py
"""
RAG Pipeline — source package.
This file marks src/ as a Python package.
Import from submodules directly:
    from src.config import settings
    from src.embeddings import embed
    from src.vector_store import ensure_collection, upsert_vectors, search
    from src.extractors import extract_text
    from src.chunker import FixedSizeChunker
    from src.ingest import ingest_file
    from src.watcher import watch
"""