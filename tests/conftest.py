# tests/conftest.py
"""
Pytest configuration and shared fixtures for the RAG pipeline test suite.
conftest.py is automatically loaded by pytest before any tests run.
Fixtures defined here are available to all test files without importing.
What this file does:
1. Configures logging so test output is readable.
2. Loads .env file so environment variables are available in tests.
3. Provides shared fixtures used across multiple test files.
"""
from __future__ import annotations
import logging
import os
import pytest
def pytest_configure(config: pytest.Config) -> None:
    """
    Called by pytest before test collection begins.
    Sets up logging and loads environment variables from .env file
    so tests can run without manually exporting variables.
    Parameters
    ----------
    config : pytest.Config
        The pytest configuration object (provided by pytest automatically).
    """
    # Configure logging for tests.
    # Use a simple format that shows the test module and message.
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Suppress noisy third-party loggers during tests.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    # Load .env file if it exists.
    # This allows running tests locally without manually exporting variables.
    # python-dotenv does nothing if .env does not exist, so
    # this is safe to call unconditionally.
    try:
        from dotenv import load_dotenv
        env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
        if os.path.exists(env_path):
            load_dotenv(env_path)
            logging.getLogger(__name__).debug(
                "Loaded environment variables from .env file."
            )
        else:
            logging.getLogger(__name__).debug(
                ".env file not found — using system environment variables only."
            )
    except ImportError:
        logging.getLogger(__name__).warning(
            "python-dotenv not installed. "
            "Install it with: pip install python-dotenv"
        )
def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """
    Called after pytest collects all tests but before running them.
    Adds an 'integration' marker to any test that uses the
    requires_stack decorator, making it easy to filter them:
        pytest -m "not integration"   # unit tests only
        pytest -m integration          # integration tests only
    Parameters
    ----------
    config : pytest.Config
        The pytest configuration object.
    items : list[pytest.Item]
        All collected test items.
    """
    for item in items:
        # If a test has skipif markers related to Docker stack,
        # also tag it with the integration marker.
        if any(
            "Docker stack" in str(mark.kwargs.get("reason", ""))
            for mark in item.iter_markers("skipif")
        ):
            item.add_marker(pytest.mark.integration)
# ---------------------------------------------------------------------------
# Shared fixtures available to all test files
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def embedding_url() -> str:
    """
    Return the embedding server URL from settings.
    session scope means this is created once for the entire test run.
    Returns
    -------
    str
        The embedding server base URL.
    """
    from src.config import settings
    return settings.EMBEDDING_URL
@pytest.fixture(scope="session")
def qdrant_url() -> str:
    """
    Return the Qdrant URL from settings.
    Returns
    -------
    str
        The Qdrant base URL.
    """
    from src.config import settings
    return settings.QDRANT_URL
@pytest.fixture(scope="session")
def embedding_dim() -> int:
    """
    Return the configured embedding dimension.
    Returns
    -------
    int
        Expected vector dimension (1024 for Qwen3-Embedding-0.6B).
    """
    from src.config import settings
    return settings.EMBEDDING_DIM