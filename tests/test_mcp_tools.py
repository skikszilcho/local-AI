# tests/test_mcp_tools.py
"""
Unit tests for the MCP server tools and auth middleware.

These tests do NOT require the Docker stack — all external dependencies
(embed(), ingest_file(), QdrantClient) are mocked with unittest.mock.

Test coverage
-------------
    test_search_knowledge_calls_embed_and_search
        Mocks embed() and vector_store.search(); asserts correct collection
        is queried and the returned shape matches {text, source_file, score}.

    test_search_knowledge_empty_query_raises
        Asserts ValueError when query is empty.

    test_ingest_document_calls_ingest_file
        Mocks ingest_file(); asserts the returned dict has the correct keys.

    test_ingest_document_missing_file_raises
        Asserts FileNotFoundError when the path does not exist.

    test_list_knowledge_base_returns_all_collections
        Mocks QdrantClient; asserts all collection names from COLLECTION_MAP
        appear in the result.

    test_no_auth_middleware_always_passes
        NoAuthMiddleware.verify({}) must always return True.

    test_bearer_token_middleware_correct_token
        BearerTokenMiddleware passes with the right token.

    test_bearer_token_middleware_wrong_token
        BearerTokenMiddleware rejects wrong or missing token.

    test_get_auth_middleware_none
        get_auth_middleware() returns NoAuthMiddleware when MCP_AUTH_MODE=none.

    test_get_auth_middleware_bearer
        get_auth_middleware() returns BearerTokenMiddleware with a key set.

    test_get_auth_middleware_bearer_no_key_raises
        get_auth_middleware() raises ValueError when MCP_AUTH_MODE=bearer
        but MCP_API_KEY is absent.
"""
from __future__ import annotations

import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Auth middleware tests (pure unit — no mocking of external services)
# ---------------------------------------------------------------------------

class TestNoAuthMiddleware:
    def test_always_returns_true_empty_headers(self):
        from src.auth import NoAuthMiddleware
        m = NoAuthMiddleware()
        assert m.verify({}) is True

    def test_always_returns_true_with_headers(self):
        from src.auth import NoAuthMiddleware
        m = NoAuthMiddleware()
        assert m.verify({"Authorization": "Bearer wrong"}) is True

    def test_always_returns_true_multiple_calls(self):
        from src.auth import NoAuthMiddleware
        m = NoAuthMiddleware()
        for _ in range(5):
            assert m.verify({}) is True


class TestBearerTokenMiddleware:
    def test_correct_token_passes(self):
        from src.auth import BearerTokenMiddleware
        m = BearerTokenMiddleware("secret123")
        assert m.verify({"authorization": "Bearer secret123"}) is True

    def test_wrong_token_rejected(self):
        from src.auth import BearerTokenMiddleware
        m = BearerTokenMiddleware("secret123")
        assert m.verify({"authorization": "Bearer wrongtoken"}) is False

    def test_missing_header_rejected(self):
        from src.auth import BearerTokenMiddleware
        m = BearerTokenMiddleware("secret123")
        assert m.verify({}) is False

    def test_case_insensitive_header_key(self):
        from src.auth import BearerTokenMiddleware
        m = BearerTokenMiddleware("abc")
        # HTTP headers are case-insensitive.
        assert m.verify({"Authorization": "Bearer abc"}) is True
        assert m.verify({"AUTHORIZATION": "Bearer abc"}) is True

    def test_empty_expected_token_raises(self):
        from src.auth import BearerTokenMiddleware
        with pytest.raises(ValueError, match="non-empty"):
            BearerTokenMiddleware("")

    def test_missing_bearer_prefix_rejected(self):
        from src.auth import BearerTokenMiddleware
        m = BearerTokenMiddleware("secret")
        # Must include "Bearer " prefix.
        assert m.verify({"authorization": "secret"}) is False


class TestGetAuthMiddleware:
    def test_default_mode_returns_no_auth(self):
        from src.auth import NoAuthMiddleware, get_auth_middleware
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MCP_AUTH_MODE", None)
            result = get_auth_middleware()
        assert isinstance(result, NoAuthMiddleware)

    def test_mode_none_returns_no_auth(self):
        from src.auth import NoAuthMiddleware, get_auth_middleware
        with patch.dict(os.environ, {"MCP_AUTH_MODE": "none"}):
            result = get_auth_middleware()
        assert isinstance(result, NoAuthMiddleware)

    def test_mode_bearer_with_key_returns_bearer(self):
        from src.auth import BearerTokenMiddleware, get_auth_middleware
        with patch.dict(os.environ, {"MCP_AUTH_MODE": "bearer", "MCP_API_KEY": "mykey"}):
            result = get_auth_middleware()
        assert isinstance(result, BearerTokenMiddleware)

    def test_mode_bearer_without_key_raises(self):
        from src.auth import get_auth_middleware
        env = {"MCP_AUTH_MODE": "bearer"}
        env_no_key = {k: v for k, v in os.environ.items() if k != "MCP_API_KEY"}
        env_no_key["MCP_AUTH_MODE"] = "bearer"
        with patch.dict(os.environ, env_no_key, clear=True):
            with pytest.raises(ValueError, match="MCP_API_KEY"):
                get_auth_middleware()

    def test_unknown_mode_raises(self):
        from src.auth import get_auth_middleware
        with patch.dict(os.environ, {"MCP_AUTH_MODE": "oauth2"}):
            with pytest.raises(ValueError, match="Unknown MCP_AUTH_MODE"):
                get_auth_middleware()


# ---------------------------------------------------------------------------
# MCP tool tests (mock embed, ingest_file, QdrantClient)
# ---------------------------------------------------------------------------

def _make_fake_search_result(text: str, source_file: str, score: float) -> dict:
    return {
        "text": text,
        "payload": {"source_file": source_file, "text": text},
        "score": score,
        "id": "fake-id",
    }


class TestSearchKnowledge:
    def test_returns_correct_shape(self):
        """search_knowledge must return list of {text, source_file, score}."""
        fake_vector = [0.1] * 1024
        fake_results = [
            _make_fake_search_result("Python is great.", "notes.txt", 0.95),
            _make_fake_search_result("ML is fun.", "ml.txt", 0.88),
        ]

        with (
            patch("src.mcp_server.embed", return_value=[fake_vector]),
            patch("src.mcp_server.ensure_collection"),
            patch("src.mcp_server.search", return_value=fake_results),
        ):
            from src.mcp_server import search_knowledge
            results = search_knowledge(query="Python", collection="notes", top_k=2)

        assert isinstance(results, list)
        assert len(results) == 2
        for r in results:
            assert "text" in r
            assert "source_file" in r
            assert "score" in r

    def test_correct_collection_passed_to_search(self):
        """search_knowledge must forward the collection argument to vector_store.search."""
        fake_vector = [0.0] * 1024

        with (
            patch("src.mcp_server.embed", return_value=[fake_vector]),
            patch("src.mcp_server.ensure_collection"),
            patch("src.mcp_server.search", return_value=[]) as mock_search,
        ):
            from src.mcp_server import search_knowledge
            search_knowledge(query="test", collection="code", top_k=3)

        mock_search.assert_called_once()
        call_kwargs = mock_search.call_args
        assert call_kwargs.kwargs.get("collection") == "code" or call_kwargs.args[0] == "code"

    def test_empty_query_raises(self):
        from src.mcp_server import search_knowledge
        with pytest.raises(ValueError, match="empty"):
            search_knowledge(query="   ")

    def test_scores_rounded_to_4dp(self):
        fake_vector = [0.0] * 1024
        fake_results = [_make_fake_search_result("text", "f.txt", 0.912345678)]

        with (
            patch("src.mcp_server.embed", return_value=[fake_vector]),
            patch("src.mcp_server.ensure_collection"),
            patch("src.mcp_server.search", return_value=fake_results),
        ):
            from src.mcp_server import search_knowledge
            results = search_knowledge("hello")

        # score must be rounded to 4 decimal places.
        assert results[0]["score"] == round(0.912345678, 4)


class TestIngestDocument:
    def test_returns_summary_dict(self, tmp_path):
        """ingest_document must return {status, collection, chunks, source_file}."""
        # Create a real temporary file so Path.exists() passes.
        test_file = tmp_path / "sample.txt"
        test_file.write_text("hello world")

        fake_result = {
            "status": "success",
            "collection": "notes",
            "chunks": 1,
            "source_file": "sample.txt",
        }

        with (
            patch("src.mcp_server.ingest_file", return_value=fake_result),
            patch("src.mcp_server.settings") as mock_settings,
        ):
            mock_settings.INBOX_DIR = tmp_path
            mock_settings.EMBEDDING_DIM = 1024
            from src.mcp_server import ingest_document
            result = ingest_document(filepath=str(test_file))

        assert result["status"] == "success"
        assert result["collection"] == "notes"
        assert result["chunks"] == 1
        assert "source_file" in result

    def test_missing_file_raises(self, tmp_path):
        with (
            patch("src.mcp_server.settings") as mock_settings,
        ):
            mock_settings.INBOX_DIR = tmp_path
            from src.mcp_server import ingest_document
            with pytest.raises(FileNotFoundError):
                ingest_document(filepath=str(tmp_path / "nonexistent.txt"))


class TestListKnowledgeBase:
    def test_all_collections_present_in_output(self):
        """list_knowledge_base must include every collection from COLLECTION_MAP."""
        from src.config import settings

        unique_collections = set(settings.COLLECTION_MAP.values())

        # Mock the Qdrant client so no real connection is made.
        mock_client = MagicMock()
        mock_collection_info = MagicMock()
        mock_collection_info.vectors_count = 42
        mock_client.get_collection.return_value = mock_collection_info

        # scroll returns (list_of_points, next_page_offset).
        mock_point = MagicMock()
        mock_point.payload = {"source_file": "sample.txt"}
        mock_client.scroll.return_value = ([mock_point], None)

        with patch("src.mcp_server.get_client", return_value=mock_client):
            from src.mcp_server import list_knowledge_base
            result = list_knowledge_base()

        for col in unique_collections:
            assert col in result, f"Collection '{col}' missing from list_knowledge_base output."
            assert "count" in result[col]
            assert "samples" in result[col]

    def test_missing_collection_reports_zero(self):
        """Collections that don't exist in Qdrant should be reported as count=0."""
        mock_client = MagicMock()
        mock_client.get_collection.side_effect = Exception("Not found")

        with patch("src.mcp_server.get_client", return_value=mock_client):
            from src.mcp_server import list_knowledge_base
            result = list_knowledge_base()

        for name, info in result.items():
            assert info["count"] == 0
            assert info["samples"] == []
