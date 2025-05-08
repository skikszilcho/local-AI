# src/memory.py
"""
Phase 2 stub — Mem0 memory layer.

This module is a placeholder for the Mem0 integration planned in Phase 2.
Mem0 stores conversation turns and facts extracted from LLM interactions,
giving the agent persistent, searchable episodic memory across sessions.

In Phase 2 this class will wrap the Mem0 Python client (pip install mem0ai)
and the mem0 Docker container defined as a commented stub in docker-compose.yml.

TODO (Phase 2):
    - Replace NotImplementedError bodies with real Mem0 client calls.
    - Wire MEMORY_URL and MEMORY_API_KEY from settings.
    - Add a collection name per user / conversation thread.
    - Integrate with the MCP server's search_knowledge tool to blend
      episodic memory with semantic (Qdrant) retrieval.
"""
from __future__ import annotations


class Memory:
    """
    Stub for the Phase 2 Mem0 memory layer.

    Mem0 will store:
    - Conversation turns (user messages + assistant responses)
    - Extracted facts (entities, preferences, decisions)
    - Cross-session context that cannot fit in the LLM's context window

    This allows the agent to "remember" things said in previous sessions
    without keeping the full history in the prompt each time.
    """

    def add(self, text: str, user_id: str = "default") -> None:
        """
        Store a new memory entry for the given user.

        Parameters
        ----------
        text : str
            The text to remember (a message, fact, or summary).
        user_id : str
            Identifier for the user / conversation thread.
        """
        raise NotImplementedError(
            "Memory.add() is not implemented yet.  "
            "This will call the Mem0 client in Phase 2."
        )

    def search(self, query: str, user_id: str = "default") -> list[dict]:
        """
        Search memories semantically for the given user.

        Returns
        -------
        list[dict]
            List of matching memory entries with relevance scores.
        """
        raise NotImplementedError(
            "Memory.search() is not implemented yet.  "
            "This will call the Mem0 client in Phase 2."
        )

    def get_all(self, user_id: str = "default") -> list[dict]:
        """
        Return all stored memories for the given user.

        Returns
        -------
        list[dict]
            All memory entries for this user, ordered by recency.
        """
        raise NotImplementedError(
            "Memory.get_all() is not implemented yet.  "
            "This will call the Mem0 client in Phase 2."
        )
