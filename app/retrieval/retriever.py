"""Semantic retrieval service."""

from app.embeddings.config import EmbeddingConfig
from app.embeddings.encoder import EmbeddingEncoder
from app.retrieval.exceptions import InvalidQueryError
from app.vector_store.chroma_store import ChromaStore


class RetrievalService:
    """Orchestrates semantic retrieval operations."""

    MAX_TOP_K = 20

    def __init__(
        self,
        encoder: EmbeddingEncoder,
        store: ChromaStore,
        embedding_config: EmbeddingConfig,
    ) -> None:
        self.encoder = encoder
        self.store = store
        self.embedding_config = embedding_config

    @staticmethod
    def _validate_query(query: str) -> str:
        """Validate and normalize query boundaries."""

        if not isinstance(query, str):
            raise InvalidQueryError("Query must be a string.")

        normalized_query = query.strip()

        if not normalized_query:
            raise InvalidQueryError("Query must not be empty or whitespace-only.")

        return normalized_query

    @classmethod
    def _validate_top_k(cls, top_k: int) -> int:
        """Validate the requested number of retrieval results."""

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise InvalidQueryError("top_k must be an integer.")

        if not 1 <= top_k <= cls.MAX_TOP_K:
            raise InvalidQueryError(f"top_k must be between 1 and {cls.MAX_TOP_K}.")

        return top_k
