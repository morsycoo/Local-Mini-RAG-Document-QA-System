"""Semantic retrieval service."""

import numpy as np

from app.embeddings.config import EmbeddingConfig
from app.embeddings.encoder import EmbeddingEncoder
from app.embeddings.text import prepare_query_text
from app.retrieval.exceptions import (
    InvalidQueryError,
    QueryEmbeddingError,
    RetrievalExecutionError,
)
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


    def _encode_query(self, query: str) -> np.ndarray:
        """Encode and validate a prepared query embedding."""

        try:
            prepared_query = prepare_query_text(
                query,
                self.embedding_config,
            )

            embedding = self.encoder.encode_text(prepared_query)

            if not isinstance(embedding, np.ndarray):
                raise QueryEmbeddingError("Query embedding must be a NumPy array.")

            if embedding.shape != (self.embedding_config.embedding_dimension,):
                raise QueryEmbeddingError("Query embedding has an invalid dimension.")

            if embedding.dtype != np.float32:
                raise QueryEmbeddingError("Query embedding must use float32.")

            if not np.isfinite(embedding).all():
                raise QueryEmbeddingError("Query embedding contains non-finite values.")

            norm = np.linalg.norm(embedding)

            if norm == 0:
                raise QueryEmbeddingError("Query embedding must not be a zero vector.")

            if not np.isclose(norm, 1.0, atol=1e-5):
                raise QueryEmbeddingError("Query embedding must be L2-normalized.")

            return embedding

        except QueryEmbeddingError:
            raise

        except Exception as error:
            raise QueryEmbeddingError("Failed to generate the query embedding.") from error

    def _execute_search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> dict:
        """Execute vector search against the existing collection."""

        try:
            self.store.load_existing_collection()

            return self.store.query_by_embedding(
                query_embedding=query_embedding,
                top_k=top_k,
            )

        except Exception as error:
            raise RetrievalExecutionError(
                "Failed to execute semantic retrieval."
            ) from error