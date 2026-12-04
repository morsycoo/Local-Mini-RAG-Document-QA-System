"""Semantic retrieval service."""

import numpy as np

from app.embeddings.config import EmbeddingConfig
from app.embeddings.encoder import EmbeddingEncoder
from app.embeddings.text import prepare_query_text
from app.retrieval.exceptions import (
    InvalidQueryError,
    QueryEmbeddingError,
    RetrievalExecutionError,
    RetrievalResponseError,
)
from app.retrieval.models import RetrievalResult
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
        self._collection_loaded = False

    @staticmethod
    def _validate_query(query: str) -> str:
        """Validate and normalize query boundaries."""

        if not isinstance(query, str):
            raise InvalidQueryError("Query must be a string.")

        normalized_query = query.strip()

        if not normalized_query:
            raise InvalidQueryError(
                "Query must not be empty or whitespace-only."
            )

        return normalized_query

    @classmethod
    def _validate_top_k(cls, top_k: int) -> int:
        """Validate the requested number of retrieval results."""

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise InvalidQueryError("top_k must be an integer.")

        if not 1 <= top_k <= cls.MAX_TOP_K:
            raise InvalidQueryError(
                f"top_k must be between 1 and {cls.MAX_TOP_K}."
            )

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
                raise QueryEmbeddingError(
                    "Query embedding must be a NumPy array."
                )

            if embedding.shape != (
                self.embedding_config.embedding_dimension,
            ):
                raise QueryEmbeddingError(
                    "Query embedding has an invalid dimension."
                )

            if embedding.dtype != np.float32:
                raise QueryEmbeddingError(
                    "Query embedding must use float32."
                )

            if not np.isfinite(embedding).all():
                raise QueryEmbeddingError(
                    "Query embedding contains non-finite values."
                )

            norm = np.linalg.norm(embedding)

            if norm == 0:
                raise QueryEmbeddingError(
                    "Query embedding must not be a zero vector."
                )

            if not np.isclose(norm, 1.0, atol=1e-5):
                raise QueryEmbeddingError(
                    "Query embedding must be L2-normalized."
                )

            return embedding

        except QueryEmbeddingError:
            raise

        except Exception as error:
            raise QueryEmbeddingError(
                "Failed to generate the query embedding."
            ) from error

    def _execute_search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> dict:
        """Execute vector search against the existing collection."""

        try:
            if not self._collection_loaded:
                self.store.load_existing_collection()
                self._collection_loaded = True

            return self.store.query_by_embedding(
                query_embedding=query_embedding,
                top_k=top_k,
            )

        except Exception as error:
            raise RetrievalExecutionError(
                "Failed to execute semantic retrieval."
            ) from error

    @staticmethod
    def _map_response(
        response: dict,
    ) -> list[RetrievalResult]:
        """Validate and map a ChromaDB response to retrieval results."""

        required_fields = (
            "ids",
            "documents",
            "metadatas",
            "distances",
        )

        if not isinstance(response, dict):
            raise RetrievalResponseError(
                "ChromaDB response must be a dictionary."
            )

        for field in required_fields:
            if field not in response:
                raise RetrievalResponseError(
                    f"ChromaDB response is missing '{field}'."
                )

        results_by_field = {}

        for field in required_fields:
            values = response[field]

            if not isinstance(values, list) or len(values) != 1:
                raise RetrievalResponseError(
                    f"ChromaDB field '{field}' must contain one query result."
                )

            results_by_field[field] = values[0]

            if not isinstance(values[0], list):
                raise RetrievalResponseError(
                    f"ChromaDB field '{field}' must contain a list."
                )

        ids = results_by_field["ids"]
        documents = results_by_field["documents"]
        metadatas = results_by_field["metadatas"]
        distances = results_by_field["distances"]

        result_lengths = {
            len(ids),
            len(documents),
            len(metadatas),
            len(distances),
        }

        if len(result_lengths) != 1:
            raise RetrievalResponseError(
                "ChromaDB response fields have inconsistent result counts."
            )

        mapped_results = []

        for index, chunk_id in enumerate(ids):
            document = documents[index]
            metadata = metadatas[index]
            distance = distances[index]

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise RetrievalResponseError(
                    f"Invalid chunk ID at result index {index}."
                )

            if not isinstance(document, str):
                raise RetrievalResponseError(
                    f"Invalid document text at result index {index}."
                )

            if not isinstance(metadata, dict):
                raise RetrievalResponseError(
                    f"Invalid metadata at result index {index}."
                )

            document_id = metadata.get("document_id")

            if not isinstance(document_id, str) or not document_id.strip():
                raise RetrievalResponseError(
                    f"Missing or invalid document_id at result index {index}."
                )

            if (
                isinstance(distance, bool)
                or not isinstance(
                    distance,
                    (int, float, np.integer, np.floating),
                )
                or not np.isfinite(distance)
            ):
                raise RetrievalResponseError(
                    f"Invalid distance at result index {index}."
                )

            mapped_results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    text=document,
                    metadata=metadata,
                    distance=float(distance),
                )
            )

        return mapped_results

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Retrieve the top-k most relevant chunks for a query."""

        validated_query = self._validate_query(query)
        validated_top_k = self._validate_top_k(top_k)

        query_embedding = self._encode_query(validated_query)

        response = self._execute_search(
            query_embedding=query_embedding,
            top_k=validated_top_k,
        )

        return self._map_response(response)