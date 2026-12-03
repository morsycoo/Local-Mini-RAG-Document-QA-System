from unittest.mock import Mock

import numpy as np
import pytest

from app.embeddings.config import EmbeddingConfig
from app.retrieval.exceptions import (
    InvalidQueryError,
    QueryEmbeddingError,
    RetrievalExecutionError,
)
from app.retrieval.retriever import RetrievalService


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "\t\n",
        None,
        123,
    ],
)
def test_validate_query_rejects_invalid_values(query):
    with pytest.raises(InvalidQueryError):
        RetrievalService._validate_query(query)


def test_validate_query_trims_boundaries():
    assert (
        RetrievalService._validate_query("  Semantic Retrieval  ")
        == "Semantic Retrieval"
    )


def test_validate_query_preserves_internal_whitespace():
    assert (
        RetrievalService._validate_query("Semantic   Retrieval")
        == "Semantic   Retrieval"
    )


@pytest.mark.parametrize("top_k", [1, 3, 5, 10, 20])
def test_validate_top_k_accepts_valid_values(top_k):
    assert RetrievalService._validate_top_k(top_k) == top_k


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 21, True, False, 3.0, "3", None],
)
def test_validate_top_k_rejects_invalid_values(top_k):
    with pytest.raises(InvalidQueryError):
        RetrievalService._validate_top_k(top_k)


@pytest.fixture
def retrieval_service():
    config = EmbeddingConfig()

    encoder = Mock()
    store = Mock()

    service = RetrievalService(
        encoder=encoder,
        store=store,
        embedding_config=config,
    )

    return service, encoder


def test_encode_query_adds_query_prefix_once(retrieval_service):
    service, encoder = retrieval_service

    encoder.encode_text.return_value = np.array(
        [1.0] + [0.0] * 767,
        dtype=np.float32,
    )

    service._encode_query("Semantic retrieval")

    encoder.encode_text.assert_called_once_with("query: Semantic retrieval")


def test_encode_query_returns_valid_embedding(retrieval_service):
    service, encoder = retrieval_service

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0
    encoder.encode_text.return_value = embedding

    result = service._encode_query("Semantic retrieval")

    assert result.shape == (768,)
    assert result.dtype == np.float32
    assert np.linalg.norm(result) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "embedding",
    [
        np.zeros(768, dtype=np.float32),
        np.ones(767, dtype=np.float32),
        np.full(768, np.nan, dtype=np.float32),
        np.full(768, np.inf, dtype=np.float32),
        np.ones(768, dtype=np.float64),
        [1.0] * 768,
        np.full(768, 2.0, dtype=np.float32),
    ],
)
def test_encode_query_rejects_invalid_embeddings(
    retrieval_service,
    embedding,
):
    service, encoder = retrieval_service
    encoder.encode_text.return_value = embedding

    with pytest.raises(QueryEmbeddingError):
        service._encode_query("Semantic retrieval")


def test_encode_query_wraps_encoder_errors(retrieval_service):
    service, encoder = retrieval_service

    encoder.encode_text.side_effect = RuntimeError("Model encoding failed")

    with pytest.raises(QueryEmbeddingError):
        service._encode_query("Semantic retrieval")

def test_execute_search_loads_existing_collection(retrieval_service):
    service, _ = retrieval_service

    service.store.query_by_embedding.return_value = {
        "ids": [["chunk_001"]],
        "documents": [["Example content"]],
        "metadatas": [[{"document_id": "doc_001"}]],
        "distances": [[0.1]],
    }

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    service._execute_search(embedding, 3)

    service.store.load_existing_collection.assert_called_once()


def test_execute_search_uses_precomputed_embedding(retrieval_service):
    service, _ = retrieval_service

    service.store.query_by_embedding.return_value = {
        "ids": [["chunk_001"]],
        "documents": [["Example content"]],
        "metadatas": [[{"document_id": "doc_001"}]],
        "distances": [[0.1]],
    }

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    service._execute_search(embedding, 3)

    service.store.query_by_embedding.assert_called_once_with(
        query_embedding=embedding,
        top_k=3,
    )


def test_execute_search_wraps_store_errors(retrieval_service):
    service, _ = retrieval_service

    service.store.load_existing_collection.side_effect = RuntimeError(
        "Database connection failed"
    )

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    with pytest.raises(RetrievalExecutionError):
        service._execute_search(embedding, 3)