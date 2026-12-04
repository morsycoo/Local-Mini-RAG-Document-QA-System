from unittest.mock import Mock

import numpy as np
import pytest

from app.embeddings.config import EmbeddingConfig
from app.retrieval.exceptions import (
    InvalidQueryError,
    QueryEmbeddingError,
    RetrievalExecutionError,
    RetrievalResponseError,
)
from app.retrieval.models import RetrievalResult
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


def _make_chroma_response():
    return {
        "ids": [["chunk_001", "chunk_002"]],
        "documents": [["First chunk", "Second chunk"]],
        "metadatas": [
            [
                {"document_id": "doc_001", "chunk_index": 0},
                {"document_id": "doc_002", "chunk_index": 1},
            ]
        ],
        "distances": [[0.05, 0.25]],
    }


def test_map_response_returns_retrieval_results(retrieval_service):
    service, _ = retrieval_service

    results = service._map_response(_make_chroma_response())

    assert len(results) == 2
    assert all(isinstance(item, RetrievalResult) for item in results)

    assert results[0].chunk_id == "chunk_001"
    assert results[0].document_id == "doc_001"
    assert results[0].text == "First chunk"
    assert results[0].distance == pytest.approx(0.05)

    assert results[1].chunk_id == "chunk_002"
    assert results[1].document_id == "doc_002"
    assert results[1].text == "Second chunk"
    assert results[1].distance == pytest.approx(0.25)


def test_map_response_preserves_metadata(retrieval_service):
    service, _ = retrieval_service
    response = _make_chroma_response()

    results = service._map_response(response)

    assert results[0].metadata == response["metadatas"][0][0]
    assert results[1].metadata == response["metadatas"][0][1]


def test_map_response_preserves_ranking_order(retrieval_service):
    service, _ = retrieval_service

    results = service._map_response(_make_chroma_response())

    assert [item.chunk_id for item in results] == [
        "chunk_001",
        "chunk_002",
    ]

    assert [item.distance for item in results] == pytest.approx(
        [
            0.05,
            0.25,
        ]
    )


def test_map_response_accepts_empty_results(retrieval_service):
    service, _ = retrieval_service
    response = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    assert service._map_response(response) == []


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {},
        {"ids": [[]]},
        {
            "ids": [["chunk_001"]],
            "documents": [["Text"]],
            "metadatas": [[{"document_id": "doc_001"}]],
        },
        {
            "ids": [["chunk_001"]],
            "documents": [["Text"]],
            "metadatas": [[{"document_id": "doc_001"}]],
            "distances": [[0.1, 0.2]],
        },
        {
            "ids": [["chunk_001"]],
            "documents": [["Text"]],
            "metadatas": [[{"document_id": "doc_001"}]],
            "distances": [[float("nan")]],
        },
        {
            "ids": [["chunk_001"]],
            "documents": [["Text"]],
            "metadatas": [[{}]],
            "distances": [[0.1]],
        },
    ],
)
def test_map_response_rejects_malformed_responses(
    retrieval_service,
    response,
):
    service, _ = retrieval_service

    with pytest.raises(RetrievalResponseError):
        service._map_response(response)


def test_retrieve_executes_complete_pipeline(retrieval_service):
    service, encoder = retrieval_service
    query = "What is semantic retrieval?"

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    encoder.encode_text.return_value = embedding
    service.store.query_by_embedding.return_value = _make_chroma_response()

    results = service.retrieve(query=query, top_k=2)

    encoder.encode_text.assert_called_once_with(f"query: {query}")

    service.store.load_existing_collection.assert_called_once()

    service.store.query_by_embedding.assert_called_once_with(
        query_embedding=embedding,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "chunk_001"
    assert results[1].chunk_id == "chunk_002"


def test_retrieve_uses_default_top_k(retrieval_service):
    service, encoder = retrieval_service

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    encoder.encode_text.return_value = embedding
    service.store.query_by_embedding.return_value = _make_chroma_response()

    service.retrieve(query="semantic retrieval")

    service.store.query_by_embedding.assert_called_once_with(
        query_embedding=embedding,
        top_k=5,
    )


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
def test_retrieve_rejects_invalid_query_before_encoding(
    retrieval_service,
    query,
):
    service, encoder = retrieval_service

    with pytest.raises(InvalidQueryError):
        service.retrieve(query=query)

    encoder.encode_text.assert_not_called()
    service.store.load_existing_collection.assert_not_called()
    service.store.query_by_embedding.assert_not_called()


def test_retrieve_trims_query_before_encoding(retrieval_service):
    service, encoder = retrieval_service
    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    encoder.encode_text.return_value = embedding
    service.store.query_by_embedding.return_value = _make_chroma_response()

    service.retrieve(query="  Semantic   Retrieval  ", top_k=1)

    encoder.encode_text.assert_called_once_with("query: Semantic   Retrieval")


def test_retrieve_rejects_invalid_top_k_before_encoding(
    retrieval_service,
):
    service, encoder = retrieval_service

    with pytest.raises(InvalidQueryError):
        service.retrieve(query="semantic retrieval", top_k=21)

    encoder.encode_text.assert_not_called()
    service.store.query_by_embedding.assert_not_called()


def test_retrieve_returns_empty_list_when_no_matches(
    retrieval_service,
):
    service, encoder = retrieval_service

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    encoder.encode_text.return_value = embedding
    service.store.query_by_embedding.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    results = service.retrieve(query="no matching content")

    assert results == []


def test_execute_search_loads_collection_only_once(retrieval_service):
    service, _ = retrieval_service

    service.store.query_by_embedding.return_value = _make_chroma_response()

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    service._execute_search(embedding, 2)
    service._execute_search(embedding, 2)

    service.store.load_existing_collection.assert_called_once()


def test_execute_search_retries_collection_loading_after_failure(
    retrieval_service,
):
    service, _ = retrieval_service

    service.store.load_existing_collection.side_effect = [
        RuntimeError("Temporary connection failure"),
        None,
    ]

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    with pytest.raises(RetrievalExecutionError):
        service._execute_search(embedding, 2)

    service._execute_search(embedding, 2)

    assert service._collection_loaded is True
    assert service.store.load_existing_collection.call_count == 2


@pytest.mark.parametrize(
    "query",
    [
        "ما هو الاسترجاع الدلالي؟",
        "إزاي أستخدم Semantic Retrieval في RAG؟",
    ],
)
def test_retrieve_preserves_multilingual_query_text(
    retrieval_service,
    query,
):
    service, encoder = retrieval_service

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    encoder.encode_text.return_value = embedding
    service.store.query_by_embedding.return_value = {
        "ids": [["chunk_001"]],
        "documents": [["Example retrieved content"]],
        "metadatas": [[{"document_id": "doc_001"}]],
        "distances": [[0.1]],
    }

    service.retrieve(query=query, top_k=1)

    encoder.encode_text.assert_called_once_with(f"query: {query}")
    service.store.query_by_embedding.assert_called_once_with(
        query_embedding=embedding,
        top_k=1,
    )


def test_execute_search_wraps_query_errors(retrieval_service):
    service, _ = retrieval_service
    service._collection_loaded = True
    service.store.query_by_embedding.side_effect = RuntimeError("Vector search failed")

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    with pytest.raises(RetrievalExecutionError):
        service._execute_search(embedding, 3)

    service.store.load_existing_collection.assert_not_called()
    service.store.query_by_embedding.assert_called_once_with(
        query_embedding=embedding,
        top_k=3,
    )


def test_retrieve_uses_existing_collection_without_reindexing(
    retrieval_service,
):
    service, encoder = retrieval_service

    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0

    encoder.encode_text.return_value = embedding
    service.store.query_by_embedding.return_value = _make_chroma_response()

    service.retrieve(query="semantic retrieval", top_k=3)

    service.store.load_existing_collection.assert_called_once()
    service.store.query_by_embedding.assert_called_once_with(
        query_embedding=embedding,
        top_k=3,
    )

    service.store.get_or_create_collection.assert_not_called()
    service.store.add.assert_not_called()
    service.store.upsert.assert_not_called()
    service.store.delete.assert_not_called()
    service.store.reset.assert_not_called()
