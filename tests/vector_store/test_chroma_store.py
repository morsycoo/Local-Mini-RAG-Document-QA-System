"""Tests for ChromaDB client and collection management."""

from typing import Any, Sequence
from unittest.mock import Mock, patch

import pytest

from app.embeddings.config import EmbeddingConfig
from app.vector_store.chroma_store import ChromaStore
from app.vector_store.config import VectorStoreConfig
from app.vector_store.exceptions import (
    CollectionConfigurationError,
    VectorStoreConnectionError,
)


@pytest.fixture
def store_config(tmp_path):
    return VectorStoreConfig(
        persist_directory=tmp_path / "chroma",
    )


@pytest.fixture
def store(store_config):
    return ChromaStore(config=store_config)


def test_client_property_requires_connection(store):
    with pytest.raises(VectorStoreConnectionError):
        _ = store.client


def test_collection_property_requires_initialization(store):
    with pytest.raises(CollectionConfigurationError):
        _ = store.collection


def test_connect_creates_persistent_directory(store):
    client = store.connect()

    assert client is not None
    assert store.config.persist_directory.is_dir()
    assert store.client is client


def test_connect_reuses_existing_client(store):
    first_client = store.connect()
    second_client = store.connect()

    assert first_client is second_client


def test_connect_wraps_initialization_errors(store):
    with patch(
        "app.vector_store.chroma_store.chromadb.PersistentClient",
        side_effect=RuntimeError("Connection failed"),
    ):
        with pytest.raises(VectorStoreConnectionError):
            store.connect()


def test_expected_collection_metadata(store):
    metadata = store._expected_collection_metadata()

    assert metadata == {
        "embedding_model": store.embedding_config.model_id,
        "embedding_revision": store.embedding_config.revision,
        "embedding_dimension": 768,
        "distance_metric": "cosine",
    }


def test_create_collection_with_expected_configuration(store):
    collection = store.get_or_create_collection()

    assert collection.name == store.config.collection_name
    assert collection.metadata == store._expected_collection_metadata()
    assert collection.configuration["hnsw"]["space"] == "cosine"
    assert collection.count() == 0
    assert store.collection is collection


def test_collection_uses_external_embeddings(store):
    collection = store.get_or_create_collection()

    assert collection._embedding_function is None


def test_get_or_create_collection_reuses_collection(store):
    first_collection = store.get_or_create_collection()
    second_collection = store.get_or_create_collection()

    assert first_collection.name == second_collection.name
    assert first_collection.id == second_collection.id


def test_dimension_mismatch_is_rejected(store_config):
    invalid_embedding_config = EmbeddingConfig(
        embedding_dimension=384,
    )

    with pytest.raises(CollectionConfigurationError):
        ChromaStore(
            config=store_config,
            embedding_config=invalid_embedding_config,
        )


@pytest.mark.parametrize(
    ("metadata_key", "metadata_value"),
    [
        ("embedding_model", "different-model"),
        ("embedding_revision", "different-revision"),
        ("embedding_dimension", 384),
        ("distance_metric", "l2"),
    ],
)
def test_collection_metadata_mismatch_is_rejected(
    store_config,
    metadata_key,
    metadata_value,
):
    store = ChromaStore(config=store_config)
    client = store.connect()

    metadata = store._expected_collection_metadata()
    metadata[metadata_key] = metadata_value

    collection = client.create_collection(
        name="metadata_probe",
        metadata=metadata,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    with pytest.raises(CollectionConfigurationError):
        store._validate_collection(collection)


def test_collection_distance_metric_mismatch_is_rejected(
    store_config,
):
    store = ChromaStore(config=store_config)
    client = store.connect()

    collection = client.create_collection(
        name="distance_probe",
        metadata=store._expected_collection_metadata(),
        configuration={"hnsw": {"space": "l2"}},
        embedding_function=None,
    )

    with pytest.raises(CollectionConfigurationError):
        store._validate_collection(collection)


def test_collection_creation_errors_are_wrapped(store):
    store.connect()

    with patch.object(
        store.client,
        "get_or_create_collection",
        side_effect=RuntimeError("Collection creation failed"),
    ):
        with pytest.raises(CollectionConfigurationError):
            store.get_or_create_collection()


def test_connection_error_is_not_reclassified(store):
    with patch.object(
        store,
        "connect",
        side_effect=VectorStoreConnectionError("Connection failed"),
    ):
        with pytest.raises(VectorStoreConnectionError):
            store.get_or_create_collection()


def test_load_existing_collection_reuses_compatible_collection(store):
    created_collection = store.get_or_create_collection()

    store._collection = None

    loaded_collection = store.load_existing_collection()

    assert loaded_collection.id == created_collection.id
    assert store.collection.id == created_collection.id


def test_load_existing_collection_does_not_create_collection(store):
    store.connect()

    with (
        patch.object(
            store.client,
            "get_collection",
            side_effect=RuntimeError("Collection not found"),
        ) as get_collection_mock,
        patch.object(
            store.client,
            "get_or_create_collection",
        ) as get_or_create_mock,
    ):
        with pytest.raises(CollectionConfigurationError):
            store.load_existing_collection()

    get_collection_mock.assert_called_once_with(
        name=store.config.collection_name,
        embedding_function=None,
    )
    get_or_create_mock.assert_not_called()


def test_load_existing_collection_wraps_loading_errors(store):
    store.connect()

    with patch.object(
        store.client,
        "get_collection",
        side_effect=RuntimeError("Loading failed"),
    ):
        with pytest.raises(CollectionConfigurationError):
            store.load_existing_collection()


def test_load_existing_collection_preserves_connection_errors(store):
    with patch.object(
        store,
        "connect",
        side_effect=VectorStoreConnectionError("Connection failed"),
    ):
        with pytest.raises(VectorStoreConnectionError):
            store.load_existing_collection()


def test_load_existing_collection_rejects_incompatible_configuration(
    store,
):
    store.connect()

    collection = store.client.create_collection(
        name=store.config.collection_name,
        metadata={
            **store._expected_collection_metadata(),
            "embedding_revision": "different-revision",
        },
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    with pytest.raises(CollectionConfigurationError):
        store.load_existing_collection()

    assert store._collection is None

    def query_by_embedding(
        self,
        query_embedding: Sequence[float],
        top_k: int,
    ) -> Any:
        """Query the loaded collection using a precomputed embedding."""

        collection = self.collection

        try:
            return collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=top_k,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

        except Exception as error:
            raise CollectionConfigurationError(
                "Failed to query the ChromaDB collection."
            ) from error


def test_query_by_embedding_returns_chroma_response(store):
    collection = store.get_or_create_collection()
    query_embedding = [0.1] * 768

    with patch.object(
        collection,
        "query",
        return_value={
            "ids": [["chunk_001"]],
            "documents": [["Sample chunk"]],
            "metadatas": [[{"document_id": "doc_001"}]],
            "distances": [[0.15]],
        },
    ) as query_mock:
        result = store.query_by_embedding(
            query_embedding=query_embedding,
            top_k=5,
        )

    assert result["ids"] == [["chunk_001"]]
    assert result["documents"] == [["Sample chunk"]]
    assert result["distances"] == [[0.15]]

    query_mock.assert_called_once_with(
        query_embeddings=[query_embedding],
        n_results=5,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )


def test_query_by_embedding_requires_loaded_collection(store):
    with pytest.raises(CollectionConfigurationError):
        store.query_by_embedding(
            query_embedding=[0.1] * 768,
            top_k=5,
        )


def test_query_by_embedding_wraps_query_errors(store):
    collection = store.get_or_create_collection()

    with patch.object(
        collection,
        "query",
        side_effect=RuntimeError("Query failed"),
    ):
        with pytest.raises(CollectionConfigurationError):
            store.query_by_embedding(
                query_embedding=[0.1] * 768,
                top_k=5,
            )


def test_query_by_embedding_integration_returns_ranked_results(store):
    collection = store.get_or_create_collection()

    collection.add(
        ids=["chunk_exact", "chunk_similar", "chunk_different"],
        embeddings=[
            [1.0] + [0.0] * 767,
            [0.9, 0.435889894] + [0.0] * 766,
            [0.0, 1.0] + [0.0] * 766,
        ],
        documents=[
            "Exact match content",
            "Similar content",
            "Different content",
        ],
        metadatas=[
            {"document_id": "doc_001", "chunk_index": 0},
            {"document_id": "doc_001", "chunk_index": 1},
            {"document_id": "doc_002", "chunk_index": 0},
        ],
    )

    query_embedding = [1.0] + [0.0] * 767

    result = store.query_by_embedding(
        query_embedding=query_embedding,
        top_k=3,
    )

    assert len(result["ids"][0]) == 3
    assert result["ids"][0][0] == "chunk_exact"
    assert result["ids"][0][1] == "chunk_similar"
    assert result["ids"][0][2] == "chunk_different"

    assert result["documents"][0] == [
        "Exact match content",
        "Similar content",
        "Different content",
    ]

    assert [metadata["document_id"] for metadata in result["metadatas"][0]] == [
        "doc_001",
        "doc_001",
        "doc_002",
    ]

    distances = result["distances"][0]

    assert distances[0] == pytest.approx(0.0, abs=1e-5)
    assert distances[0] <= distances[1] <= distances[2]
