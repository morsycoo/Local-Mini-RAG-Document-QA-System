import pytest
from pydantic import ValidationError

from app.retrieval.models import RetrievalResult


def test_retrieval_result_accepts_valid_data():
    result = RetrievalResult(
        chunk_id="chunk_001",
        document_id="doc_001",
        text="Semantic retrieval finds relevant documents.",
        metadata={"chunk_index": 0, "strategy": "recursive_markdown"},
        distance=0.125,
    )

    assert result.chunk_id == "chunk_001"
    assert result.document_id == "doc_001"
    assert result.distance == 0.125


def test_retrieval_result_is_immutable():
    result = RetrievalResult(
        chunk_id="chunk_001",
        document_id="doc_001",
        text="Example content",
        metadata={},
        distance=0.125,
    )

    with pytest.raises(ValidationError):
        result.chunk_id = "chunk_002"


def test_retrieval_result_rejects_extra_fields():
    with pytest.raises(ValidationError):
        RetrievalResult(
            chunk_id="chunk_001",
            document_id="doc_001",
            text="Example content",
            metadata={},
            distance=0.125,
            extra_field="not allowed",
        )
