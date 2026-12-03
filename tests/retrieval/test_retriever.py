import pytest

from app.retrieval.exceptions import InvalidQueryError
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
