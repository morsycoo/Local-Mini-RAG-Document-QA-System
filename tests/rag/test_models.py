"""Tests for grounded answer and citation models."""

import pytest
from pydantic import ValidationError

from app.rag.models import Citation, GroundedAnswer


def test_grounded_answer_accepts_answered_response() -> None:
    result = GroundedAnswer.model_validate(
        {
            "status": "answered",
            "answer": "The evidence-supported answer.",
            "evidence_ids": ["E1", "E2"],
        }
    )

    assert result.status == "answered"
    assert result.answer == "The evidence-supported answer."
    assert result.evidence_ids == ["E1", "E2"]


def test_grounded_answer_accepts_insufficient_evidence_response() -> None:
    result = GroundedAnswer.model_validate(
        {
            "status": "insufficient_evidence",
            "answer": "The available evidence does not answer this question.",
            "evidence_ids": [],
        }
    )

    assert result.status == "insufficient_evidence"
    assert result.evidence_ids == []


@pytest.mark.parametrize(
    "payload",
    [
        {
            "status": "answered",
            "answer": "An answer without evidence IDs.",
            "evidence_ids": [],
        },
        {
            "status": "insufficient_evidence",
            "answer": "An abstention that cites evidence.",
            "evidence_ids": ["E1"],
        },
    ],
)
def test_grounded_answer_rejects_status_and_evidence_mismatch(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(payload)


@pytest.mark.parametrize("answer", ["", " ", "\t\n"])
def test_grounded_answer_rejects_empty_or_whitespace_answer(
    answer: str,
) -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(
            {
                "status": "answered",
                "answer": answer,
                "evidence_ids": ["E1"],
            }
        )


@pytest.mark.parametrize("evidence_id", ["E0", "e1", "E 1", "source-1"])
def test_grounded_answer_rejects_malformed_evidence_id(
    evidence_id: str,
) -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(
            {
                "status": "answered",
                "answer": "An answer.",
                "evidence_ids": [evidence_id],
            }
        )


def test_grounded_answer_rejects_duplicate_evidence_ids() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        GroundedAnswer.model_validate(
            {
                "status": "answered",
                "answer": "An answer.",
                "evidence_ids": ["E1", "E1"],
            }
        )


def test_grounded_answer_rejects_invalid_status() -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(
            {
                "status": "unknown",
                "answer": "An answer.",
                "evidence_ids": ["E1"],
            }
        )


def test_grounded_answer_rejects_missing_field() -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(
            {
                "status": "answered",
                "answer": "An answer.",
            }
        )


def test_grounded_answer_rejects_unexpected_field() -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(
            {
                "status": "answered",
                "answer": "An answer.",
                "evidence_ids": ["E1"],
                "confidence": 0.99,
            }
        )


def test_grounded_answer_rejects_non_string_answer() -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(
            {
                "status": "answered",
                "answer": 123,
                "evidence_ids": ["E1"],
            }
        )


def test_grounded_answer_schema_forbids_extra_fields() -> None:
    schema = GroundedAnswer.model_json_schema()

    assert schema["additionalProperties"] is False


def test_grounded_answer_schema_contains_status_evidence_rules() -> None:
    schema = GroundedAnswer.model_json_schema()

    assert len(schema["allOf"]) == 2


def test_citation_accepts_source_metadata() -> None:
    citation = Citation.model_validate(
        {
            "evidence_id": "E1",
            "file_name": "README_03_Local_Runtime_Engineering.md",
            "section_path": [
                "Local LLM Runtime Engineering",
                "Overview",
            ],
        }
    )

    assert citation.evidence_id == "E1"
    assert citation.file_name == "README_03_Local_Runtime_Engineering.md"
    assert citation.section_path == [
        "Local LLM Runtime Engineering",
        "Overview",
    ]


@pytest.mark.parametrize("evidence_id", ["E0", "e1", "bad-id"])
def test_citation_rejects_malformed_evidence_id(evidence_id: str) -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(
            {
                "evidence_id": evidence_id,
                "file_name": "README.md",
                "section_path": ["Overview"],
            }
        )


@pytest.mark.parametrize("file_name", ["", " ", "\t"])
def test_citation_rejects_empty_file_name(file_name: str) -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(
            {
                "evidence_id": "E1",
                "file_name": file_name,
                "section_path": ["Overview"],
            }
        )


def test_citation_rejects_empty_section_path() -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(
            {
                "evidence_id": "E1",
                "file_name": "README.md",
                "section_path": [],
            }
        )


def test_citation_rejects_blank_section_path_component() -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(
            {
                "evidence_id": "E1",
                "file_name": "README.md",
                "section_path": ["Overview", " "],
            }
        )


def test_citation_rejects_unexpected_field() -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(
            {
                "evidence_id": "E1",
                "file_name": "README.md",
                "section_path": ["Overview"],
                "source_path": "C:/private/project/README.md",
            }
        )


def test_citation_rejects_missing_required_field() -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(
            {
                "evidence_id": "E1",
                "file_name": "README.md",
            }
        )
