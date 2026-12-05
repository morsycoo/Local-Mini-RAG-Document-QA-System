"""Data models for grounded answer generation."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

_EVIDENCE_ID_PATTERN = r"^E[1-9][0-9]*$"

EvidenceId = Annotated[
    str,
    Field(pattern=_EVIDENCE_ID_PATTERN),
]


class GroundedAnswer(BaseModel):
    """Validated answer and evidence identifiers returned by the RAG model."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {
                            "status": {"const": "answered"},
                        },
                        "required": ["status"],
                    },
                    "then": {
                        "properties": {
                            "evidence_ids": {"minItems": 1},
                        },
                    },
                },
                {
                    "if": {
                        "properties": {
                            "status": {"const": "insufficient_evidence"},
                        },
                        "required": ["status"],
                    },
                    "then": {
                        "properties": {
                            "evidence_ids": {"maxItems": 0},
                        },
                    },
                },
            ],
        },
    )

    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1)
    evidence_ids: list[EvidenceId] = Field(
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("answer")
    @classmethod
    def validate_answer_not_blank(cls, value: str) -> str:
        """Reject answers that contain only whitespace."""

        if not value.strip():
            raise ValueError("answer must not be empty or whitespace-only.")

        return value

    @model_validator(mode="after")
    def validate_status_and_evidence_ids(self) -> "GroundedAnswer":
        """Enforce the relationship between status and evidence identifiers."""

        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("evidence_ids must not contain duplicates.")

        if self.status == "answered" and not self.evidence_ids:
            raise ValueError(
                "An answered response must include at least one evidence ID."
            )

        if self.status == "insufficient_evidence" and self.evidence_ids:
            raise ValueError(
                "An insufficient-evidence response must not include evidence IDs."
            )

        return self


class Citation(BaseModel):
    """Trusted, application-constructed source citation."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
    )

    evidence_id: EvidenceId
    file_name: str = Field(min_length=1)
    section_path: list[str] = Field(min_length=1)

    @field_validator("file_name")
    @classmethod
    def validate_file_name_not_blank(cls, value: str) -> str:
        """Reject a missing or whitespace-only source filename."""

        if not value.strip():
            raise ValueError("file_name must not be empty or whitespace-only.")

        return value

    @field_validator("section_path")
    @classmethod
    def validate_section_path(cls, value: list[str]) -> list[str]:
        """Require each section-path component to contain visible text."""

        if any(not section.strip() for section in value):
            raise ValueError(
                "section_path entries must not be empty or whitespace-only."
            )

        return value
