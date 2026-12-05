"""Tests for evidence context construction and token budgeting."""

import json

import pytest

from app.rag.context_builder import EvidenceContextBuilder
from app.retrieval.models import RetrievalResult

SAFETY_MARGIN = 4
MAX_NEW_TOKENS = 10


def make_result(
    chunk_id: str,
    text: str,
    *,
    file_name: str = "README.md",
    section_path: list[str] | None = None,
    distance: float = 0.1,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id="document-1",
        text=text,
        metadata={
            "file_name": file_name,
            "section_path": section_path or ["Overview"],
            "source_path": "C:/private/project/README.md",
            "char_start": 0,
            "char_end": len(text),
        },
        distance=distance,
    )


def render_prompt(query: str, evidence_json: str) -> str:
    return f"Question: {query}\nEvidence JSON: {evidence_json}"


def build_with_character_budget(
    results: list[RetrievalResult],
    prompt_budget: int,
) -> EvidenceContextBuilder:
    return EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
        safety_margin=SAFETY_MARGIN,
    )


def test_build_preserves_retrieval_order_and_assigns_evidence_ids() -> None:
    captured_payloads: list[str] = []

    def capture_renderer(query: str, evidence_json: str) -> str:
        captured_payloads.append(evidence_json)
        return render_prompt(query, evidence_json)

    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=capture_renderer,
        safety_margin=SAFETY_MARGIN,
    )
    results = [
        make_result("chunk-1", "First evidence."),
        make_result("chunk-2", "Second evidence."),
    ]

    context = builder.build(
        "What does the document say?",
        results,
        num_ctx=10_000,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    assert context.has_evidence is True
    assert [item.evidence_id for item in context.items] == ["E1", "E2"]
    assert [item.retrieval_rank for item in context.items] == [1, 2]
    assert [item.result.chunk_id for item in context.items] == [
        "chunk-1",
        "chunk-2",
    ]

    payload = json.loads(captured_payloads[-1])
    assert [item["evidence_id"] for item in payload] == ["E1", "E2"]
    assert payload[0]["file_name"] == "README.md"
    assert payload[0]["section_path"] == ["Overview"]
    assert payload[0]["text"] == "First evidence."


def test_prompt_payload_excludes_distance_and_local_source_path() -> None:
    captured_payloads: list[str] = []

    def capture_renderer(query: str, evidence_json: str) -> str:
        captured_payloads.append(evidence_json)
        return render_prompt(query, evidence_json)

    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=capture_renderer,
        safety_margin=SAFETY_MARGIN,
    )

    builder.build(
        "Question?",
        [make_result("chunk-1", "Evidence text.", distance=0.01)],
        num_ctx=10_000,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    payload_text = captured_payloads[-1]
    assert "distance" not in payload_text
    assert "source_path" not in payload_text
    assert "C:/private/project" not in payload_text


def test_json_serialization_preserves_arabic_quotes_and_newlines() -> None:
    captured_payloads: list[str] = []

    def capture_renderer(query: str, evidence_json: str) -> str:
        captured_payloads.append(evidence_json)
        return render_prompt(query, evidence_json)

    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=capture_renderer,
        safety_margin=SAFETY_MARGIN,
    )
    text = 'قال المستند: "نص تجريبي".\nالسطر الثاني.'

    builder.build(
        "ما محتوى المستند؟",
        [make_result("chunk-1", text)],
        num_ctx=10_000,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    payload = json.loads(captured_payloads[-1])
    assert payload[0]["text"] == text


def test_build_counts_the_complete_rendered_prompt() -> None:
    result = make_result("chunk-1", "A short evidence chunk.")
    payload = json.dumps(
        [
            {
                "evidence_id": "E1",
                "file_name": "README.md",
                "section_path": ["Overview"],
                "text": "A short evidence chunk.",
            }
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    expected_prompt = render_prompt("Question?", payload)
    budget = len(expected_prompt)

    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
        safety_margin=SAFETY_MARGIN,
    )

    context = builder.build(
        "Question?",
        [result],
        num_ctx=budget + MAX_NEW_TOKENS + SAFETY_MARGIN,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    assert context.prompt == expected_prompt
    assert context.prompt_token_count == budget
    assert context.prompt_budget == budget


def test_build_skips_large_chunk_and_keeps_later_chunk_that_fits() -> None:
    small_result = make_result(
        "chunk-2",
        "Small evidence.",
        file_name="README_04.md",
        section_path=["Overview", "Small Section"],
    )
    small_payload = json.dumps(
        [
            {
                "evidence_id": "E2",
                "file_name": "README_04.md",
                "section_path": ["Overview", "Small Section"],
                "text": "Small evidence.",
            }
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    budget = len(render_prompt("Question?", small_payload))

    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
        safety_margin=SAFETY_MARGIN,
    )
    results = [
        make_result("chunk-1", "A" * 500),
        small_result,
    ]

    context = builder.build(
        "Question?",
        results,
        num_ctx=budget + MAX_NEW_TOKENS + SAFETY_MARGIN,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    assert [item.evidence_id for item in context.items] == ["E2"]
    assert [item.result.chunk_id for item in context.items] == ["chunk-2"]
    assert context.prompt_token_count == budget


def test_empty_retrieval_returns_empty_context_without_rendering() -> None:
    def unexpected_renderer(query: str, evidence_json: str) -> str:
        raise AssertionError("The renderer must not run for empty retrieval.")

    def unexpected_counter(prompt: str) -> int:
        raise AssertionError("The counter must not run for empty retrieval.")

    builder = EvidenceContextBuilder(
        token_counter=unexpected_counter,
        prompt_renderer=unexpected_renderer,
        safety_margin=SAFETY_MARGIN,
    )

    context = builder.build(
        "Question?",
        [],
        num_ctx=100,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    assert context.has_evidence is False
    assert context.items == ()
    assert context.prompt is None
    assert context.prompt_token_count is None


def test_no_chunk_fitting_returns_empty_context() -> None:
    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
        safety_margin=SAFETY_MARGIN,
    )

    context = builder.build(
        "Question?",
        [make_result("chunk-1", "Evidence that cannot fit.")],
        num_ctx=MAX_NEW_TOKENS + SAFETY_MARGIN + 1,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    assert context.has_evidence is False
    assert context.items == ()
    assert context.prompt is None
    assert context.prompt_token_count is None


@pytest.mark.parametrize("query", ["", " ", "\t\n"])
def test_build_rejects_blank_query(query: str) -> None:
    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
    )

    with pytest.raises(ValueError, match="query"):
        builder.build(
            query,
            [],
            num_ctx=100,
            max_new_tokens=MAX_NEW_TOKENS,
        )


def test_build_rejects_missing_source_metadata() -> None:
    result = RetrievalResult(
        chunk_id="chunk-1",
        document_id="document-1",
        text="Evidence.",
        metadata={},
        distance=0.1,
    )
    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
    )

    with pytest.raises(ValueError, match="file_name"):
        builder.build(
            "Question?",
            [result],
            num_ctx=10_000,
            max_new_tokens=MAX_NEW_TOKENS,
        )


def test_build_rejects_non_positive_prompt_budget() -> None:
    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
        safety_margin=SAFETY_MARGIN,
    )

    with pytest.raises(ValueError, match="No prompt budget"):
        builder.build(
            "Question?",
            [],
            num_ctx=MAX_NEW_TOKENS + SAFETY_MARGIN,
            max_new_tokens=MAX_NEW_TOKENS,
        )


def test_build_rejects_blank_retrieved_chunk_text() -> None:
    result = make_result("chunk-1", " \t\n")
    builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=render_prompt,
    )

    with pytest.raises(ValueError, match="empty text"):
        builder.build(
            "Question?",
            [result],
            num_ctx=10_000,
            max_new_tokens=MAX_NEW_TOKENS,
        )
