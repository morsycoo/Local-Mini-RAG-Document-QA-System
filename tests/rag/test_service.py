"""Tests for the grounded answer orchestration service."""

import pytest

from app.rag.context_builder import EvidenceContextBuilder
from app.rag.exceptions import InvalidCitationError
from app.rag.generator import GroundedGenerationOutput
from app.rag.models import Citation, GroundedAnswer
from app.rag.prompt_builder import GroundedPromptBuilder
from app.rag.service import GroundedAnswerService
from app.retrieval.models import RetrievalResult
from app.schemas import GenerationResult


class FakeRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        self.calls.append((query, top_k))
        return self.results


class FakeGenerator:
    def __init__(self, answer: GroundedAnswer) -> None:
        self.answer = answer
        self.calls: list[tuple[str, int, int]] = []
        self.generation_result = GenerationResult(
            text="{}",
            model="test-model",
            done=True,
            prompt_eval_count=100,
            eval_count=20,
            client_latency_ms=12.0,
        )

    def generate(
        self,
        prompt: str,
        *,
        num_ctx: int,
        max_new_tokens: int,
    ) -> GroundedGenerationOutput:
        self.calls.append((prompt, num_ctx, max_new_tokens))
        return GroundedGenerationOutput(
            answer=self.answer,
            generation_result=self.generation_result,
        )


def make_result(
    chunk_id: str,
    file_name: str,
    section_path: list[str],
    text: str = "Supporting source text.",
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        text=text,
        metadata={
            "file_name": file_name,
            "section_path": section_path,
            "source_path": "C:/private/source.md",
            "char_start": 0,
            "char_end": len(text),
        },
        distance=0.1,
    )


def make_service(
    results: list[RetrievalResult],
    answer: GroundedAnswer,
    *,
    num_ctx: int = 10_000,
    max_new_tokens: int = 128,
) -> tuple[GroundedAnswerService, FakeRetriever, FakeGenerator]:
    retriever = FakeRetriever(results)
    generator = FakeGenerator(answer)
    context_builder = EvidenceContextBuilder(
        token_counter=len,
        prompt_renderer=GroundedPromptBuilder(),
        safety_margin=32,
    )
    service = GroundedAnswerService(
        retriever,
        context_builder,
        generator,
        num_ctx=num_ctx,
        max_new_tokens=max_new_tokens,
    )

    return service, retriever, generator


def test_answer_generates_and_returns_trusted_citations_in_rank_order() -> None:
    results = [
        make_result(
            "chunk-1",
            "README_03.md",
            ["Runtime", "Overview"],
            text="First source evidence.",
        ),
        make_result(
            "chunk-2",
            "README_04.md",
            ["Structured Output"],
            text="Second source evidence.",
        ),
    ]
    answer = GroundedAnswer(
        status="answered",
        answer="The supported answer.",
        evidence_ids=["E2", "E1"],
    )
    service, retriever, generator = make_service(results, answer)

    result = service.answer("What does the evidence say?", top_k=4)

    assert retriever.calls == [("What does the evidence say?", 4)]
    assert len(generator.calls) == 1
    assert generator.calls[0][1:] == (10_000, 128)

    assert [citation.evidence_id for citation in result.citations] == ["E1", "E2"]
    assert [citation.file_name for citation in result.citations] == [
        "README_03.md",
        "README_04.md",
    ]
    assert result.citations[0].section_path == ["Runtime", "Overview"]
    assert result.answer == answer
    assert result.generation_result is generator.generation_result

    for citation in result.citations:
        assert "source_path" not in Citation.model_fields
        assert "distance" not in Citation.model_fields


def test_empty_retrieval_returns_local_abstention_without_generation() -> None:
    answer = GroundedAnswer(
        status="answered",
        answer="Unused answer.",
        evidence_ids=["E1"],
    )
    service, retriever, generator = make_service([], answer)

    result = service.answer("How does the runtime work?")

    assert len(retriever.calls) == 1
    assert generator.calls == []
    assert result.answer.status == "insufficient_evidence"
    assert result.answer.evidence_ids == []
    assert result.answer.answer.startswith("I could not find")
    assert result.citations == ()
    assert result.generation_result is None


def test_empty_retrieval_uses_arabic_fallback_for_arabic_query() -> None:
    service, _, generator = make_service(
        [],
        GroundedAnswer(
            status="answered",
            answer="Unused answer.",
            evidence_ids=["E1"],
        ),
    )

    result = service.answer("إزاي الـruntime بيشتغل؟")

    assert result.answer.status == "insufficient_evidence"
    assert result.answer.answer.startswith("لا أجد")
    assert generator.calls == []


def test_equal_script_counts_follow_first_letter_language() -> None:
    service, _, generator = make_service(
        [],
        GroundedAnswer(
            status="answered",
            answer="Unused answer.",
            evidence_ids=["E1"],
        ),
    )

    result = service.answer("ab اب")

    assert result.answer.answer.startswith("I could not find")
    assert generator.calls == []


def test_no_chunk_fitting_returns_abstention_without_generation() -> None:
    answer = GroundedAnswer(
        status="answered",
        answer="Unused answer.",
        evidence_ids=["E1"],
    )
    results = [
        make_result(
            "chunk-1",
            "README.md",
            ["Overview"],
            text="A chunk too large for the available prompt budget.",
        )
    ]
    service, _, generator = make_service(
        results,
        answer,
        num_ctx=100,
        max_new_tokens=10,
    )

    result = service.answer("Question?")

    assert generator.calls == []
    assert result.answer.status == "insufficient_evidence"
    assert result.citations == ()
    assert result.generation_result is None


def test_answer_rejects_evidence_id_not_sent_to_generator() -> None:
    results = [
        make_result("chunk-1", "README.md", ["Overview"]),
    ]
    answer = GroundedAnswer(
        status="answered",
        answer="The supported answer.",
        evidence_ids=["E99"],
    )
    service, _, generator = make_service(results, answer)

    with pytest.raises(InvalidCitationError, match="not supplied"):
        service.answer("Question?")

    assert len(generator.calls) == 1


def test_insufficient_model_answer_has_no_citations() -> None:
    answer = GroundedAnswer(
        status="insufficient_evidence",
        answer="The evidence does not support an answer.",
        evidence_ids=[],
    )
    results = [
        make_result("chunk-1", "README.md", ["Overview"]),
    ]
    service, _, generator = make_service(results, answer)

    result = service.answer("Question?")

    assert len(generator.calls) == 1
    assert result.answer.status == "insufficient_evidence"
    assert result.citations == ()
    assert result.generation_result is generator.generation_result


def test_answer_with_one_source_returns_one_trusted_citation() -> None:
    results = [
        make_result(
            "chunk-1",
            "README_03.md",
            ["Runtime", "Overview"],
            text="The runtime separates application requests from the backend.",
        )
    ]
    answer = GroundedAnswer(
        status="answered",
        answer="The runtime separates application requests from the backend.",
        evidence_ids=["E1"],
    )
    service, retriever, generator = make_service(results, answer)

    result = service.answer("How does the runtime separate responsibilities?")

    assert len(retriever.calls) == 1
    assert len(generator.calls) == 1
    assert result.answer == answer
    assert result.citations == (
        Citation(
            evidence_id="E1",
            file_name="README_03.md",
            section_path=["Runtime", "Overview"],
        ),
    )
