"""Orchestrate retrieval, grounded generation, and source attribution."""

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.rag.context_builder import EvidenceContext, EvidenceContextBuilder
from app.rag.exceptions import InvalidCitationError
from app.rag.generator import GroundedGenerationOutput, GroundedGenerator
from app.rag.models import Citation, GroundedAnswer
from app.retrieval.models import RetrievalResult
from app.schemas import GenerationResult


class RetrievalServiceProtocol(Protocol):
    """Retrieval interface required by the grounded answer service."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return ranked retrieval results."""
        ...


class EvidenceContextBuilderProtocol(Protocol):
    """Evidence context interface required by the grounded answer service."""

    def build(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        *,
        num_ctx: int,
        max_new_tokens: int,
    ) -> EvidenceContext:
        """Build a token-bounded evidence context."""
        ...


class GroundedGeneratorProtocol(Protocol):
    """Generation interface required by the grounded answer service."""

    def generate(
        self,
        prompt: str,
        *,
        num_ctx: int,
        max_new_tokens: int,
    ) -> GroundedGenerationOutput:
        """Generate and validate a grounded answer."""
        ...


@dataclass(frozen=True)
class GroundedAnswerResult:
    """Answer returned by the service with trusted source citations."""

    answer: GroundedAnswer
    citations: tuple[Citation, ...]
    generation_result: GenerationResult | None


class GroundedAnswerService:
    """Coordinate retrieval, context building, generation, and citations."""

    def __init__(
        self,
        retriever: RetrievalServiceProtocol,
        context_builder: EvidenceContextBuilderProtocol,
        generator: GroundedGeneratorProtocol,
        *,
        num_ctx: int,
        max_new_tokens: int,
    ) -> None:
        self._retriever = retriever
        self._context_builder = context_builder
        self._generator = generator
        self._num_ctx = num_ctx
        self._max_new_tokens = max_new_tokens

    @staticmethod
    def _is_arabic_letter(character: str) -> bool:
        codepoint = ord(character)
        in_arabic_range = (
            0x0600 <= codepoint <= 0x06FF
            or 0x0750 <= codepoint <= 0x077F
            or 0x08A0 <= codepoint <= 0x08FF
        )

        return in_arabic_range and unicodedata.category(character).startswith("L")

    @classmethod
    def _fallback_language(cls, query: str) -> str:
        """Select a deterministic fallback language from query letter counts."""

        arabic_count = sum(cls._is_arabic_letter(char) for char in query)
        latin_count = sum(char.isascii() and char.isalpha() for char in query)

        if arabic_count > latin_count:
            return "ar"

        if latin_count > arabic_count:
            return "en"

        for character in query:
            if cls._is_arabic_letter(character):
                return "ar"

            if character.isascii() and character.isalpha():
                return "en"

        return "en"

    @classmethod
    def _insufficient_evidence_answer(cls, query: str) -> GroundedAnswer:
        """Create a local abstention response without calling the LLM."""

        if cls._fallback_language(query) == "ar":
            answer = (
                "لا أجد في الأدلة المتاحة ما يكفي للإجابة عن هذا السؤال."
            )
        else:
            answer = (
                "I could not find enough supporting evidence in the "
                "available documents to answer this question."
            )

        return GroundedAnswer(
            status="insufficient_evidence",
            answer=answer,
            evidence_ids=[],
        )

    @staticmethod
    def _build_citations(
        answer: GroundedAnswer,
        context: EvidenceContext,
    ) -> tuple[Citation, ...]:
        if answer.status == "insufficient_evidence":
            return ()

        evidence_by_id = {
            item.evidence_id: item
            for item in context.items
        }

        unknown_ids = [
            evidence_id
            for evidence_id in answer.evidence_ids
            if evidence_id not in evidence_by_id
        ]

        if unknown_ids:
            raise ValueError(
                "Citation validation must run before citation construction."
            )

        selected_items = [
            evidence_by_id[evidence_id]
            for evidence_id in answer.evidence_ids
        ]
        selected_items.sort(key=lambda item: item.retrieval_rank)

        return tuple(
            Citation(
                evidence_id=item.evidence_id,
                file_name=item.file_name,
                section_path=list(item.section_path),
            )
            for item in selected_items
        )

    @staticmethod
    def _validate_citation_membership(
        answer: GroundedAnswer,
        context: EvidenceContext,
    ) -> None:
        if answer.status == "insufficient_evidence":
            return

        available_ids = {item.evidence_id for item in context.items}
        unknown_ids = [
            evidence_id
            for evidence_id in answer.evidence_ids
            if evidence_id not in available_ids
        ]

        if unknown_ids:
            raise InvalidCitationError(
                "The answer cited evidence IDs that were not supplied "
                f"to the model: {unknown_ids}."
            )

    def answer(
        self,
        query: str,
        top_k: int = 5,
    ) -> GroundedAnswerResult:
        """Return a grounded answer and citations for a user query."""

        results = self._retriever.retrieve(query, top_k=top_k)
        context = self._context_builder.build(
            query,
            results,
            num_ctx=self._num_ctx,
            max_new_tokens=self._max_new_tokens,
        )

        if not context.has_evidence:
            return GroundedAnswerResult(
                answer=self._insufficient_evidence_answer(query),
                citations=(),
                generation_result=None,
            )

        if context.prompt is None:
            raise RuntimeError(
                "Evidence context contains evidence but has no rendered prompt."
            )

        generation: GroundedGenerationOutput = self._generator.generate(
            context.prompt,
            num_ctx=self._num_ctx,
            max_new_tokens=self._max_new_tokens,
        )

        self._validate_citation_membership(generation.answer, context)
        citations = self._build_citations(generation.answer, context)

        return GroundedAnswerResult(
            answer=generation.answer,
            citations=citations,
            generation_result=generation.generation_result,
        )