"""Build a token-bounded evidence context from retrieval results."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from app.retrieval.models import RetrievalResult

PromptRenderer = Callable[[str, str], str]
TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class EvidenceItem:
    """A retrieved result prepared for one grounded-generation request."""

    evidence_id: str
    retrieval_rank: int
    result: RetrievalResult
    file_name: str
    section_path: tuple[str, ...]

    def to_prompt_payload(self) -> dict[str, Any]:
        """Return only the evidence fields that may be shown to the model."""

        return {
            "evidence_id": self.evidence_id,
            "file_name": self.file_name,
            "section_path": list(self.section_path),
            "text": self.result.text,
        }


@dataclass(frozen=True)
class EvidenceContext:
    """The selected evidence and the rendered prompt that fits the budget."""

    items: tuple[EvidenceItem, ...]
    prompt: str | None
    prompt_token_count: int | None
    prompt_budget: int

    @property
    def has_evidence(self) -> bool:
        """Return whether at least one complete chunk was selected."""

        return bool(self.items)


class EvidenceContextBuilder:
    """Select whole retrieved chunks while preserving their original order."""

    def __init__(
        self,
        token_counter: TokenCounter,
        prompt_renderer: PromptRenderer,
        safety_margin: int = 32,
    ) -> None:
        if not callable(token_counter):
            raise TypeError("token_counter must be callable.")

        if not callable(prompt_renderer):
            raise TypeError("prompt_renderer must be callable.")

        if isinstance(safety_margin, bool) or not isinstance(safety_margin, int):
            raise TypeError("safety_margin must be an integer.")

        if safety_margin < 0:
            raise ValueError("safety_margin cannot be negative.")

        self.token_counter = token_counter
        self.prompt_renderer = prompt_renderer
        self.safety_margin = safety_margin

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    @staticmethod
    def _create_item(
        retrieval_rank: int,
        result: RetrievalResult,
    ) -> EvidenceItem:
        if not isinstance(result, RetrievalResult):
            raise TypeError("Every result must be a RetrievalResult.")

        if not result.text.strip():
            raise ValueError(
                f"Retrieved result at rank {retrieval_rank} has empty text."
            )

        metadata = result.metadata
        file_name = metadata.get("file_name")

        if not isinstance(file_name, str) or not file_name.strip():
            raise ValueError(
                f"Retrieved result at rank {retrieval_rank} "
                "has no valid file_name metadata."
            )

        raw_section_path = metadata.get("section_path")

        if isinstance(raw_section_path, str):
            section_path = (raw_section_path,)
        elif isinstance(raw_section_path, (list, tuple)):
            if not all(isinstance(part, str) for part in raw_section_path):
                raise ValueError(
                    f"Retrieved result at rank {retrieval_rank} "
                    "has an invalid section_path."
                )
            section_path = tuple(raw_section_path)
        else:
            raise ValueError(
                f"Retrieved result at rank {retrieval_rank} "
                "has no valid section_path metadata."
            )

        if not section_path or any(not part.strip() for part in section_path):
            raise ValueError(
                f"Retrieved result at rank {retrieval_rank} has an empty section_path."
            )

        return EvidenceItem(
            evidence_id=f"E{retrieval_rank}",
            retrieval_rank=retrieval_rank,
            result=result,
            file_name=file_name,
            section_path=section_path,
        )

    @staticmethod
    def _serialize_items(items: Sequence[EvidenceItem]) -> str:
        payload = [item.to_prompt_payload() for item in items]

        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def _render_prompt(
        self,
        query: str,
        items: Sequence[EvidenceItem],
    ) -> str:
        evidence_json = self._serialize_items(items)
        prompt = self.prompt_renderer(query, evidence_json)

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt_renderer must return non-empty text.")

        return prompt

    def _count_tokens(self, prompt: str) -> int:
        token_count = self.token_counter(prompt)

        if isinstance(token_count, bool) or not isinstance(token_count, int):
            raise TypeError("token_counter must return an integer.")

        if token_count < 0:
            raise ValueError("token_counter cannot return a negative value.")

        return token_count

    def build(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        *,
        num_ctx: int,
        max_new_tokens: int,
    ) -> EvidenceContext:
        """Select complete chunks whose rendered prompt fits the input budget."""

        if not isinstance(query, str):
            raise TypeError("query must be a string.")

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("query must not be empty or whitespace-only.")

        if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
            raise TypeError("results must be a sequence of RetrievalResult objects.")

        self._validate_positive_int(num_ctx, "num_ctx")
        self._validate_positive_int(max_new_tokens, "max_new_tokens")

        prompt_budget = num_ctx - max_new_tokens - self.safety_margin

        if prompt_budget <= 0:
            raise ValueError(
                "No prompt budget remains after reserving output tokens "
                "and the safety margin."
            )

        if not results:
            return EvidenceContext(
                items=(),
                prompt=None,
                prompt_token_count=None,
                prompt_budget=prompt_budget,
            )

        ranked_items = tuple(
            self._create_item(rank, result)
            for rank, result in enumerate(results, start=1)
        )

        selected_items: list[EvidenceItem] = []
        selected_prompt: str | None = None
        selected_token_count: int | None = None

        for item in ranked_items:
            candidate_items = [*selected_items, item]
            candidate_prompt = self._render_prompt(
                normalized_query,
                candidate_items,
            )
            candidate_token_count = self._count_tokens(candidate_prompt)

            if candidate_token_count <= prompt_budget:
                selected_items.append(item)
                selected_prompt = candidate_prompt
                selected_token_count = candidate_token_count

        return EvidenceContext(
            items=tuple(selected_items),
            prompt=selected_prompt,
            prompt_token_count=selected_token_count,
            prompt_budget=prompt_budget,
        )
