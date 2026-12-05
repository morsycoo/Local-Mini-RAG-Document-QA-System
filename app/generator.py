"""Integrate grounded answer generation with the existing runtime."""

from dataclasses import dataclass
from typing import cast

from app.rag.models import GroundedAnswer
from app.runtime.base import RuntimeInterface
from app.runtime.exceptions import IncompleteGenerationError
from app.schemas import GenerationRequest, GenerationResult
from app.structured_output import parse_and_validate_model


@dataclass(frozen=True)
class GroundedGenerationOutput:
    """Validated RAG answer together with the original runtime result."""

    answer: GroundedAnswer
    generation_result: GenerationResult


class GroundedGenerator:
    """Generate and validate a grounded answer through an injected runtime."""

    def __init__(self, runtime: RuntimeInterface) -> None:
        self._runtime = runtime

    def generate(
        self,
        prompt: str,
        *,
        num_ctx: int,
        max_new_tokens: int,
    ) -> GroundedGenerationOutput:
        """Generate a non-streaming answer and validate its response contract."""

        request = GenerationRequest(
            prompt=prompt,
            format=GroundedAnswer.model_json_schema(),
            stream=False,
            num_ctx=num_ctx,
            max_new_tokens=max_new_tokens,
        )

        result = self._runtime.generate(request)

        if not result.done:
            raise IncompleteGenerationError(
                "Grounded answer generation did not complete."
            )

        answer = cast(
            GroundedAnswer,
            parse_and_validate_model(result.text, GroundedAnswer),
        )

        return GroundedGenerationOutput(
            answer=answer,
            generation_result=result,
        )
