"""Tests for grounded generation through the existing runtime interface."""

import pytest

from app.rag.generator import GroundedGenerator
from app.rag.models import GroundedAnswer
from app.runtime.exceptions import IncompleteGenerationError
from app.schemas import GenerationRequest, GenerationResult
from app.structured_output import (
    StructuredOutputParsingError,
    StructuredOutputValidationError,
)


class FakeRuntime:
    """Capture a generation request and return a prepared result or error."""

    def __init__(
        self,
        result: GenerationResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)

        if self.error is not None:
            raise self.error

        if self.result is None:
            raise AssertionError("FakeRuntime requires a result or an error.")

        return self.result


def make_result(
    text: str,
    *,
    done: bool = True,
) -> GenerationResult:
    return GenerationResult(
        text=text,
        model="test-model",
        done=done,
        prompt_eval_count=120,
        eval_count=24,
        client_latency_ms=10.0,
    )


def test_generate_builds_request_and_returns_validated_answer() -> None:
    runtime_result = make_result(
        '{"status":"answered",'
        '"answer":"The evidence-supported answer.",'
        '"evidence_ids":["E1"]}'
    )
    runtime = FakeRuntime(result=runtime_result)
    generator = GroundedGenerator(runtime)

    output = generator.generate(
        "Grounded test prompt",
        num_ctx=4096,
        max_new_tokens=128,
    )

    assert len(runtime.requests) == 1

    request = runtime.requests[0]
    assert request.prompt == "Grounded test prompt"
    assert request.format == GroundedAnswer.model_json_schema()
    assert request.stream is False
    assert request.num_ctx == 4096
    assert request.max_new_tokens == 128

    assert output.answer == GroundedAnswer(
        status="answered",
        answer="The evidence-supported answer.",
        evidence_ids=["E1"],
    )
    assert output.generation_result is runtime_result


def test_generate_accepts_insufficient_evidence_response() -> None:
    runtime = FakeRuntime(
        result=make_result(
            '{"status":"insufficient_evidence",'
            '"answer":"The available evidence is insufficient.",'
            '"evidence_ids":[]}'
        )
    )
    generator = GroundedGenerator(runtime)

    output = generator.generate(
        "Grounded test prompt",
        num_ctx=4096,
        max_new_tokens=128,
    )

    assert output.answer.status == "insufficient_evidence"
    assert output.answer.evidence_ids == []


def test_generate_rejects_incomplete_result_before_parsing() -> None:
    runtime = FakeRuntime(result=make_result("this is not JSON", done=False))
    generator = GroundedGenerator(runtime)

    with pytest.raises(IncompleteGenerationError):
        generator.generate(
            "Grounded test prompt",
            num_ctx=4096,
            max_new_tokens=128,
        )


def test_generate_propagates_runtime_error_unchanged() -> None:
    runtime_error = RuntimeError("Fake runtime failure.")
    runtime = FakeRuntime(error=runtime_error)
    generator = GroundedGenerator(runtime)

    with pytest.raises(RuntimeError, match="Fake runtime failure"):
        generator.generate(
            "Grounded test prompt",
            num_ctx=4096,
            max_new_tokens=128,
        )


def test_generate_rejects_invalid_json() -> None:
    runtime = FakeRuntime(result=make_result("{not valid JSON"))
    generator = GroundedGenerator(runtime)

    with pytest.raises(StructuredOutputParsingError):
        generator.generate(
            "Grounded test prompt",
            num_ctx=4096,
            max_new_tokens=128,
        )


def test_generate_rejects_json_that_violates_answer_contract() -> None:
    runtime = FakeRuntime(
        result=make_result(
            '{"status":"answered",'
            '"answer":"An answer without evidence IDs.",'
            '"evidence_ids":[]}'
        )
    )
    generator = GroundedGenerator(runtime)

    with pytest.raises(StructuredOutputValidationError):
        generator.generate(
            "Grounded test prompt",
            num_ctx=4096,
            max_new_tokens=128,
        )
