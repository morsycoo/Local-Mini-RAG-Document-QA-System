"""Exceptions raised by grounded answer generation."""


class RagGenerationError(Exception):
    """Base exception for RAG generation failures."""


class InvalidCitationError(RagGenerationError):
    """Raised when an answer cites evidence not supplied to the model."""
