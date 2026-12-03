"""Exceptions for semantic retrieval."""


class RetrievalError(Exception):
    """Base exception for retrieval operations."""


class InvalidQueryError(RetrievalError):
    """Raised when the query or retrieval parameters are invalid."""


class QueryEmbeddingError(RetrievalError):
    """Raised when query embedding generation or validation fails."""


class RetrievalExecutionError(RetrievalError):
    """Raised when vector search execution fails."""


class RetrievalResponseError(RetrievalError):
    """Raised when the vector store response is malformed."""
