"""Core utilities: exceptions, type aliases and input validation."""

from cbresearch.core.exceptions import (
    ArbitrageError,
    CBResearchError,
    ConvergenceError,
    ValidationError,
)

__all__ = ["ArbitrageError", "CBResearchError", "ConvergenceError", "ValidationError"]
