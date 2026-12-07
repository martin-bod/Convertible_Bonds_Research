"""Small, explicit input checks.

Every check returns the validated value as a ``float`` so it can be used inline,
and raises :class:`~cbresearch.core.exceptions.ValidationError` with the parameter
name in the message.
"""

import itertools
import math
from collections.abc import Sequence

from cbresearch.core.exceptions import ValidationError


def require_finite(name: str, value: float) -> float:
    """Return ``value`` as a float, or raise if it is NaN or infinite."""
    value = float(value)
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return value


def require_positive(name: str, value: float) -> float:
    """Return ``value`` if it is finite and strictly positive."""
    value = require_finite(name, value)
    if value <= 0.0:
        raise ValidationError(f"{name} must be > 0, got {value!r}")
    return value


def require_non_negative(name: str, value: float) -> float:
    """Return ``value`` if it is finite and non-negative."""
    value = require_finite(name, value)
    if value < 0.0:
        raise ValidationError(f"{name} must be >= 0, got {value!r}")
    return value


def require_int_at_least(name: str, value: int, minimum: int) -> int:
    """Return ``value`` if it is an integer greater than or equal to ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValidationError(f"{name} must be >= {minimum}, got {value}")
    return value


def require_non_decreasing(name: str, values: Sequence[float]) -> None:
    """Raise if ``values`` is not sorted in non-decreasing order."""
    for a, b in itertools.pairwise(values):
        if b < a:
            raise ValidationError(f"{name} must be sorted in increasing order")


def require_strictly_increasing(name: str, values: Sequence[float]) -> None:
    """Raise if ``values`` is not strictly increasing."""
    for a, b in itertools.pairwise(values):
        if b <= a:
            raise ValidationError(f"{name} must be strictly increasing")
