"""Discount curves.

Version 1 uses flat, continuously compounded curves. Pricers that only need a
discount factor depend on the :class:`DiscountCurve` protocol, so that term
structures can be added later without changing them.
"""

from dataclasses import dataclass
from typing import Protocol, overload, runtime_checkable

import numpy as np

from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_finite


@runtime_checkable
class DiscountCurve(Protocol):
    """Anything that returns discount factors for times in years."""

    @overload
    def discount_factor(self, t: float) -> float: ...
    @overload
    def discount_factor(self, t: FloatArray) -> FloatArray: ...
    def discount_factor(self, t: float | FloatArray) -> float | FloatArray:
        """Return the discount factor ``P(0, t)``."""
        ...


@dataclass(frozen=True, slots=True)
class FlatCurve:
    """Flat curve with continuously compounded rate ``rate``: ``P(0, t) = exp(-rate·t)``."""

    rate: float

    def __post_init__(self) -> None:
        require_finite("rate", self.rate)

    @overload
    def discount_factor(self, t: float) -> float: ...
    @overload
    def discount_factor(self, t: FloatArray) -> FloatArray: ...
    def discount_factor(self, t: float | FloatArray) -> float | FloatArray:
        """Return ``exp(-rate·t)``."""
        if isinstance(t, np.ndarray):
            return np.exp(-self.rate * t)
        return float(np.exp(-self.rate * float(t)))
