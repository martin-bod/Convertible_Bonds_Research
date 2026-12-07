"""Shared pytest configuration."""

from collections.abc import Iterator

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _strict_floating_point() -> Iterator[None]:
    """Turn every floating-point anomaly (overflow, 0/0, invalid) into an error."""
    with np.errstate(all="raise"):
        yield
