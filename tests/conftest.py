"""Shared pytest configuration."""

from collections.abc import Iterator

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _strict_floating_point() -> Iterator[None]:
    """Turn floating-point anomalies (division by zero, overflow, invalid) into errors.

    Underflow is ignored: flushing ``exp(-large)`` to zero is benign and expected.
    """
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        yield
