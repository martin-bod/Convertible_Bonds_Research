"""Regression against frozen values (see ``golden_cases.py`` to regenerate)."""

import pytest

from tests.regression.golden_cases import compute, load

#: Platform-independent tolerance: far above floating-point noise, far below any
#: model or discretisation change.
ABS_TOL = 1e-8


@pytest.fixture(scope="module")
def current() -> dict[str, float]:
    return compute()


def test_same_keys(current: dict[str, float]) -> None:
    assert set(current) == set(load())


def test_values_unchanged(current: dict[str, float]) -> None:
    frozen = load()
    changed = {
        k: (frozen[k], v)
        for k, v in current.items()
        if k in frozen and abs(v - frozen[k]) > ABS_TOL
    }
    assert not changed, f"{len(changed)} golden values changed: {changed}"
