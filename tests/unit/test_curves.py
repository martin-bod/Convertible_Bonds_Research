"""Zero curves, spreaded curves and the term structures of :class:`MarketData`."""

import math

import numpy as np
import pytest

from cbresearch.core.exceptions import ValidationError
from cbresearch.market import FlatCurve, MarketData, SpreadedCurve, TermStructure, ZeroCurve

CURVE = ZeroCurve.from_pairs([(5.0, 0.045), (0.25, 0.02), (2.0, 0.035), (10.0, 0.05)])


def test_zero_rates_at_the_pillars_and_flat_outside() -> None:
    assert CURVE.times == (0.25, 2.0, 5.0, 10.0)
    for t, z in zip(CURVE.times, CURVE.rates, strict=True):
        assert CURVE.zero_rate(t) == pytest.approx(z, abs=1e-15)
    assert CURVE.zero_rate(0.1) == pytest.approx(0.02)
    assert CURVE.zero_rate(0.0) == pytest.approx(0.02)
    assert CURVE.zero_rate(30.0) == pytest.approx(0.05)
    assert CURVE.discount_factor(5.0) == pytest.approx(math.exp(-0.045 * 5.0))
    df = CURVE.discount_factor(np.array([2.0, 10.0]))
    np.testing.assert_allclose(df, np.exp(-np.array([0.07, 0.5])))


def test_forward_rates_are_flat_between_pillars() -> None:
    fwd = (0.045 * 5.0 - 0.035 * 2.0) / 3.0
    assert CURVE.forward_rate(2.5, 4.0) == pytest.approx(fwd)
    assert CURVE.forward_rate(2.0, 5.0) == pytest.approx(fwd)
    rates = CURVE.forward_rates(np.array([0.0, 2.0, 5.0]))
    np.testing.assert_allclose(rates, [0.035, fwd])
    # the integral of the forwards gives back the discount factor
    grid = np.linspace(0.0, 12.0, 97)
    integral = float(np.sum(CURVE.forward_rates(grid) * np.diff(grid)))
    assert math.exp(-integral) == pytest.approx(CURVE.discount_factor(12.0), rel=1e-12)
    # before 0 (extra lattice levels): the first forward extended backwards
    assert CURVE.forward_rate(-0.2, -0.1) == pytest.approx(0.02)


def test_shift_and_roll() -> None:
    up = CURVE.shifted(0.01)
    assert up.zero_rate(3.0) == pytest.approx(CURVE.zero_rate(3.0) + 0.01)
    assert up.forward_rate(3.0, 4.0) == pytest.approx(CURVE.forward_rate(3.0, 4.0) + 0.01)
    later = CURVE.rolled(1.0)
    for t in (0.5, 1.0, 4.0, 8.5):  # up to the last pillar (flat zero rate beyond)
        assert later.forward_rate(t, t + 0.5) == pytest.approx(CURVE.forward_rate(t + 1.0, t + 1.5))
    assert CURVE.rolled(0.0) is CURVE
    assert CURVE.rolled(20.0).zero_rate(1.0) == pytest.approx(0.05)


def test_invalid_curves() -> None:
    with pytest.raises(ValidationError):
        ZeroCurve((), ())
    with pytest.raises(ValidationError):
        ZeroCurve((1.0, 1.0), (0.01, 0.02))
    with pytest.raises(ValidationError):
        ZeroCurve((0.0, 1.0), (0.01, 0.02))
    with pytest.raises(ValidationError):
        ZeroCurve((1.0,), (math.nan,))
    with pytest.raises(ValidationError):
        ZeroCurve.from_pairs([])
    with pytest.raises(ValidationError):
        CURVE.forward_rates(np.array([1.0, 1.0]))


def test_flat_and_spreaded_curves() -> None:
    flat = FlatCurve(0.03)
    assert isinstance(flat, TermStructure)
    assert isinstance(CURVE, TermStructure)
    assert flat.forward_rate(1.0, 2.0) == 0.03
    assert flat.shifted(0.01).rate == pytest.approx(0.04)
    assert flat.rolled(2.0) is flat
    risky = SpreadedCurve(CURVE, ZeroCurve((1.0, 5.0), (0.01, 0.03)))
    assert risky.zero_rate(5.0) == pytest.approx(0.075)
    assert risky.discount_factor(5.0) == pytest.approx(math.exp(-0.075 * 5.0))
    assert risky.shifted(0.01).zero_rate(5.0) == pytest.approx(0.085)
    assert risky.rolled(1.0).forward_rate(1.0, 2.0) == pytest.approx(risky.forward_rate(2.0, 3.0))


def test_market_without_curves_is_unchanged() -> None:
    m = MarketData(100.0, 0.25, 0.04, credit_spread=0.02)
    assert not m.has_term_structure
    times = np.array([0.0, 0.3, 1.0])
    np.testing.assert_array_equal(m.forward_rates(times), [0.04, 0.04])
    np.testing.assert_array_equal(m.forward_spreads(times), [0.02, 0.02])
    assert m.flattened(5.0) is m
    assert m.risky_curve.zero_rate(3.0) == pytest.approx(0.06)


def test_market_with_curves() -> None:
    spread = ZeroCurve((1.0, 5.0), (0.01, 0.03))
    m = MarketData(100.0, 0.25, 0.0).with_curves(CURVE, spread, horizon=5.0)
    assert m.has_term_structure
    assert m.rate == pytest.approx(0.045)
    assert m.credit_spread == pytest.approx(0.03)
    assert m.risky_rate == pytest.approx(0.075)
    assert m.risky_curve.discount_factor(5.0) == pytest.approx(math.exp(-0.075 * 5.0))
    np.testing.assert_allclose(
        m.forward_spreads(np.array([1.0, 5.0])), [(0.15 - 0.01) / 4.0], rtol=1e-12
    )
    flat = m.flattened(5.0)
    assert flat.rate_curve is None
    assert flat.credit_curve is None
    assert flat.rate == pytest.approx(0.045)
    assert flat.credit_spread == pytest.approx(0.03)
    # bumps shift the curves in parallel
    up = m.bumped(rate=0.01, credit_spread=0.002)
    assert up.risk_free_curve.zero_rate(2.0) == pytest.approx(0.045)
    assert up.spread_curve.zero_rate(5.0) == pytest.approx(0.032)
    assert up.rate == pytest.approx(0.055)
    assert m.bumped(spot=1.0).rate_curve is m.rate_curve
    # only one curve: the other input stays flat
    half = MarketData(100.0, 0.25, 0.0, credit_spread=0.02).with_curves(CURVE, horizon=2.0)
    assert half.rate == pytest.approx(0.035)
    np.testing.assert_array_equal(half.forward_spreads(np.array([0.0, 1.0])), [0.02])
