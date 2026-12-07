import math

import numpy as np
import pytest

from cbresearch.core import ArbitrageError, ValidationError
from cbresearch.market import MarketData
from cbresearch.pricing.time_grid import build_contract_terms
from cbresearch.pricing.trees import BinomialGeometry, Discounting, TrinomialGeometry
from cbresearch.pricing.trees.lattice import roll_back
from tests.fixtures import contracts as fx


def test_crr_matches_forward() -> None:
    g = BinomialGeometry(100.0, 0.3, 0.02, 0.01)
    nxt = g.spots(1)
    assert float(g.expectation(nxt)[0]) == pytest.approx(100.0 * math.exp(0.02 * 0.01), rel=1e-14)
    assert g.spots(2)[1] == pytest.approx(100.0)


def test_trinomial_matches_log_moments() -> None:
    sigma, drift, dt = 0.3, 0.02, 0.01
    g = TrinomialGeometry(100.0, sigma, drift, dt)
    pu, pm, pd = g.probabilities
    assert pu + pm + pd == pytest.approx(1.0)
    x = np.log(g.spots(1) / 100.0)
    nu = drift - 0.5 * sigma**2
    mean = float(g.expectation(x)[0])
    second = float(g.expectation(x**2)[0])
    assert mean == pytest.approx(nu * dt, rel=1e-12)
    assert second - mean**2 == pytest.approx(sigma**2 * dt, rel=1e-12)
    assert pm == pytest.approx(2.0 / 3.0, abs=1e-3)


def test_arbitrage_checks() -> None:
    with pytest.raises(ArbitrageError):
        BinomialGeometry(100.0, 0.01, 0.2, 1.0)
    with pytest.raises(ArbitrageError):
        TrinomialGeometry(100.0, 0.2, 0.0, 0.01, stretch=0.5)


def test_non_uniform_grid_is_rejected() -> None:
    b = fx.AMERICAN_NO_CALL
    terms = build_contract_terms(b, np.array([0.0, 1.0, 5.0]))
    g = BinomialGeometry(100.0, 0.2, 0.0, 1.0)
    with pytest.raises(ValidationError):
        roll_back(g, terms, b, MarketData(100.0, 0.2, 0.0), Discounting.RISK_FREE)
