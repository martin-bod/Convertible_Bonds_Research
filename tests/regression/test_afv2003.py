"""Reproduction of Ayache, Forsyth and Vetzal (2003), Tables 2-4.

The grids differ from theirs (uniform in ln S here, finite volumes there), so the
values agree in the limit and closely at each resolution, not digit for digit.
"""

import pytest

from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.trees import TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import (
    ConstraintMethod,
    TFPDEPricer,
    TFTrinomialPricer,
)
from tests.fixtures import afv2003 as afv


def test_no_default_value_table3() -> None:
    res = TFPDEPricer(1600, 1600).price(afv.BOND, afv.MARKET_NO_DEFAULT)
    assert res.price == pytest.approx(afv.NO_DEFAULT[3200], abs=5e-4)


def test_no_default_value_trinomial_tree() -> None:
    res = TrinomialPricer(4000).price(afv.BOND, afv.MARKET_NO_DEFAULT)
    assert res.price == pytest.approx(afv.NO_DEFAULT[3200], abs=2e-3)


def test_tf_partially_implicit_table4() -> None:
    res = TFPDEPricer(1600, 1600).price(afv.BOND, afv.MARKET_TF)
    assert res.price == pytest.approx(afv.TF_IMPLICIT[1600], abs=1e-2)
    assert res.diagnostics["constraints"] == "implicit"


def test_tf_explicit_constraints_table4() -> None:
    res = TFPDEPricer(3200, 3200, constraints=ConstraintMethod.PROJECTION).price(
        afv.BOND, afv.MARKET_TF
    )
    assert res.price == pytest.approx(afv.TF_EXPLICIT[3200], abs=2e-3)


def test_tf_is_below_no_default_value() -> None:
    tf = TFPDEPricer(800, 800).price(afv.BOND, afv.MARKET_TF).price
    no_default = TFPDEPricer(800, 800).price(afv.BOND, afv.MARKET_NO_DEFAULT).price
    assert no_default - tf == pytest.approx(1.98, abs=0.05)  # "about $2.00" in AFV


@pytest.mark.slow
def test_tf_partially_implicit_converged_value() -> None:
    res = TFPDEPricer(6400, 6400).price(afv.BOND, afv.MARKET_TF)
    assert res.price == pytest.approx(afv.TF_IMPLICIT[6400], abs=1e-3)


@pytest.mark.slow
def test_tf_trinomial_tree_is_close() -> None:
    """TF trees converge erratically on callable bonds (see CHANGELOG); loose tolerance."""
    res = TFTrinomialPricer(4000).price(afv.BOND, afv.MARKET_TF)
    assert res.price == pytest.approx(afv.TF_IMPLICIT[6400], abs=0.05)


# --------------------------------------------- hedge model (Poisson default), Table 2

PARTIAL = HazardModel(eta=0.0)  # p = r_c/(1 - R) = 0.02 from the market spread
TOTAL = HazardModel(eta=1.0)


def test_hedge_partial_default_table2() -> None:
    res = HazardPDEPricer(1600, 1600, model=PARTIAL).price(afv.BOND, afv.MARKET_TF)
    assert res.diagnostics["hazard_rate"] == pytest.approx(0.02)
    assert res.price == pytest.approx(afv.HEDGE_PARTIAL[3200], abs=2e-3)


def test_hedge_total_default_table2() -> None:
    res = HazardPDEPricer(1600, 1600, model=TOTAL).price(afv.BOND, afv.MARKET_TF)
    assert res.price == pytest.approx(afv.HEDGE_TOTAL[3200], abs=7e-3)


def test_hedge_models_bracket_tf_by_about_one_dollar() -> None:
    """AFV: partial default about $1 above TF, total default about $1 below."""
    partial = HazardPDEPricer(800, 800, model=PARTIAL).price(afv.BOND, afv.MARKET_TF).price
    total = HazardPDEPricer(800, 800, model=TOTAL).price(afv.BOND, afv.MARKET_TF).price
    tf = TFPDEPricer(800, 800).price(afv.BOND, afv.MARKET_TF).price
    assert partial - tf == pytest.approx(0.94, abs=0.05)
    assert tf - total == pytest.approx(1.24, abs=0.05)


@pytest.mark.slow
def test_hedge_total_default_converged_value() -> None:
    """First order in Δτ: Richardson extrapolation of 3200/6400 matches AFV."""
    v = {
        n: HazardPDEPricer(n, n, model=TOTAL).price(afv.BOND, afv.MARKET_TF).price
        for n in (3200, 6400)
    }
    extrapolated = 2.0 * v[6400] - v[3200]
    assert extrapolated == pytest.approx(afv.HEDGE_TOTAL[3200], abs=1e-3)
    partial = HazardPDEPricer(6400, 6400, model=PARTIAL).price(afv.BOND, afv.MARKET_TF).price
    assert partial == pytest.approx(afv.HEDGE_PARTIAL[3200], abs=5e-4)
