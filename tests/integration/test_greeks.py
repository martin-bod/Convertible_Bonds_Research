"""Greeks: engines against references, cross-engine agreement, PDE identity, bounds."""

import pytest

from cbresearch.market import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.tsiveriotis_fernandes import TFEuropeanClosedForm, TFPDEPricer
from cbresearch.risk import (
    CALENDAR_DAY,
    BumpSizes,
    Greeks,
    bump_greeks,
    pde_greeks,
    three_point_derivatives,
    tree_greeks,
)
from tests.fixtures import contracts as fx

FINE = BumpSizes(spot=1e-3, vol=1e-4, rate=1e-5, credit=1e-5)
TOL = {"delta": 1e-3, "gamma": 2e-5, "vega": 2e-3, "theta": 3e-5, "rho": 2e-5, "credit_rho": 2e-5}


def assert_close(g: Greeks, ref: Greeks, skip: tuple[str, ...] = ()) -> None:
    for k, tol in TOL.items():
        if k not in skip:
            assert getattr(g, k) == pytest.approx(getattr(ref, k), abs=tol), k


def test_three_point_derivatives_exact_for_quadratics() -> None:
    def f(x: float) -> float:
        return 3.0 * x**2 - 2.0 * x + 1.0

    s = (0.9, 1.0, 1.3)
    d1, d2 = three_point_derivatives(s, (f(s[0]), f(s[1]), f(s[2])))
    assert d1 == pytest.approx(4.0)
    assert d2 == pytest.approx(6.0)


def test_bump_engine_reproduces_analytic_bs_greeks() -> None:
    b, m = fx.COUPON_EUROPEAN, fx.MARKET
    model = BlackScholesApproximation()
    assert_close(bump_greeks(model, b, m, FINE), model.greeks(b, m))


@pytest.mark.parametrize(
    "engine",
    [
        lambda b, m: tree_greeks(b, m, kind="binomial", n_steps=1000),
        lambda b, m: tree_greeks(b, m, kind="trinomial", n_steps=1000),
        lambda b, m: pde_greeks(b, m, TFPDEPricer(800, 500)),
    ],
    ids=["tf_binomial", "tf_trinomial", "tf_pde"],
)
def test_tf_greeks_match_closed_form(engine: object) -> None:
    b, m = fx.COUPON_EUROPEAN, fx.MARKET
    ref = bump_greeks(TFEuropeanClosedForm(), b, m, FINE)
    assert_close(engine(b, m), ref)  # type: ignore[operator]


def test_without_credit_tf_greeks_match_bs_analytic() -> None:
    b, m = fx.COUPON_EUROPEAN, fx.MARKET.bumped(credit_spread=-fx.MARKET.credit_spread)
    ref = BlackScholesApproximation().greeks(b, m)
    # credit rho differs by construction: TF only discounts the cash component at r + r_c
    assert_close(tree_greeks(b, m, n_steps=1000), ref, skip=("credit_rho",))
    assert_close(pde_greeks(b, m, TFPDEPricer(800, 500)), ref, skip=("credit_rho",))


def test_tf_rate_and_credit_sensitivities_coincide_at_zero_spread() -> None:
    """At r_c = 0 the n(d2) terms of ∂V/∂r cancel, so ∂V/∂r = ∂V/∂r_c exactly."""
    b, m = fx.COUPON_EUROPEAN, fx.MARKET.bumped(credit_spread=-fx.MARKET.credit_spread)
    g = bump_greeks(TFEuropeanClosedForm(), b, m, FINE)
    assert g.rho == pytest.approx(g.credit_rho, rel=1e-6)


def test_american_tree_and_pde_greeks_agree() -> None:
    b, m = fx.AMERICAN_NO_CALL, fx.MARKET
    tree = tree_greeks(b, m, n_steps=2000)
    pde = pde_greeks(b, m, TFPDEPricer(1600, 1000))
    assert tree.delta == pytest.approx(pde.delta, abs=1e-3)
    assert tree.gamma == pytest.approx(pde.gamma, rel=1e-2)
    assert tree.vega == pytest.approx(pde.vega, abs=5e-3)
    assert tree.theta == pytest.approx(pde.theta, abs=1e-4)
    assert tree.credit_rho == pytest.approx(pde.credit_rho, abs=2e-4)


def test_pde_greeks_satisfy_tf_equation_in_continuation_region() -> None:
    """Θ + ½σ²S²Γ + (r − q)SΔ − rV − r_c C = 0 where no right is exercised."""
    b, m = fx.AMERICAN_NO_CALL, fx.MARKET
    pricer = TFPDEPricer(1600, 1000)
    g = pde_greeks(b, m, pricer)
    res = pricer.price(b, m)
    S = m.spot
    residual = (
        g.theta / CALENDAR_DAY
        + 0.5 * m.volatility**2 * S**2 * g.gamma
        + (m.rate - m.dividend_yield) * S * g.delta
        - m.rate * res.price
        - m.credit_spread * res.cash_component  # type: ignore[operator]
    )
    assert abs(residual) < 2e-3  # per year, on a price of about 116


def test_pde_greeks_are_stable_under_refinement() -> None:
    b, m = fx.CALLABLE_PUTABLE, fx.MARKET
    g1 = pde_greeks(b, m, TFPDEPricer(800, 500))
    g2 = pde_greeks(b, m, TFPDEPricer(1600, 1000))
    assert g1.delta == pytest.approx(g2.delta, abs=1e-3)
    assert g1.gamma == pytest.approx(g2.gamma, rel=1e-2)
    assert g1.vega == pytest.approx(g2.vega, abs=5e-3)
    assert g1.theta == pytest.approx(g2.theta, abs=1e-4)


@pytest.mark.parametrize("spot", [40.0, 80.0, 100.0, 130.0, 200.0])
def test_straight_convertible_greek_bounds(spot: float) -> None:
    m = MarketData(spot, 0.25, 0.04, 0.02, 0.03)
    g = pde_greeks(fx.AMERICAN_NO_CALL, m, TFPDEPricer(400, 200))
    assert -1e-6 <= g.delta <= fx.KAPPA + 1e-6
    assert g.gamma >= -1e-6
    assert g.vega >= -1e-6
    assert g.credit_rho <= 1e-9
