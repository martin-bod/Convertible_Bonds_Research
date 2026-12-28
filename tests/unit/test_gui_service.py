"""GUI back end: inputs → contract, every model, Greeks and display rows."""

import dataclasses
from typing import Any

import pytest

from cbresearch import examples as ex
from cbresearch.core import ValidationError
from cbresearch.gui.service import (
    DELTA_PERCENT_TITLE,
    GREEKS_INFO,
    MC_GAMMA_NOTE,
    PRESETS,
    ContractInputs,
    MarketInputs,
    Model,
    ModelSpec,
    greek_profile,
    greek_rows,
    greeks,
    is_finite_greeks,
    price,
    profile_spots,
    value,
)
from cbresearch.pricing.trees import CRRPricer, Discounting, TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFBinomialPricer,
    TFPDEPricer,
    TFTrinomialPricer,
)

FAST: dict[str, Any] = {"n_steps": 200, "n_space": 200, "n_time": 100, "n_paths": 2000}


def test_default_inputs_build_the_canonical_contract() -> None:
    assert ContractInputs().to_bond() == ex.AMERICAN_NO_CALL
    assert ContractInputs(has_call=True, has_put=True).to_bond() == ex.CALLABLE_PUTABLE
    assert ContractInputs(european=True).to_bond() == ex.COUPON_EUROPEAN
    assert MarketInputs().to_market() == ex.MARKET


def test_afv_preset_is_the_benchmark() -> None:
    contract, market = PRESETS["AFV (2003) benchmark"]
    assert contract.to_bond() == ex.AFV_BOND
    assert market.to_market() == ex.AFV_MARKET_TF


def test_zero_coupon_and_soft_call() -> None:
    bond = ContractInputs(coupon_rate=0.0, has_call=True, call_trigger=1.3).to_bond()
    assert not bond.coupons.periods
    assert bond.calls.periods[0].trigger == pytest.approx(1.3)


def test_invalid_inputs_are_rejected_by_the_library() -> None:
    with pytest.raises(ValidationError):
        ContractInputs(maturity=-1.0).to_bond()
    with pytest.raises(ValidationError):
        MarketInputs(volatility=-0.2).to_market()


DIRECT = {
    Model.CRR: CRRPricer(200, Discounting.RISKY),
    Model.TRINOMIAL: TrinomialPricer(200, Discounting.RISKY),
    Model.TF_BINOMIAL: TFBinomialPricer(200),
    Model.TF_TRINOMIAL: TFTrinomialPricer(200),
    Model.TF_PDE: TFPDEPricer(200, 100),
}


@pytest.mark.parametrize("model", list(DIRECT))
def test_gui_dispatches_to_the_library_pricer(model: Model) -> None:
    spec = ModelSpec(model=model, discounting=Discounting.RISKY, **FAST)
    expected = DIRECT[model].price(ex.CALLABLE, ex.MARKET).price  # type: ignore[attr-defined]
    assert price(ex.CALLABLE, ex.MARKET, spec).price == expected


@pytest.mark.parametrize("model", [Model.BLACK_SCHOLES, Model.TF_CLOSED_FORM])
def test_closed_forms_need_a_european_straight_bond(model: Model) -> None:
    spec = ModelSpec(model=model)
    assert price(ex.COUPON_EUROPEAN, ex.MARKET, spec).price > 0
    with pytest.raises(ValidationError):
        price(ex.CALLABLE, ex.MARKET, spec)


@pytest.mark.parametrize("model", list(Model))
def test_greeks_for_every_model(model: Model) -> None:
    spec = ModelSpec(model=model, **FAST)
    g = greeks(ex.COUPON_EUROPEAN, ex.MARKET, spec)
    assert is_finite_greeks(g)
    assert 0.0 < g.delta < 1.0
    assert g.gamma > 0.0


def test_valuation_sections_show_floor_and_tf_components() -> None:
    v = value(ex.CALLABLE_PUTABLE, ex.MARKET, ModelSpec(**FAST))
    sections = dict(v.sections())
    labels = {label for rows in sections.values() for label, _ in rows}
    assert {"Bond floor B", "TF cash component C", "TF equity component E"} <= labels
    assert "Put-adjusted bond floor" in labels
    assert sections["Price"][0] == ("Dirty price", f"{v.result.price:.4f}")
    assert ("Constraints", "implicit") in sections["Model"]


def test_greek_rows_and_profile() -> None:
    spec = ModelSpec(model=Model.BLACK_SCHOLES)
    g = greeks(ex.COUPON_EUROPEAN, ex.MARKET, spec)
    rows = greek_rows(g, ex.COUPON_EUROPEAN, ex.MARKET)
    names = [r[0] for r in rows]
    assert [n for n in names if n in {i.title for i in GREEKS_INFO}] == [
        i.title for i in GREEKS_INFO
    ]
    assert names[1] == DELTA_PERCENT_TITLE
    kappa = ex.COUPON_EUROPEAN.conversion_ratio
    assert rows[1][1] == f"{g.delta / kappa:.2%}"
    noisy = greek_rows(g, ex.COUPON_EUROPEAN, ex.MARKET, noisy_gamma=True)
    assert {r[0] for r in noisy if r[2] == MC_GAMMA_NOTE} == {"Gamma", "Gamma 1%"}
    spots = profile_spots(100.0, 5)
    assert spots[0] == pytest.approx(50.0)
    assert spots[-1] == pytest.approx(160.0)
    seen: list[int] = []
    prof = greek_profile(ex.COUPON_EUROPEAN, ex.MARKET, spec, spots, lambda i, n: seen.append(i))
    assert seen == [1, 2, 3, 4, 5]
    deltas = [p.delta for p in prof]
    assert deltas == sorted(deltas)  # delta increases with S


def test_hazard_model_dispatch_and_display() -> None:
    from cbresearch.pricing.credit import HazardModel, HazardPDEPricer

    spec = ModelSpec(model=Model.HAZARD_PDE, eta=1.0, recovery=0.4, alpha=-1.2, **FAST)
    expected = HazardPDEPricer(
        spec.n_space, spec.n_time, model=HazardModel(eta=1.0, recovery=0.4, alpha=-1.2)
    ).price(ex.CALLABLE, ex.MARKET)
    v = value(ex.CALLABLE, ex.MARKET, spec)
    assert v.result.price == expected.price
    sections = dict(v.sections())
    settings = dict(sections["Model"])
    assert settings["Recovery R"] == "40%"
    assert "Constraints" not in settings
    assert ("Hazard rate p0 = r_c/(1 − R)", "5.00%") in sections["Market metrics"]


def test_spec_settings_only_list_relevant_fields() -> None:
    tree = dict(ModelSpec(model=Model.CRR).settings())
    assert "Discounting" in tree
    assert "Space nodes" not in tree
    pde = dict(dataclasses.replace(ModelSpec(), model=Model.TF_PDE).settings())
    assert "Space nodes" in pde
    assert "Steps N" not in pde


def test_monte_carlo_greeks_under_heston_add_the_heston_rows() -> None:
    from cbresearch.market import HestonParameters

    market = dataclasses.replace(ex.MARKET, heston=HestonParameters(0.09, 2.0, 0.06, 0.8, -0.6))
    spec = ModelSpec(model=Model.MONTE_CARLO, **FAST)
    g = greeks(ex.COUPON_EUROPEAN, market, spec)
    assert g.heston is not None
    assert is_finite_greeks(g)
    names = [r[0] for r in greek_rows(g, ex.COUPON_EUROPEAN, market)]
    assert names[-6:] == [
        "Delta min. variance",
        "Delta % min. variance",
        "Vega short (√v0)",
        "Vega long (√θ)",
        "Correlation ρ",
        "Vol of vol ξ",
    ]
    assert greeks(ex.COUPON_EUROPEAN, ex.MARKET, spec).heston is None
