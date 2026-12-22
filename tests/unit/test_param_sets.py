"""Parameter sets of library bonds: save, reload, overwrite, delete."""

import dataclasses
import json
from pathlib import Path

import pytest

from cbresearch.core import ValidationError
from cbresearch.gui.param_sets import (
    ParamSet,
    default_model,
    delete_param_set,
    list_param_sets,
    load_param_set,
    save_param_set,
)
from cbresearch.gui.service import MarketInputs, Model, ModelSpec
from cbresearch.instruments.library import load_terms
from cbresearch.pricing.credit import RecoveryBasis

BOND = "AMZN_0.75_2030"


def _set(name: str, **market: float) -> ParamSet:
    return ParamSet(
        name=name,
        valuation_date="2026-12-11",
        market=MarketInputs(252.39, 0.37, 0.045, 0.0, 0.0069, **market),
        model=ModelSpec(
            model=Model.HAZARD_PDE,
            eta=1.0,
            recovery=0.4,
            alpha=-1.2,
            recovery_basis=RecoveryBasis.BOND_COMPONENT,
        ),
        market_price=100.5,
        snapshot="2026-12-11",
        note="hand-set borrow",
        rate_mode="Risk-free curve (snapshot)",
    )


def test_round_trip_overwrite_and_delete(tmp_path: Path) -> None:
    assert list_param_sets(BOND, tmp_path) == []
    base = _set("base", borrow_cost=0.003)
    path = save_param_set(BOND, base, tmp_path)
    loaded = load_param_set(BOND, "base", tmp_path)
    assert loaded.market == base.market
    assert loaded.model == base.model
    assert loaded.market_price == 100.5
    assert loaded.rate_mode == "Risk-free curve (snapshot)"
    assert loaded.updated  # stamped on save
    raw = json.loads(path.read_text())
    assert raw["sets"]["base"]["model"]["model"] == Model.HAZARD_PDE.value

    save_param_set(BOND, _set("stress", borrow_cost=0.05), tmp_path)
    save_param_set(BOND, _set("base", borrow_cost=0.004), tmp_path)  # overwrite
    assert list_param_sets(BOND, tmp_path) == ["base", "stress"]
    assert load_param_set(BOND, "base", tmp_path).market.borrow_cost == 0.004

    delete_param_set(BOND, "stress", tmp_path)
    assert list_param_sets(BOND, tmp_path) == ["base"]
    with pytest.raises(ValidationError):
        load_param_set(BOND, "stress", tmp_path)
    with pytest.raises(ValidationError):
        delete_param_set(BOND, "stress", tmp_path)
    with pytest.raises(ValidationError):
        save_param_set(BOND, _set("  "), tmp_path)


def test_old_files_without_new_keys_still_load(tmp_path: Path) -> None:
    raw = {
        "bond_id": BOND,
        "sets": {
            "old": {
                "valuation_date": "2026-12-11",
                "market": {"spot": 250.0, "volatility": 0.3, "rate": 0.04},
                "model": {"model": Model.TF_PDE.value, "unknown_key": 1},
            }
        },
    }
    (tmp_path / f"{BOND}.json").write_text(json.dumps(raw))
    p = load_param_set(BOND, "old", tmp_path)
    assert p.market.borrow_cost == 0.0
    assert p.rate_mode == ""
    assert p.model.model is Model.TF_PDE


def test_default_model_uses_the_seniority() -> None:
    terms = load_terms(BOND)
    spec = default_model(terms)
    assert spec.eta == 1.0
    assert spec.recovery == 0.40
    assert spec.alpha == 0.0
    desk = dataclasses.replace(terms, raw={**terms.raw, "credit_model": {"alpha": -1.4}})
    assert default_model(desk).alpha == -1.4
