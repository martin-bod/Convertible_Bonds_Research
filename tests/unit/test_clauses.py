"""Contingent conversion and make-whole: clause objects, bond terms, exercise policy."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments import ContingentConversion, MakeWholeTable
from cbresearch.instruments.library import load_terms
from cbresearch.pricing.events import fundamental_change_value, make_whole_shares
from cbresearch.pricing.policy import CallTreatment, Region, apply_exercise_policy
from cbresearch.pricing.time_grid import build_contract_terms, uniform_times

TABLE = MakeWholeTable(
    stock_prices=(50.0, 100.0, 200.0),
    times=(0.0, 2.0),
    additional_shares=((0.4, 0.2, 0.0), (0.2, 0.1, 0.0)),
    on_call=True,
)


# ------------------------------------------------------------------ clause objects


def test_contingent_conversion_is_active_before_until() -> None:
    coco = ContingentConversion(1.3, 2.0)
    assert coco.is_active(0.0)
    assert coco.is_active(1.999)
    assert not coco.is_active(2.0)
    assert not coco.is_active(3.0)
    assert coco.rolled(0.5) == ContingentConversion(1.3, 1.5, -0.5)


def test_contingent_conversion_rejects_bad_trigger() -> None:
    with pytest.raises(ValidationError):
        ContingentConversion(0.0, 1.0)


def test_make_whole_on_the_table_nodes() -> None:
    got = TABLE.additional(0.0, np.array([50.0, 100.0, 200.0]))
    np.testing.assert_allclose(got, [0.4, 0.2, 0.0])
    np.testing.assert_allclose(TABLE.additional(2.0, np.array([50.0, 100.0])), [0.2, 0.1])


def test_make_whole_interpolates_in_price_and_time() -> None:
    np.testing.assert_allclose(TABLE.additional(0.0, np.array([75.0])), [0.3])
    np.testing.assert_allclose(TABLE.additional(1.0, np.array([50.0, 75.0])), [0.3, 0.225])


def test_make_whole_outside_the_table() -> None:
    """No shares outside the price range; the first/last row before/after the dates."""
    np.testing.assert_allclose(TABLE.additional(1.0, np.array([10.0, 49.9, 250.0])), 0.0)
    np.testing.assert_allclose(TABLE.additional(-1.0, np.array([50.0])), [0.4])
    np.testing.assert_allclose(TABLE.additional(5.0, np.array([50.0])), [0.2])


def test_make_whole_rolled_shifts_the_dates() -> None:
    rolled = TABLE.rolled(1.0)
    assert rolled.times == (-1.0, 1.0)
    np.testing.assert_allclose(rolled.additional(0.0, np.array([50.0])), [0.3])


@pytest.mark.parametrize(
    ("prices", "times", "shares"),
    [
        ((100.0, 50.0), (0.0,), ((0.1, 0.2),)),
        ((50.0, 100.0), (1.0, 0.0), ((0.1, 0.2), (0.1, 0.2))),
        ((50.0, 100.0), (0.0,), ((0.1,),)),
        ((50.0, 100.0), (0.0,), ((0.1, -0.2),)),
    ],
)
def test_make_whole_validation(
    prices: tuple[float, ...], times: tuple[float, ...], shares: tuple[tuple[float, ...], ...]
) -> None:
    with pytest.raises(ValidationError):
        MakeWholeTable(prices, times, shares)


# --------------------------------------------------------------------- bond terms


def test_bond_conversion_trigger_and_call_ratio() -> None:
    bond = replace(
        ex.CALLABLE, contingent_conversion=ContingentConversion(1.3, 2.0), make_whole=TABLE
    )
    assert bond.conversion_trigger(1.0) == pytest.approx(1.3 * bond.conversion_price)
    assert bond.conversion_trigger(2.5) == 0.0
    np.testing.assert_allclose(bond.call_conversion_ratio(0.0, np.array([100.0])), [1.2])
    no_call_mw = replace(bond, make_whole=replace(TABLE, on_call=False))
    np.testing.assert_allclose(no_call_mw.call_conversion_ratio(0.0, np.array([100.0])), [1.0])

    terms = build_contract_terms(bond, uniform_times(bond.maturity, 10))
    assert terms.conversion_trigger[0] == pytest.approx(130.0)
    assert terms.conversion_trigger[-1] == 0.0

    rolled = bond.rolled(1.0)
    assert rolled.contingent_conversion == ContingentConversion(1.3, 1.0, -1.0)
    assert rolled.make_whole is not None
    assert rolled.make_whole.times == (-1.0, 1.0)
    assert bond.with_european_conversion().contingent_conversion is None


# -------------------------------------------------------------------- policy


def _policy(v: float, s: float, **kw: float) -> tuple[float, int]:
    res = apply_exercise_policy(
        np.array([v]),
        np.array([v]),
        np.array([s]),
        conversion_ratio=1.0,
        conversion_cash=0.0,
        can_convert=True,
        call_price=kw.pop("call", float("nan")),
        call_trigger=0.0,
        put_price=float("nan"),
        call_treatment=CallTreatment.CASH,
        conversion_trigger=kw.pop("trigger", 0.0),
        call_conversion_ratio=np.array([kw.pop("call_ratio", 1.0)]),
    )
    return float(res.value[0]), int(res.region[0])


def test_conversion_blocked_below_the_trigger() -> None:
    assert _policy(100.0, 120.0, trigger=130.0) == (100.0, Region.HOLD)
    assert _policy(100.0, 135.0, trigger=130.0) == (135.0, Region.CONVERT)


def test_called_bond_converts_with_make_whole_shares_below_the_trigger() -> None:
    """A called bond is always convertible; the make-whole shares raise the payoff."""
    value, region = _policy(150.0, 105.0, call=100.0, trigger=130.0, call_ratio=1.2)
    assert value == pytest.approx(126.0)
    assert region == Region.FORCED_CONVERSION
    value, region = _policy(150.0, 80.0, call=100.0, trigger=130.0, call_ratio=1.2)
    assert value == pytest.approx(100.0)
    assert region == Region.CALL


# ------------------------------------------------------------------- library


def test_library_contingent_mode() -> None:
    amzn = load_terms("AMZN_0.75_2030")
    vd = date(2026, 12, 18)
    bond = amzn.to_bond(vd, conversion="contingent")
    assert bond.contingent_conversion is not None
    assert bond.conversion_trigger(0.0) == pytest.approx(1.5 * bond.conversion_price)
    free = bond.contingent_conversion.until
    assert bond.conversion_trigger(free + 1e-6) == 0.0
    assert amzn.to_bond(vd).contingent_conversion is None  # "anytime"
    assert amzn.contingent_conversion(date(2029, 10, 15)) is None
    assert load_terms("DG_0.70_2030").contingent_conversion(vd) is None


def test_library_make_whole_tables() -> None:
    vd = date(2026, 12, 18)
    mstr = load_terms("MSTR_0_2030").make_whole_table(vd)
    assert mstr is not None
    assert mstr.on_call
    # 0.8075 shares per 1,000 at the 321.05 column, i.e. 0.08075 per 100 of face
    np.testing.assert_allclose(mstr.additional(0.0, np.array([321.05])), [0.08075])
    amzn = load_terms("AMZN_0.75_2030").make_whole_table(vd, face=1000.0)
    assert amzn is not None
    assert not amzn.on_call
    np.testing.assert_allclose(amzn.additional(-1.0, np.array([262.48])), [0.8792])
    assert load_terms("DG_0.70_2030").make_whole_table(vd) is None


# -------------------------------------------------------------------- takeover


def test_fundamental_change_value() -> None:
    bond = replace(ex.ZERO_COUPON_AMERICAN, make_whole=TABLE)
    spots = np.array([40.0, 75.0, 100.0, 300.0])
    np.testing.assert_allclose(make_whole_shares(bond, 0.0, spots), [0.0, 0.3, 0.2, 0.0])
    got = fundamental_change_value(bond, 0.0, spots)
    np.testing.assert_allclose(got, [100.0, 100.0, 120.0, 300.0])
    plain = fundamental_change_value(ex.ZERO_COUPON_AMERICAN, 0.0, spots)
    np.testing.assert_allclose(plain, [100.0, 100.0, 100.0, 300.0])
