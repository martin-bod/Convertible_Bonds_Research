import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cbresearch.pricing.policy import CallTreatment, Region, apply_exercise_policy

NAN = float("nan")


def run(
    v: float,
    s: float,
    *,
    call: float = NAN,
    trig: float = 0.0,
    put: float = NAN,
    conv_ok: bool = True,
    cc: float = 0.0,
    c: float | None = None,
    treatment: CallTreatment = CallTreatment.CASH,
):  # type: ignore[no-untyped-def]
    res = apply_exercise_policy(
        np.array([v]),
        np.array([v if c is None else c]),
        np.array([s]),
        conversion_ratio=1.0,
        conversion_cash=cc,
        can_convert=conv_ok,
        call_price=call,
        call_trigger=trig,
        put_price=put,
        call_treatment=treatment,
    )
    return float(res.value[0]), float(res.cash[0]), int(res.region[0])


def test_hold() -> None:
    assert run(105.0, 90.0, c=60.0) == (105.0, 60.0, Region.HOLD)


def test_voluntary_conversion() -> None:
    assert run(105.0, 120.0, c=60.0) == (120.0, 0.0, Region.CONVERT)
    assert run(105.0, 120.0, c=60.0, cc=1.5) == (121.5, 1.5, Region.CONVERT)


def test_conversion_not_allowed() -> None:
    assert run(105.0, 120.0, c=60.0, conv_ok=False) == (105.0, 60.0, Region.HOLD)


def test_call_paid_in_cash() -> None:
    assert run(120.0, 100.0, call=112.0, c=70.0) == (112.0, 112.0, Region.CALL)


def test_original_tf_books_call_as_equity() -> None:
    """AFV (2003) eqs. 5.6-5.7: when V >= B_c the bond component is set to 0."""
    res = run(120.0, 100.0, call=112.0, c=70.0, treatment=CallTreatment.EQUITY)
    assert res == (112.0, 0.0, Region.CALL)


def test_forced_conversion() -> None:
    assert run(130.0, 120.0, call=112.0, c=70.0) == (120.0, 0.0, Region.FORCED_CONVERSION)


def test_no_call_when_hold_value_below_call_price() -> None:
    assert run(108.0, 100.0, call=112.0, c=70.0) == (108.0, 70.0, Region.HOLD)


def test_soft_call_trigger() -> None:
    assert run(120.0, 100.0, call=112.0, trig=130.0, c=70.0) == (120.0, 70.0, Region.HOLD)
    assert run(140.0, 135.0, call=112.0, trig=130.0, c=70.0)[2] == Region.FORCED_CONVERSION


def test_call_without_conversion_right_pays_cash() -> None:
    assert run(130.0, 120.0, call=112.0, conv_ok=False, c=70.0) == (112.0, 112.0, Region.CALL)


def test_put() -> None:
    assert run(100.0, 80.0, put=105.0, c=90.0) == (105.0, 105.0, Region.PUT)


@given(
    st.floats(1.0, 300.0),
    st.floats(1.0, 300.0),
    st.floats(50.0, 200.0),
    st.floats(50.0, 200.0),
    st.booleans(),
    st.booleans(),
)
def test_closed_form(
    v: float, s: float, kc: float, kp: float, has_call: bool, has_put: bool
) -> None:
    call = kc if has_call else NAN
    put = kp if has_put else NAN
    value, _, _ = run(v, s, call=call, put=put)
    capped = min(v, max(kc, s)) if has_call else v
    expected = max(s, kp if has_put else -np.inf, capped)
    assert value == pytest.approx(expected, rel=1e-15)
