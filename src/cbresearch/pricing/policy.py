r"""Exercise policy shared by every lattice and PDE pricer.

At a node where the holding (continuation) value ``V_h`` and its TF cash part
``C_h`` are known, the contract rights are applied in this order:

1. **Issuer call** (if callable and, for a soft call, ``S >= trigger``). The issuer
   minimises the bond value; once called, the holder receives the better of the
   dirty call price ``K_c`` and conversion. The issuer therefore calls iff
   ``V_h > max(K_c, conversion value)``. The result is a *call* (cash ``K_c``) or a
   *forced conversion*.
2. **Holder put**: if the dirty put price ``K_p`` exceeds the value, the holder puts.
3. **Holder conversion**: if the conversion value exceeds the value, the holder
   converts.

In closed form:

.. math:: V = \max\big(V_{conv},\; K_p,\; \min(V_h, \max(K_c, V_{conv}))\big)

Conversion value
    ``V_conv = κS + c_conv``, where ``c_conv`` is the accrued interest paid on
    conversion (0 under the default convention that it is forfeited).

TF cash component
    Hold: ``C = C_h``. Call or put: the payment is cash, ``C = V``. Conversion
    (voluntary or forced): only ``c_conv`` is cash, ``C = c_conv``.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from cbresearch.core.types import FloatArray, IntArray


class Region(IntEnum):
    """Which right determines the value at a node."""

    HOLD = 0
    CONVERT = 1
    CALL = 2
    FORCED_CONVERSION = 3
    PUT = 4


@dataclass(frozen=True, slots=True)
class PolicyResult:
    """Values after exercise, with the region of each node."""

    value: FloatArray
    cash: FloatArray
    region: IntArray


def apply_exercise_policy(
    hold_value: FloatArray,
    hold_cash: FloatArray,
    spot: FloatArray,
    *,
    conversion_ratio: float,
    conversion_cash: float,
    can_convert: bool,
    call_price: float,
    call_trigger: float,
    put_price: float,
) -> PolicyResult:
    """Apply call, put and conversion rights at one time level.

    Parameters
    ----------
    hold_value, hold_cash
        Continuation value ``V_h`` and its TF cash part ``C_h`` (pass ``V_h`` for
        single-factor models; the returned cash is then meaningless).
    spot
        Share prices at the nodes.
    conversion_ratio
        ``κ``.
    conversion_cash
        Cash ``c_conv`` paid together with the shares on conversion.
    can_convert
        Whether conversion is allowed at this time.
    call_price, put_price
        Dirty exercise prices, ``NaN`` when the right is not available.
    call_trigger
        Soft-call trigger level on ``S`` (0 for a hard call).
    """
    value = hold_value.copy()
    cash = hold_cash.copy()
    region = np.full(value.shape, Region.HOLD, dtype=np.int64)
    conv = conversion_ratio * spot + conversion_cash

    if np.isfinite(call_price):
        callable_nodes = spot >= call_trigger
        if can_convert:
            payoff_on_call = np.maximum(call_price, conv)
        else:
            payoff_on_call = np.full_like(conv, call_price)
        called = callable_nodes & (value > payoff_on_call)
        forced = called & can_convert & (conv >= call_price)
        cash_call = called & ~forced
        value = np.where(called, payoff_on_call, value)
        cash = np.where(cash_call, call_price, np.where(forced, conversion_cash, cash))
        region[cash_call] = Region.CALL
        region[forced] = Region.FORCED_CONVERSION

    if np.isfinite(put_price):
        put = put_price > value
        value = np.where(put, put_price, value)
        cash = np.where(put, put_price, cash)
        region[put] = Region.PUT

    if can_convert:
        convert = conv > value
        value = np.where(convert, conv, value)
        cash = np.where(convert, conversion_cash, cash)
        region[convert] = Region.CONVERT

    return PolicyResult(value, cash, region)
