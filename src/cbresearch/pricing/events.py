r"""Value of a convertible on a make-whole fundamental change (takeover scenario).

On a fundamental change (cash takeover, delisting) the holder chooses between

* the **fundamental change put**: ``put price · face + accrued interest``;
* **conversion** with the make-whole shares: ``(κ + MW(t, S)) · S`` (plus the
  accrued interest when it is paid on conversion),

so the bond is worth, just after the announcement at share price ``S``,

.. math::

    V_{fc}(t, S) = \max\big(P_{fc} + AI(t),\; (\kappa + MW(t, S))\,S + c_{conv}\big).

``MW`` is read in the bond's :class:`~cbresearch.instruments.clauses.MakeWholeTable`
(0 without one). The scenario ignores the deal mechanics (stock-for-stock
consideration, the conversion period after the effective date) and the option value
left in the bond: on a cash takeover the share is fixed at the deal price and the
holder exercises at once.
"""

import numpy as np

from cbresearch.core.types import FloatArray
from cbresearch.instruments.convertible import ConvertibleBond


def make_whole_shares(bond: ConvertibleBond, t: float, spots: FloatArray | float) -> FloatArray:
    """Make-whole shares per bond at ``t`` for each share price (0 without a table)."""
    s = np.atleast_1d(np.asarray(spots, dtype=np.float64))
    if bond.make_whole is None:
        return np.zeros(s.shape)
    return bond.make_whole.additional(t, s)


def fundamental_change_value(
    bond: ConvertibleBond,
    t: float,
    spots: FloatArray | float,
    *,
    put_price: float = 1.0,
) -> FloatArray:
    """Dirty value of the bond on a fundamental change at ``t`` (see the module docstring).

    ``put_price`` is the fundamental change put as a fraction of ``face`` (par by
    default); the accrued interest is added to it.
    """
    s = np.atleast_1d(np.asarray(spots, dtype=np.float64))
    accrued = bond.accrued_interest(t)
    cash_conv = accrued if bond.accrued_on_conversion else 0.0
    convert = (bond.conversion_ratio + make_whole_shares(bond, t, s)) * s + cash_conv
    out: FloatArray = np.maximum(put_price * bond.face + accrued, convert)
    return out


__all__ = ["fundamental_change_value", "make_whole_shares"]
