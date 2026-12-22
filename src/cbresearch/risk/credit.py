r"""Credit part of the Delta: how much more share to short because of the default risk.

In the hedge model (AFV 2003) the default intensity rises as the share falls,

.. math:: p(S) = p_0 \left(\frac{S}{S_{ref}}\right)^{α}, \qquad α < 0,

so the bond floor is not fixed: it sinks with the share. Seen from the holder, the
convertible is then the share plus a **short put whose strike slides down** with the
spot, and its Delta is higher than with a credit that ignores the share (the
Tsiveriotis–Fernandes split, or a constant hazard). The hedger shorts more shares,
and the extra shares hedge the credit as well as the equity.

:func:`credit_delta` measures that split on one spatial grid (the three solutions
share the nodes, so the differences carry no grid noise):

=================== ============================================================
``delta_tf``        Tsiveriotis–Fernandes: the spread discounts the cash flows,
                    with no link to the share
``delta_flat``      hedge model with a constant hazard (``α = 0``), same ``p0``,
                    jump ``η`` and recovery
``delta``           hedge model with the given ``α``
``alpha_slope``     ``∂Δ/∂α``, a central bump of ``α`` on the same grid
=================== ============================================================

``delta − delta_flat`` is the part due to ``α`` (the sliding put), and
``delta − delta_tf`` the whole difference with the TF hedge. All Deltas are
``∂V/∂S`` of one bond, that is shares per bond.
"""

from dataclasses import dataclass, replace

from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.credit.default_model import HazardModel
from cbresearch.pricing.credit.hazard_pde import HazardPDEPricer
from cbresearch.pricing.finite_difference.grid import LogSpaceGrid
from cbresearch.pricing.tsiveriotis_fernandes.tf_pde import TFPDEPricer


@dataclass(frozen=True, slots=True)
class CreditDelta:
    """Delta split into its equity and credit parts (:func:`credit_delta`)."""

    alpha: float
    """``α`` of the hedge model."""
    conversion_ratio: float
    """Shares received on conversion, to read the Deltas as a fraction of them."""
    price_tf: float
    price_flat: float
    price: float
    delta_tf: float
    """Tsiveriotis–Fernandes Delta, per unit of share price."""
    delta_flat: float
    """Hedge model Delta with ``α = 0`` (same ``p0``)."""
    delta: float
    """Hedge model Delta with ``α``."""
    alpha_slope: float
    """``∂Δ/∂α``: Delta change per unit of ``α`` (negative: a lower ``α`` raises Δ)."""

    @property
    def alpha_part(self) -> float:
        """``Δ(α) − Δ(α = 0)``: the extra shares due to the spread rising as the share falls."""
        return self.delta - self.delta_flat

    @property
    def versus_tf(self) -> float:
        """``Δ(α) − Δ_TF``: difference with the Tsiveriotis–Fernandes hedge."""
        return self.delta - self.delta_tf

    def ratio(self, delta: float) -> float:
        """Return a Delta as a fraction of the conversion ratio (the hedge ratio)."""
        return delta / self.conversion_ratio

    def rows(self) -> list[tuple[str, str]]:
        """Rows for display: Deltas in shares per bond and as hedge ratios."""

        def show(d: float) -> str:
            return f"{d:.4f} ({self.ratio(d):.1%})"

        return [
            ("Hazard exponent α", f"{self.alpha:+.2f}"),
            ("Delta TF (credit not linked to the share)", show(self.delta_tf)),
            ("Delta hedge model, α = 0", show(self.delta_flat)),
            (f"Delta hedge model, α = {self.alpha:+.2f}", show(self.delta)),
            ("Credit part from α (sliding put)", show(self.alpha_part)),
            ("Difference with the TF Delta", show(self.versus_tf)),
            ("∂Δ/∂α, per −0.5 of α", show(-0.5 * self.alpha_slope)),
            (
                "Price: TF / α = 0 / α",
                f"{self.price_tf:.3f} / {self.price_flat:.3f} / {self.price:.3f}",
            ),
        ]


def _grid_delta(value: FloatArray, grid: LogSpaceGrid, spot: float) -> float:
    """``∂V/∂S = V_x / S`` at the spot node (central difference in ``x = ln S``)."""
    j, x = grid.spot_index, grid.x
    return float((value[j + 1] - value[j - 1]) / (x[j + 1] - x[j - 1]) / spot)


def credit_delta(
    bond: ConvertibleBond,
    market: MarketData,
    model: HazardModel,
    *,
    n_space: int = 800,
    n_time: int = 500,
    alpha_bump: float = 0.1,
    tf_pricer: TFPDEPricer | None = None,
) -> CreditDelta:
    """Split the Delta of ``bond`` into its Tsiveriotis–Fernandes, constant-hazard and α parts.

    ``model`` is the hedge model (jump ``η``, recovery, ``α``, ``p0`` given or implied
    from the spread); its ``α = 0`` twin keeps the same ``p0``. ``tf_pricer`` sets the
    TF treatment (default: :class:`TFPDEPricer` with ``n_space`` and ``n_time``).
    """
    require_positive("alpha_bump", alpha_bump)
    tf = tf_pricer or TFPDEPricer(n_space, n_time)
    hazard = HazardPDEPricer(n_space, n_time, model=model)
    grid = hazard.build_grid(bond, market)
    spot = market.spot

    def solve(alpha: float) -> tuple[float, float]:
        pricer = replace(hazard, model=replace(model, alpha=alpha))
        sol = pricer.solve(bond, market, grid)
        return sol.price, _grid_delta(sol.value, grid, spot)

    tf_sol = tf.solve(bond, market, grid)
    price_flat, delta_flat = solve(0.0)
    price, delta = solve(model.alpha)
    _, up = solve(model.alpha + alpha_bump)
    _, dn = solve(model.alpha - alpha_bump)
    return CreditDelta(
        alpha=model.alpha,
        conversion_ratio=bond.conversion_ratio,
        price_tf=float(tf_sol.price),
        price_flat=price_flat,
        price=price,
        delta_tf=_grid_delta(tf_sol.value, grid, spot),
        delta_flat=delta_flat,
        delta=delta,
        alpha_slope=(up - dn) / (2.0 * alpha_bump),
    )


__all__ = ["CreditDelta", "credit_delta"]
