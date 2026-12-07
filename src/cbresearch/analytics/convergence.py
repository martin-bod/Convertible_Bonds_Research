r"""Convergence studies: observed order and Richardson extrapolation.

For a scheme with error ``e(h) ≈ c·h^p``, refining the resolution ``N`` (``h ∝ 1/N``)
by a factor ``ρ`` between successive runs gives:

* with a known reference value ``V*``: ``p ≈ log(|e_{k−1}| / |e_k|) / log ρ``;
* without one, from three successive values:
  ``p ≈ log(|V_{k−1} − V_{k−2}| / |V_k − V_{k−1}|) / log ρ``;
* Richardson extrapolation: ``V* ≈ V_k + (V_k − V_{k−1}) / (ρ^p − 1)``.

Observed orders are only meaningful when the convergence is monotone; erratic
sequences (e.g. TF trees on callable bonds) give noisy orders, which is itself
diagnostic.
"""

import itertools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cbresearch.core.exceptions import ValidationError


@dataclass(frozen=True, slots=True)
class ConvergenceRow:
    """One resolution of a convergence study."""

    resolution: int
    value: float
    seconds: float
    difference: float | None
    """``V_k − V_{k−1}`` (``None`` for the first row)."""
    error: float | None
    """``V_k − V*`` when a reference is known."""
    order: float | None
    """Observed order (from errors if a reference is known, else from differences)."""


@dataclass(frozen=True, slots=True)
class ConvergenceStudy:
    """Result of :func:`run_convergence`."""

    label: str
    rows: tuple[ConvergenceRow, ...]
    reference: float | None
    refinement: float

    @property
    def values(self) -> list[float]:
        """Computed values, coarsest first."""
        return [r.value for r in self.rows]

    @property
    def last_order(self) -> float | None:
        """Observed order on the finest resolutions."""
        return self.rows[-1].order

    def extrapolated(self, order: float | None = None) -> float:
        """Richardson extrapolation from the two finest values.

        Uses ``order`` if given, else the last observed order.
        """
        p = order if order is not None else self.last_order
        if p is None or p <= 0.0 or len(self.rows) < 2:
            raise ValidationError("Richardson extrapolation needs two values and an order > 0")
        coarse, fine = self.rows[-2].value, self.rows[-1].value
        return richardson(coarse, fine, p, self.refinement)

    def to_markdown(self, digits: int = 6) -> str:
        """Markdown table of the study."""
        has_ref = self.reference is not None
        head = (
            "| N | value | difference |" + (" error |" if has_ref else "") + " order | time (s) |"
        )
        sep = "|---:|---:|---:|" + ("---:|" if has_ref else "") + "---:|---:|"
        lines = [head, sep]

        def fmt(x: float | None, d: int = digits) -> str:
            return "" if x is None else f"{x:.{d}f}"

        def sci(x: float | None) -> str:
            return "" if x is None else f"{x:+.2e}"

        for r in self.rows:
            cells = [str(r.resolution), fmt(r.value), sci(r.difference)]
            if has_ref:
                cells.append(sci(r.error))
            cells += [fmt(r.order, 2), f"{r.seconds:.3f}"]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)


def richardson(coarse: float, fine: float, order: float, refinement: float = 2.0) -> float:
    """Richardson extrapolation ``fine + (fine − coarse)/(ρ^p − 1)``."""
    return float(fine + (fine - coarse) / (refinement**order - 1.0))


def _log_ratio(a: float, b: float, refinement: float) -> float | None:
    if a == 0.0 or b == 0.0:
        return None
    return math.log(abs(a) / abs(b)) / math.log(refinement)


def run_convergence(
    price: Callable[[int], float],
    resolutions: Sequence[int],
    *,
    reference: float | None = None,
    label: str = "",
) -> ConvergenceStudy:
    """Evaluate ``price(N)`` for each resolution and compute observed orders.

    ``resolutions`` must grow geometrically with a constant ratio (e.g. doubling).
    """
    if len(resolutions) < 2:
        raise ValidationError("at least two resolutions are needed")
    ratios = [b / a for a, b in itertools.pairwise(resolutions)]
    rho = ratios[0]
    if rho <= 1.0 or any(abs(x - rho) > 1e-9 * rho for x in ratios):
        raise ValidationError("resolutions must grow with a constant ratio > 1")

    rows: list[ConvergenceRow] = []
    for k, n in enumerate(resolutions):
        t0 = time.perf_counter()
        v = float(price(n))
        dt = time.perf_counter() - t0
        diff = None if k == 0 else v - rows[-1].value
        err = None if reference is None else v - reference
        order: float | None = None
        if reference is not None and k >= 1:
            prev_err = rows[-1].error
            assert prev_err is not None
            assert err is not None
            order = _log_ratio(prev_err, err, rho)
        elif reference is None and k >= 2:
            prev_diff = rows[-1].difference
            assert prev_diff is not None
            assert diff is not None
            order = _log_ratio(prev_diff, diff, rho)
        rows.append(ConvergenceRow(n, v, dt, diff, err, order))
    return ConvergenceStudy(label, tuple(rows), reference, rho)
