"""Spatial grid in ``x = ln S`` for finite-difference pricers."""

import math
from dataclasses import dataclass

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_int_at_least, require_positive


@dataclass(frozen=True, slots=True)
class LogSpaceGrid:
    """Uniform grid in ``x = ln S`` with ``S_0`` exactly on node ``spot_index``."""

    x: FloatArray
    spot_index: int

    @property
    def dx(self) -> float:
        """Grid spacing ``Δx``."""
        return float(self.x[1] - self.x[0])

    @property
    def spots(self) -> FloatArray:
        """Share prices ``e^{x_j}``."""
        return np.exp(self.x)

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.x)

    @classmethod
    def build(
        cls,
        spot: float,
        n_nodes: int,
        x_min: float,
        x_max: float,
    ) -> "LogSpaceGrid":
        """Build a grid of about ``n_nodes`` nodes over ``[x_min, x_max]`` through ``ln spot``.

        The spacing is ``(x_max − x_min)/(n_nodes − 1)``, and the grid is shifted so
        that ``ln spot`` is a node.
        """
        require_positive("spot", spot)
        require_int_at_least("n_nodes", n_nodes, 5)
        x0 = math.log(spot)
        if not x_min < x0 < x_max:
            raise ValidationError("ln(spot) must lie strictly inside [x_min, x_max]")
        dx = (x_max - x_min) / (n_nodes - 1)
        n_below = math.ceil((x0 - x_min) / dx - 1e-12)
        n_above = math.ceil((x_max - x0) / dx - 1e-12)
        j = np.arange(-n_below, n_above + 1, dtype=np.float64)
        return cls(x0 + j * dx, n_below)
