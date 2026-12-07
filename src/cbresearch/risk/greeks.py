"""Greeks container and unit conventions.

All Greeks refer to the **dirty price of one bond**:

=============  ==========================================  =====================
Greek          Definition                                  Unit
=============  ==========================================  =====================
``delta``      ∂V/∂S                                       per unit of share price
``gamma``      ∂²V/∂S²                                     per unit of share price²
``vega``       ∂V/∂σ · 0.01                                per 1 volatility point
``theta``      ∂V/∂t · 1/365 (calendar time passing)       per calendar day
``rho``        ∂V/∂r · 1e-4 (r_c held fixed)               per 1 basis point
``credit_rho`` ∂V/∂r_c · 1e-4                              per 1 basis point
=============  ==========================================  =====================
"""

from dataclasses import dataclass

VOL_POINT = 0.01
BASIS_POINT = 1e-4
CALENDAR_DAY = 1.0 / 365.0


@dataclass(frozen=True, slots=True)
class Greeks:
    """Sensitivities of a convertible bond price (units in the module docstring)."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    credit_rho: float
