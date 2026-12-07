"""Benchmark of Ayache, Forsyth and Vetzal (2003), "The Valuation of Convertible Bonds
With Credit Risk", Journal of Derivatives (preprint of April 22, 2003).

Contract and market from their Table 1. The hazard rate p = 2% with zero recovery
gives the TF credit spread s = p(1 − R) = 2% (their section 5.1). No dividend is
mentioned, so q = 0. Reference values at S = 100, t = 0, transcribed from their
Tables 2, 3 and 4 (nodes = timesteps).
"""

from cbresearch.instruments import (
    CallSchedule,
    ConvertibleBond,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
)
from cbresearch.market import MarketData

BOND = ConvertibleBond(
    maturity=5.0,
    conversion_ratio=1.0,
    face=100.0,
    coupons=CouponSchedule.regular(5.0, 0.08, 2, 100.0),  # 4.0 at 0.5, 1.0, ..., 5.0
    calls=CallSchedule((ExercisePeriod(2.0, 5.0, 110.0),)),  # clean call 110 in years 2-5
    puts=PutSchedule((ExercisePeriod(3.0, 3.0, 105.0),)),  # clean put 105 at 3 years
)
MARKET_TF = MarketData(
    spot=100.0, volatility=0.20, rate=0.05, dividend_yield=0.0, credit_spread=0.02
)
MARKET_NO_DEFAULT = MarketData(spot=100.0, volatility=0.20, rate=0.05, dividend_yield=0.0)

#: Table 3: hazard rate p = 0 (identical for the TF and hedge models).
NO_DEFAULT = {200: 125.9500, 400: 125.9523, 800: 125.9528, 1600: 125.9529, 3200: 125.9529}
#: Table 4, TF model with partially implicit constraints (= Table 2, TF column).
TF_IMPLICIT = {
    200: 124.00249,
    400: 123.99160,
    800: 123.98210,
    1600: 123.97538,
    3200: 123.97141,
    6400: 123.97050,
}
#: Table 4, TF model with explicit application of the constraints.
TF_EXPLICIT = {
    200: 124.09519,
    400: 124.05384,
    800: 124.02508,
    1600: 124.00798,
    3200: 123.99433,
    6400: 123.98531,
}
