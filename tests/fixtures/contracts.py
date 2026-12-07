"""Canonical contracts and markets shared by unit, integration and regression tests.

Every contract has face 100, maturity 5 years and κ = 1 (conversion price 100),
so that parity equals the share price. Coupon dates (semi-annual) fall on
multiples of 0.5, so they coincide with lattice nodes whenever N is a multiple
of 10.
"""

from cbresearch.instruments import (
    CallSchedule,
    ConversionWindow,
    ConvertibleBond,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
)
from cbresearch.market import MarketData

T = 5.0
FACE = 100.0
KAPPA = 1.0
COUPONS = CouponSchedule.regular(T, annual_rate=0.04, frequency=2, face=FACE)
EUROPEAN = ConversionWindow(T, T)

ZERO_COUPON_EUROPEAN = ConvertibleBond(T, KAPPA, FACE, conversion=EUROPEAN)
COUPON_EUROPEAN = ConvertibleBond(T, KAPPA, FACE, coupons=COUPONS, conversion=EUROPEAN)
ZERO_COUPON_AMERICAN = ConvertibleBond(T, KAPPA, FACE)
AMERICAN_NO_CALL = ConvertibleBond(T, KAPPA, FACE, coupons=COUPONS)
CALLABLE = ConvertibleBond(
    T,
    KAPPA,
    FACE,
    coupons=COUPONS,
    calls=CallSchedule((ExercisePeriod(2.0, T, 110.0),)),
)
CALLABLE_PUTABLE = ConvertibleBond(
    T,
    KAPPA,
    FACE,
    coupons=COUPONS,
    calls=CallSchedule((ExercisePeriod(2.0, T, 110.0),)),
    puts=PutSchedule((ExercisePeriod(3.0, 3.0, 105.0),)),
)

ALL_CONTRACTS = {
    "zero_coupon_european": ZERO_COUPON_EUROPEAN,
    "coupon_european": COUPON_EUROPEAN,
    "zero_coupon_american": ZERO_COUPON_AMERICAN,
    "american_no_call": AMERICAN_NO_CALL,
    "callable": CALLABLE,
    "callable_putable": CALLABLE_PUTABLE,
}

MARKET = MarketData(spot=100.0, volatility=0.25, rate=0.04, dividend_yield=0.02, credit_spread=0.03)
MARKET_NO_CREDIT = MarketData(spot=100.0, volatility=0.25, rate=0.04, dividend_yield=0.0)
