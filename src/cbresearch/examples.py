"""Canonical contracts, markets and the published AFV (2003) benchmark.

Shared by the tests, the convergence report and the notebooks so that every
number in the project refers to the same, documented inputs.

Canonical contracts
    Face 100, maturity 5 years, κ = 1 (conversion price 100, so parity equals the
    share price), 4% semi-annual coupons on multiples of 0.5 (they fall on lattice
    nodes whenever N is a multiple of 10).

AFV benchmark
    Ayache, Forsyth and Vetzal (2003), "The Valuation of Convertible Bonds With
    Credit Risk", Journal of Derivatives (preprint of April 22, 2003), Table 1.
    The hazard rate p = 2% with zero recovery gives the TF credit spread
    s = p(1 − R) = 2% (their section 5.1). No dividend is mentioned, so q = 0.
    Reference values at S = 100, t = 0 are transcribed from their Tables 2–4
    (keys are numbers of timesteps = nodes).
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

# ------------------------------------------------------------------ canonical set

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

# ------------------------------------------------------------- AFV (2003) benchmark

AFV_BOND = ConvertibleBond(
    maturity=5.0,
    conversion_ratio=1.0,
    face=100.0,
    coupons=CouponSchedule.regular(5.0, 0.08, 2, 100.0),  # 4.0 at 0.5, 1.0, ..., 5.0
    calls=CallSchedule((ExercisePeriod(2.0, 5.0, 110.0),)),  # clean call 110 in years 2-5
    puts=PutSchedule((ExercisePeriod(3.0, 3.0, 105.0),)),  # clean put 105 at 3 years
)
AFV_MARKET_TF = MarketData(
    spot=100.0, volatility=0.20, rate=0.05, dividend_yield=0.0, credit_spread=0.02
)
AFV_MARKET_NO_DEFAULT = MarketData(spot=100.0, volatility=0.20, rate=0.05, dividend_yield=0.0)

#: Table 3: hazard rate p = 0 (identical for the TF and hedge models).
AFV_NO_DEFAULT = {200: 125.9500, 400: 125.9523, 800: 125.9528, 1600: 125.9529, 3200: 125.9529}
#: Table 4, TF model with partially implicit constraints (= Table 2, TF column).
AFV_TF_IMPLICIT = {
    200: 124.00249,
    400: 123.99160,
    800: 123.98210,
    1600: 123.97538,
    3200: 123.97141,
    6400: 123.97050,
}
#: Table 4, TF model with explicit application of the constraints.
AFV_TF_EXPLICIT = {
    200: 124.09519,
    400: 124.05384,
    800: 124.02508,
    1600: 124.00798,
    3200: 123.99433,
    6400: 123.98531,
}
#: Table 2, hedge model (Poisson default, p = 0.02, R = 0), partial default η = 0.
AFV_HEDGE_PARTIAL = {
    200: 124.9158,
    400: 124.9175,
    800: 124.9178,
    1600: 124.9178,
    3200: 124.9178,
}
#: Table 2, hedge model (Poisson default, p = 0.02, R = 0), total default η = 1.
AFV_HEDGE_TOTAL = {
    200: 122.7341,
    400: 122.7333,
    800: 122.7325,
    1600: 122.7319,
    3200: 122.7316,
}
