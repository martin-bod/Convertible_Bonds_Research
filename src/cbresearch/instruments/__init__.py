"""Contract definitions."""

from cbresearch.instruments.clauses import ContingentConversion, MakeWholeTable
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.instruments.schedule import (
    CallSchedule,
    ConversionWindow,
    CouponPeriod,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
    year_fraction,
)

__all__ = [
    "CallSchedule",
    "ContingentConversion",
    "ConversionWindow",
    "ConvertibleBond",
    "CouponPeriod",
    "CouponSchedule",
    "ExercisePeriod",
    "MakeWholeTable",
    "PutSchedule",
    "year_fraction",
]
