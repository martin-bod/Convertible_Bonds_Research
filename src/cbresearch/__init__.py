"""cbresearch — quantitative research library for convertible bond pricing.

Version 1 covers classical models: bond floor, Black–Scholes approximation,
CRR and trinomial trees, the Tsiveriotis–Fernandes (TF) binomial model,
the TF PDE solved by Crank–Nicolson, and the classical Greeks.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cbresearch")
except PackageNotFoundError:  # pragma: no cover - only when not installed
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
