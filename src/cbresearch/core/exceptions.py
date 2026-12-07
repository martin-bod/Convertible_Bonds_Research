"""Exception hierarchy of the library."""


class CBResearchError(Exception):
    """Base class of every error raised by cbresearch."""


class ValidationError(CBResearchError, ValueError):
    """An input (contract, market data or numerical setting) is invalid."""


class ArbitrageError(CBResearchError):
    """A numerical scheme would use invalid risk-neutral probabilities.

    Raised for instance when a CRR step violates ``d < exp((r - q) Δt) < u``, which
    happens when the time step is too coarse for the given drift and volatility.
    """


class ConvergenceError(CBResearchError):
    """An iterative algorithm (root finder, penalty iteration) did not converge."""
