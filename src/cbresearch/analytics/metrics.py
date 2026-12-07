"""Standard convertible bond market metrics."""

from cbresearch.instruments.convertible import ConvertibleBond


def parity(bond: ConvertibleBond, spot: float) -> float:
    """Conversion value ``κS``."""
    return bond.conversion_ratio * spot


def conversion_premium(price: float, bond: ConvertibleBond, spot: float) -> float:
    """Premium of the price over parity: ``price / (κS) − 1``."""
    return price / parity(bond, spot) - 1.0


def investment_premium(price: float, floor: float) -> float:
    """Premium of the price over the bond floor: ``price / B − 1``."""
    return price / floor - 1.0


def breakeven_spot(bond: ConvertibleBond, price: float) -> float:
    """Share price at which parity equals the bond price: ``price / κ``."""
    return price / bond.conversion_ratio
