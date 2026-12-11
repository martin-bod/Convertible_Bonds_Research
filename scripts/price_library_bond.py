"""Price a bond of ``library/terms`` with today's market data (Yahoo Finance + FRED).

    python scripts/price_library_bond.py AMZN_0.75_2030
    python scripts/price_library_bond.py AMZN_0.75_2030 \
        --snapshot data/market/AMZN_0.75_2030_2026-12-11.json

Without ``--snapshot`` the market data is downloaded and saved in ``data/market``.
Prices are per 100 of nominal.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from cbresearch.instruments.library import load_terms
from cbresearch.market.yahoo import MarketSnapshot, fetch_snapshot, snapshot_path
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer
from cbresearch.risk.greeks import pde_greeks

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data" / "market"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bond_id")
    parser.add_argument("--snapshot", type=Path, help="reuse a saved market snapshot")
    parser.add_argument("--spread", type=float, help="credit spread override (decimal)")
    parser.add_argument(
        "--free-period", action="store_true", help="convert only after the CoCo period"
    )
    args = parser.parse_args()

    terms = load_terms(args.bond_id)
    if args.snapshot:
        snap = MarketSnapshot.load(args.snapshot)
    else:
        snap = fetch_snapshot(
            terms.ticker,
            terms.maturity_date,
            rating=terms.raw.get("credit_rating"),
            credit_spread=args.spread,
            currency=terms.currency,
        )
        saved = snap.save(snapshot_path(terms.id, snap.as_of, MARKET))
        print(f"snapshot saved: {saved.relative_to(ROOT)}")

    mode = "free_period" if args.free_period else "anytime"
    bond = terms.to_bond(date.fromisoformat(snap.as_of), conversion=mode)
    kc = terms.conversion_price

    print(f"\n{terms.name}  —  {snap.as_of}")
    parity = bond.parity(snap.spot)
    print(f"  spot {snap.spot:.2f}   conversion price {kc:.2f}   parity {parity:.3f}")
    print(f"  T = {bond.maturity:.3f} y   r = {snap.rate:.4%}   q = {snap.dividend_yield:.4%}")
    print(f"  credit spread {snap.credit_spread:.4%}  ({snap.credit_source})")
    print(f"  options {snap.option_expiry}: {len(snap.options)} usable calls")
    vols = {
        "implied @ conversion price": snap.volatility("conversion", kc),
        "implied ATM": snap.volatility("atm", kc),
        "historical 1y": snap.historical_vol,
    }
    for label, v in vols.items():
        print(f"  vol {label:<27} {v:.2%}")

    print("\n  price (per 100)        TF PDE    hedge η=0  hedge η=1")
    tf = TFPDEPricer()
    partial = HazardPDEPricer(model=HazardModel(eta=0.0))
    total = HazardPDEPricer(model=HazardModel(eta=1.0))
    for label, v in vols.items():
        market = snap.to_market_data(kc, v)
        row = [p.price(bond, market).price for p in (tf, partial, total)]
        print(f"  {label:<22}" + "".join(f"{x:>11.3f}" for x in row))

    market = snap.to_market_data(kc, "conversion")
    g = pde_greeks(bond, market, tf)
    print("\n  TF Greeks (implied vol @ conversion price)")
    for name in ("delta", "gamma", "vega", "theta", "rho", "credit_rho"):
        print(f"    {name:<11}{getattr(g, name):>12.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
