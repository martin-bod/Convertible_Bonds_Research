"""Put the official risk-free curve of their date into saved market snapshots.

    python scripts/refresh_rate_curves.py            # every snapshot of data/market
    python scripts/refresh_rate_curves.py --dry-run  # show the changes, write nothing
    python scripts/refresh_rate_curves.py data/market/AMZN_0.75_2030_2026-12-11.json

USD snapshots get the US Treasury par yield curve of their date (bootstrapped), EUR
snapshots the ECB AAA Svensson curve. ``rate`` becomes the zero rate at the bond
maturity. A snapshot whose curve cannot be downloaded is left unchanged.
"""

import argparse
import sys
from pathlib import Path

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.library import available_terms, load_terms
from cbresearch.market.yahoo import MarketSnapshot

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data" / "market"


def bond_id_of(path: Path) -> str:
    """Bond id of ``<bond_id>_<YYYY-MM-DD>.json``."""
    stem = path.stem
    candidates = [b for b in available_terms() if stem.startswith(f"{b}_")]
    if not candidates:
        raise ValidationError(f"no term sheet matches {path.name}")
    return max(candidates, key=len)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path, help="snapshots (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="write nothing")
    args = parser.parse_args()

    paths = args.paths or sorted(MARKET.glob("*.json"))
    failed = 0
    for path in paths:
        snap = MarketSnapshot.load(path)
        try:
            terms = load_terms(bond_id_of(path))
            new = snap.with_official_curve(terms.maturity_date)
        except (OSError, ValidationError) as exc:
            print(f"{path.name}: unchanged ({exc})")
            failed += 1
            continue
        print(
            f"{path.name}: rate {snap.rate:.4%} -> {new.rate:.4%}  [{new.rate_source}]"
            + ("" if args.dry_run else "  saved")
        )
        if not args.dry_run:
            new.save(path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
