"""Put the FRED credit spread curve of their date into saved market snapshots.

    python scripts/refresh_credit_curves.py            # every snapshot of data/market
    python scripts/refresh_credit_curves.py --dry-run  # show the changes, write nothing
    python scripts/refresh_credit_curves.py data/market/AMZN_0.75_2030_2026-12-21.json

Each snapshot gets the curve of its rating bucket on its date (the bucket's ICE BofA
option-adjusted spread, shaped by the six maturity indices; see
``cbresearch.market.yahoo.credit_term_structure``). ``credit_spread`` becomes its
zero spread at the bond maturity. Snapshots with a typed spread (no rating) and
snapshots whose data cannot be downloaded are left unchanged.
"""

import argparse
import sys
import time
from pathlib import Path

from refresh_rate_curves import MARKET, bond_id_of

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.library import load_terms
from cbresearch.market.yahoo import MarketSnapshot

PAUSE = 1.0
"""Seconds between snapshots (eight FRED requests each)."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path, help="snapshots (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="write nothing")
    args = parser.parse_args()

    paths = args.paths or sorted(MARKET.glob("*.json"))
    failed = 0
    for i, path in enumerate(paths):
        if i:
            time.sleep(PAUSE)
        snap = MarketSnapshot.load(path)
        try:
            terms = load_terms(bond_id_of(path))
            new = snap.with_credit_curve(terms.maturity_date)
        except (OSError, ValidationError) as exc:
            print(f"{path.name}: unchanged ({exc})")
            failed += 1
            continue
        points = ", ".join(f"{t:g}y {s:.2%}" for t, s in new.credit_curve)
        print(
            f"{path.name}: spread {snap.credit_spread:.4%} -> {new.credit_spread:.4%}"
            f"  [{points}]" + ("" if args.dry_run else "  saved")
        )
        if not args.dry_run:
            new.save(path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
