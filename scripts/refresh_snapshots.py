"""Download today's market snapshot of every bond of the library.

    python scripts/refresh_snapshots.py                  # every term sheet
    python scripts/refresh_snapshots.py MSTR_0_2030      # some bonds only

Each snapshot (Yahoo prices and listed options on up to six expiries, calls and
puts; official risk-free curve; FRED credit spread of the rating) is saved as
``data/market/<id>_<date>.json``, next to the older ones. When FRED refuses the
request, the credit spread of the latest saved snapshot is carried over (see
:func:`cbresearch.gui.library_service.download_snapshot`). A bond whose download
fails is reported and skipped.
"""

import argparse
import sys

from cbresearch.gui.library_service import calibrate, download_snapshot
from cbresearch.instruments.library import available_terms, load_terms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="bond ids (default: every term sheet)")
    args = parser.parse_args()
    failed = 0
    for bond_id in args.ids or available_terms():
        try:
            snap, path = download_snapshot(load_terms(bond_id))
        except Exception as exc:
            print(f"{bond_id}: FAILED ({exc})")
            failed += 1
            continue
        cal = calibrate(snap)
        expiries = len(cal.surface.slices) if cal.surface is not None else 0
        borrow = "—" if cal.borrow_cost is None else f"{cal.borrow_cost:.2%}"
        print(
            f"{bond_id}: {path.name}  spot {snap.spot:.2f}  "
            f"{len(snap.options)} calls / {len(snap.puts)} puts, {expiries} expiries in the "
            f"surface  borrow {borrow}  spread {snap.credit_spread:.2%} ({snap.credit_source})"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
