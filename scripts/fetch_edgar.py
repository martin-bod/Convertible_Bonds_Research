"""Download the EDGAR documents listed in the term sheets of ``library/terms``.

The SEC refuses automated requests whose User-Agent does not identify the
sender. Give yours (a name and an email address) once, in the environment::

    export SEC_USER_AGENT="Firstname Lastname you@example.com"
    python scripts/fetch_edgar.py              # every bond in library/terms
    python scripts/fetch_edgar.py AMZN_0.75_2030

Each ``sources[].url`` is saved as ``library/edgar/<id>/<sources[].file>``.
Files already present are kept; use ``--force`` to download them again.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMS = ROOT / "library" / "terms"
EDGAR = ROOT / "library" / "edgar"
PAUSE = 0.25  # seconds between requests; the SEC limit is 10 per second


def fetch(url: str, user_agent: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    if b"Undeclared Automated Tool" in data[:5000]:
        raise RuntimeError("the SEC refused the request: check SEC_USER_AGENT")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="bond ids (default: all term sheets)")
    parser.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT"))
    parser.add_argument("--force", action="store_true", help="download existing files again")
    args = parser.parse_args()
    if not args.user_agent:
        parser.error('set SEC_USER_AGENT="Name email" or pass --user-agent')

    sheets = [TERMS / f"{i}.json" for i in args.ids] or sorted(TERMS.glob("*.json"))
    for sheet in sheets:
        terms = json.loads(sheet.read_text())
        folder = EDGAR / terms["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for source in terms["sources"]:
            target = folder / source["file"]
            if target.exists() and not args.force:
                print(f"kept        {target.relative_to(ROOT)}")
                continue
            target.write_bytes(fetch(source["url"], args.user_agent))
            print(f"downloaded  {target.relative_to(ROOT)}")
            time.sleep(PAUSE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
