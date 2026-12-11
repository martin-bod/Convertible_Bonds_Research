"""Download the EDGAR documents listed in the term sheets of ``library/terms``.

The SEC refuses automated requests whose User-Agent does not identify the
sender. Give yours (a name and an email address) once, in the environment::

    export SEC_USER_AGENT="Firstname Lastname you@example.com"
    python scripts/fetch_edgar.py              # every bond in library/terms
    python scripts/fetch_edgar.py AMZN_0.75_2030

Each ``sources[].url`` is saved as ``library/documents/<id>/<sources[].file>``.
Files already present are kept; use ``--force`` to download them again. A source that
refuses the download (some non-SEC sites) is reported and skipped: save it by hand.
"""

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMS = ROOT / "library" / "terms"
DOCUMENTS = ROOT / "library" / "documents"
PAUSE = 0.25  # seconds between requests; the SEC limit is 10 per second


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, user_agent: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=60, context=ssl_context()) as response:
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
    failed = 0
    for sheet in sheets:
        terms = json.loads(sheet.read_text())
        folder = DOCUMENTS / terms["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for source in terms["sources"]:
            target = folder / source["file"]
            if target.exists() and not args.force:
                print(f"kept        {target.relative_to(ROOT)}")
                continue
            try:
                target.write_bytes(fetch(source["url"], args.user_agent))
            except (urllib.error.URLError, RuntimeError) as exc:
                failed += 1
                print(f"FAILED      {target.relative_to(ROOT)}: {exc}  ({source['url']})")
                continue
            print(f"downloaded  {target.relative_to(ROOT)}")
            time.sleep(PAUSE)
    if failed:
        print(f"\n{failed} document(s) could not be downloaded: save them by hand in the folder.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
