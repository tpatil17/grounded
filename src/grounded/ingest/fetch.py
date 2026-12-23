"""
fetch.py: download 10-K filings from SEC EDGAR and write a reproducible manifest.

Where it lives in the repo: src/grounded/ingest/fetch.py

How it works, in four steps:
  1. Ticker -> CIK. The SEC publishes a ticker to CIK map at
     https://www.sec.gov/files/company_tickers.json. A CIK (Central Index Key)
     is the SEC's permanent ID for a filer. APIs want it zero padded to 10 digits.
  2. CIK -> filing list. https://data.sec.gov/submissions/CIK##########.json
     returns the company's filings as parallel arrays (form, accessionNumber,
     filingDate, reportDate, primaryDocument, ...). Index i in every array
     describes the same filing. Older filings spill into extra JSON files
     listed under filings.files, which we only read if we need more years.
  3. Filing -> document URL. Each filing has an accession number like
     0000320193-24-000123. The archive folder uses it without dashes:
     https://www.sec.gov/Archives/edgar/data/<cik, no padding>/<accession, no dashes>/<primaryDocument>
     The primary document is the 10-K itself (an inline XBRL .htm file).
  4. Download, hash, record. Every file gets a sha256 in data/manifest.json so
     anyone can confirm they have the exact same corpus.

EDGAR fair access rules this script follows:
  - Every request sends a declared User-Agent (your name and email), read from
    the EDGAR_USER_AGENT environment variable. Requests without one get 403.
  - Requests are throttled well under the 10 requests per second limit.
  - Files already on disk with a matching hash are never downloaded again.

Usage:
  export EDGAR_USER_AGENT="Your Name your.email@example.com"
  python fetch.py                                   # default tickers, 3 years
  python fetch.py --tickers AAPL MSFT --years 2
  python fetch.py --dry-run                         # list what would be fetched

Only dependency: httpx (uv add httpx).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "COST", "NKE"]
DEFAULT_YEARS = 3

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
SUBMISSIONS_EXTRA_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"

# 4 requests per second: comfortably under the SEC's 10 per second ceiling.
MIN_SECONDS_BETWEEN_REQUESTS = 0.25
MAX_RETRIES = 5


@dataclass
class FilingRecord:
    """One row of data/manifest.json."""

    doc_id: str            # e.g. AAPL_2024, used everywhere else in the project
    ticker: str
    company_name: str
    cik: str               # 10 digit, zero padded
    fiscal_year: int       # year of the period end date (see note in pick_10ks)
    report_date: str       # period of report, YYYY-MM-DD
    filing_date: str
    accession_number: str
    form: str
    primary_document: str
    url: str
    local_path: str
    sha256: str = ""
    bytes: int = 0
    fetched_at: str = ""


class EdgarClient:
    """Small HTTP client that enforces the User-Agent, throttling and retries."""

    def __init__(self, user_agent: str):
        self._client = httpx.Client(
            headers={
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=30.0,
            follow_redirects=True,
        )
        self._last_request = 0.0

    def _throttle(self) -> None:
        wait = MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def get(self, url: str) -> httpx.Response:
        """GET with throttling and exponential backoff on 429 and 5xx."""
        for attempt in range(MAX_RETRIES):
            self._throttle()
            try:
                resp = self._client.get(url)
            except httpx.TransportError as exc:
                if attempt == MAX_RETRIES - 1:
                    raise
                backoff = 2 ** attempt
                print(f"  network error ({exc!r}), retrying in {backoff}s", file=sys.stderr)
                time.sleep(backoff)
                continue

            if resp.status_code == 403:
                raise RuntimeError(
                    f"403 Forbidden for {url}. Check that EDGAR_USER_AGENT is set to "
                    "'Your Name your.email@example.com'. If it is, you may be rate "
                    "limited: wait 10 minutes and try again."
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                backoff = 2 ** attempt
                print(f"  HTTP {resp.status_code}, retrying in {backoff}s", file=sys.stderr)
                time.sleep(backoff)
                continue

            resp.raise_for_status()
            return resp

        raise RuntimeError(f"Gave up on {url} after {MAX_RETRIES} attempts")

    def get_json(self, url: str) -> dict:
        return self.get(url).json()

    def close(self) -> None:
        self._client.close()


def load_ticker_map(client: EdgarClient) -> dict[str, tuple[str, str]]:
    """Return {TICKER: (cik10, company_name)}."""
    raw = client.get_json(TICKER_MAP_URL)
    # Shape: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
    return {
        row["ticker"].upper(): (str(row["cik_str"]).zfill(10), row["title"])
        for row in raw.values()
    }


def rows_from_columns(filings: dict) -> list[dict]:
    """Turn the submissions API's parallel arrays into a list of dicts."""
    keys = ["form", "accessionNumber", "filingDate", "reportDate", "primaryDocument"]
    n = len(filings.get("form", []))
    return [{k: filings[k][i] for k in keys} for i in range(n)]


def pick_10ks(rows: list[dict], years: int) -> list[dict]:
    """
    Keep original 10-K filings (not 10-K/A amendments), newest first, one per
    fiscal year, up to `years` of them.

    Fiscal year note: we label a filing by the calendar year of its period end
    date (reportDate). That matches how these companies name their fiscal years
    (Apple's year ending September 2024 is "fiscal 2024", NVIDIA's year ending
    January 2025 is "fiscal 2025"), but always confirm against the cover page
    of the filing when writing golden questions.
    """
    tenks = [r for r in rows if r["form"] == "10-K" and r["reportDate"]]
    tenks.sort(key=lambda r: r["filingDate"], reverse=True)

    picked, seen_years = [], set()
    for r in tenks:
        fy = int(r["reportDate"][:4])
        if fy in seen_years:
            continue
        seen_years.add(fy)
        picked.append(r)
        if len(picked) == years:
            break
    return picked


def find_filings(client: EdgarClient, cik10: str, years: int) -> list[dict]:
    """Collect the newest `years` 10-Ks, reading overflow files only if needed."""
    data = client.get_json(SUBMISSIONS_URL.format(cik10=cik10))
    rows = rows_from_columns(data["filings"]["recent"])
    picked = pick_10ks(rows, years)

    # The "recent" block holds at least a year or 1,000 filings. Big filers can
    # push older 10-Ks into extra files, so read those only when we are short.
    for extra in data["filings"].get("files", []):
        if len(picked) >= years:
            break
        older = client.get_json(SUBMISSIONS_EXTRA_URL.format(name=extra["name"]))
        rows.extend(rows_from_columns(older))
        picked = pick_10ks(rows, years)

    return picked


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {rec["doc_id"]: rec for rec in json.loads(path.read_text())}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 10-K filings from SEC EDGAR.")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--years", type=int, default=DEFAULT_YEARS)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--dry-run", action="store_true", help="List filings without downloading")
    args = parser.parse_args()

    user_agent = os.environ.get("EDGAR_USER_AGENT", "").strip()
    if not user_agent or "@" not in user_agent:
        print(
            "Set EDGAR_USER_AGENT to your name and email first, for example:\n"
            '  export EDGAR_USER_AGENT="Your Name your.email@example.com"',
            file=sys.stderr,
        )
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    existing = load_manifest(args.manifest)
    records: dict[str, dict] = dict(existing)

    client = EdgarClient(user_agent)
    try:
        ticker_map = load_ticker_map(client)

        for ticker in (t.upper() for t in args.tickers):
            if ticker not in ticker_map:
                print(f"[skip] {ticker}: not found in the SEC ticker map", file=sys.stderr)
                continue
            cik10, name = ticker_map[ticker]
            print(f"{ticker} ({name}, CIK {cik10})")

            filings = find_filings(client, cik10, args.years)
            if len(filings) < args.years:
                print(f"  only found {len(filings)} 10-K filings", file=sys.stderr)

            for f in filings:
                fy = int(f["reportDate"][:4])
                doc_id = f"{ticker}_{fy}"
                acc_nodash = f["accessionNumber"].replace("-", "")
                url = ARCHIVE_URL.format(
                    cik=int(cik10), acc_nodash=acc_nodash, doc=f["primaryDocument"]
                )
                local = args.out / ticker / f"{doc_id}.htm"

                rec = FilingRecord(
                    doc_id=doc_id,
                    ticker=ticker,
                    company_name=name,
                    cik=cik10,
                    fiscal_year=fy,
                    report_date=f["reportDate"],
                    filing_date=f["filingDate"],
                    accession_number=f["accessionNumber"],
                    form=f["form"],
                    primary_document=f["primaryDocument"],
                    url=url,
                    local_path=str(local),
                )

                if args.dry_run:
                    print(f"  [dry run] {doc_id}  period {rec.report_date}  {url}")
                    continue

                # Cache check: same file on disk with the hash we recorded before.
                prev = existing.get(doc_id)
                if local.exists() and prev and prev.get("sha256") == sha256_of(local):
                    print(f"  [cached]  {doc_id}")
                    records[doc_id] = prev
                    continue

                local.parent.mkdir(parents=True, exist_ok=True)
                resp = client.get(url)
                local.write_bytes(resp.content)

                rec.sha256 = sha256_of(local)
                rec.bytes = local.stat().st_size
                rec.fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                records[doc_id] = asdict(rec)
                print(f"  [fetched] {doc_id}  {rec.bytes / 1e6:.1f} MB")
    finally:
        client.close()

    if not args.dry_run:
        ordered = sorted(records.values(), key=lambda r: (r["ticker"], r["fiscal_year"]))
        args.manifest.write_text(json.dumps(ordered, indent=2) + "\n")
        print(f"\nManifest: {args.manifest} ({len(ordered)} filings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
