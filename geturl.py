"""Collect race pages through explicit, bounded entry points."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
import re
from typing import Callable, Iterable
from urllib.parse import parse_qs, urljoin, urlparse

from bs4 import BeautifulSoup
import numpy as np

from hoursedata import CollectionReport, reget
from pipeline_io import atomic_save_numpy, atomic_write_json


HKJC_ROOT = "https://racing.hkjc.com"


class RaceStatus(str, Enum):
    SUCCESS = "success"
    EMPTY_SOURCE = "empty_source"
    MALFORMED_SOURCE = "malformed_source"
    HORSE_COLLECTION_FAILED = "horse_collection_failed"
    FETCH_FAILED = "fetch_failed"


@dataclass(frozen=True)
class RaceParseResult:
    status: RaceStatus
    source_url: str
    source_date: date | None
    venue: str | None
    race_number: int | None
    distance: int | None
    horse_links: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return self.status == RaceStatus.SUCCESS


@dataclass(frozen=True)
class RaceCollectionResult:
    parse_result: RaceParseResult
    horse_report: CollectionReport | None = None
    output: Path | None = None
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    @property
    def succeeded(self) -> bool:
        return self.output is not None


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("date must use YYYY-MM-DD and be a real calendar date") from exc


def validate_collection_args(start_date: date, days: int, venues: Iterable[str]) -> tuple[str, ...]:
    if days <= 0:
        raise ValueError("days must be positive")
    if start_date > date.today():
        raise ValueError("start date cannot be in the future")
    normalized = tuple(dict.fromkeys(venue.upper() for venue in venues))
    if not normalized or any(venue not in {"ST", "HV"} for venue in normalized):
        raise ValueError("venue must be ST or HV")
    return normalized


def _request_identity(url: str) -> tuple[date | None, str | None, int | None]:
    query = parse_qs(urlparse(url).query)
    try:
        source_date = datetime.strptime(query["RaceDate"][0], "%Y/%m/%d").date()
        venue = query["Racecourse"][0].upper()
        race_number = int(query["RaceNo"][0])
    except (KeyError, IndexError, TypeError, ValueError):
        return None, None, None
    if venue not in {"ST", "HV"} or not 1 <= race_number <= 20:
        return None, None, None
    return source_date, venue, race_number


def parse_race_html(html: str | bytes, source_url: str) -> RaceParseResult:
    source_date, venue, requested_race_number = _request_identity(source_url)
    if source_date is None:
        return RaceParseResult(
            RaceStatus.MALFORMED_SOURCE,
            source_url,
            None,
            None,
            None,
            None,
            diagnostics=("source URL lacks a valid RaceDate, Racecourse, or RaceNo",),
        )

    soup = BeautifulSoup(html, "html.parser")
    links = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"])
        if "HorseId" in href:
            links.append(urljoin(HKJC_ROOT, href))
    horse_links = tuple(dict.fromkeys(links))
    if not horse_links:
        return RaceParseResult(
            RaceStatus.EMPTY_SOURCE,
            source_url,
            source_date,
            venue,
            requested_race_number,
            None,
            diagnostics=("page contains no horse links",),
        )

    text = soup.get_text(" ", strip=True)
    distance_match = re.search(r"(\d{3,4})\s*米", text)
    displayed_race = re.search(r"(\d{1,2})\s*場\s*\(", text)
    diagnostics = []
    if distance_match is None:
        diagnostics.append("race distance was not found")
    if displayed_race is not None and int(displayed_race.group(1)) != requested_race_number:
        diagnostics.append("displayed race number does not match source URL")
    if diagnostics:
        return RaceParseResult(
            RaceStatus.MALFORMED_SOURCE,
            source_url,
            source_date,
            venue,
            requested_race_number,
            None,
            horse_links,
            tuple(diagnostics),
        )

    return RaceParseResult(
        RaceStatus.SUCCESS,
        source_url,
        source_date,
        venue,
        requested_race_number,
        int(distance_match.group(1)),
        horse_links,
    )


def _chrome_driver():
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-ipv6")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1280,720")
    return webdriver.Chrome(options=options)


def _all_history_link(url: str) -> str:
    separator = "&" if "?" in url else "?"
    return url if "Option=" in url else f"{url}{separator}Option=1"


def collect_race(
    url: str,
    driver,
    *,
    horse_folder: str = "data3",
    race_folder: str = "race2",
    collect_all_history: bool = True,
    horse_retries: int = 2,
    horse_driver_factory: Callable[[], object] = _chrome_driver,
) -> RaceCollectionResult:
    try:
        driver.get(url)
        html = driver.page_source
    except Exception as exc:
        parsed = RaceParseResult(
            RaceStatus.FETCH_FAILED,
            url,
            *_request_identity(url),
            None,
            diagnostics=(f"{type(exc).__name__}: {exc}",),
        )
        return RaceCollectionResult(parsed, diagnostics=parsed.diagnostics)

    parsed = parse_race_html(html, url)
    if not parsed.usable:
        return RaceCollectionResult(parsed, diagnostics=parsed.diagnostics)

    links = tuple(_all_history_link(link) for link in parsed.horse_links) if collect_all_history else parsed.horse_links
    horse_report = reget(
        links,
        horse_retries,
        foder=horse_folder,
        driver_factory=horse_driver_factory,
    )
    if not horse_report.succeeded:
        return RaceCollectionResult(
            parsed,
            horse_report,
            diagnostics=("one or more horse pages failed after bounded retries",),
        )

    horse_ids = [result.horse_id for result in horse_report.results.values() if result.horse_id]
    horse_ids = list(dict.fromkeys(horse_ids))
    if not horse_ids:
        return RaceCollectionResult(parsed, horse_report, diagnostics=("no horse records were collected",))

    race_number = int(parsed.race_number)
    output_name = f"{len(horse_ids):02}_{parsed.source_date.strftime('%d%m%Y')}_{parsed.venue}_{race_number:03}.npy"
    output = Path(race_folder) / output_name
    payload = np.asarray([*horse_ids, str(parsed.distance)])
    atomic_save_numpy(
        output,
        payload,
        source=url,
        source_date=parsed.source_date.isoformat(),
        schema_version="race-entry-v2",
        details={"horse_count": len(horse_ids), "venue": parsed.venue, "race_number": race_number},
    )
    return RaceCollectionResult(parsed, horse_report, output)


def race_url(source_date: date, venue: str, race_number: int) -> str:
    return (
        f"{HKJC_ROOT}/racing/information/chinese/Racing/LocalResults.aspx"
        f"?RaceDate={source_date.strftime('%Y/%m/%d')}&Racecourse={venue}&RaceNo={race_number}"
    )


def run_collection(
    start_date: date,
    days: int,
    venues: Iterable[str],
    *,
    horse_folder: str,
    race_folder: str,
    max_races: int = 8,
    driver_factory: Callable[[], object] = _chrome_driver,
) -> list[RaceCollectionResult]:
    normalized_venues = validate_collection_args(start_date, days, venues)
    if not 1 <= max_races <= 20:
        raise ValueError("max races must be between 1 and 20")

    driver = None
    results = []
    try:
        driver = driver_factory()
        if hasattr(driver, "set_page_load_timeout"):
            driver.set_page_load_timeout(30)
        for day_offset in range(days):
            current_date = start_date - timedelta(days=day_offset)
            for venue in normalized_venues:
                for race_number in range(1, max_races + 1):
                    result = collect_race(
                        race_url(current_date, venue, race_number),
                        driver,
                        horse_folder=horse_folder,
                        race_folder=race_folder,
                    )
                    results.append(result)
                    if result.parse_result.status == RaceStatus.EMPTY_SOURCE:
                        break
    finally:
        if driver is not None:
            driver.quit()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect bounded HKJC racing data")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--venue", action="append")
    parser.add_argument("--max-races", type=int, default=8)
    parser.add_argument("--horse-folder", default="data3")
    parser.add_argument("--race-folder", default="race2")
    parser.add_argument("--status-output", default="collection-status.json")
    return parser


def collection_summary(results: list[RaceCollectionResult]) -> dict:
    completed = sum(result.succeeded for result in results)
    return {
        "completion_status": "complete" if completed == len(results) and results else "failed",
        "source_count": len(results),
        "completed": completed,
        "failed": len(results) - completed,
        "results": [
            {
                "source": result.parse_result.source_url,
                "status": result.parse_result.status.value,
                "output": str(result.output) if result.output else None,
                "diagnostics": list(result.diagnostics),
            }
            for result in results
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_collection(
            parse_date(args.start_date),
            args.days,
            args.venue or ["ST"],
            horse_folder=args.horse_folder,
            race_folder=args.race_folder,
            max_races=args.max_races,
        )
    except ValueError as exc:
        print(f"invalid input: {exc}")
        return 2
    atomic_write_json(args.status_output, collection_summary(results))
    failures = [result for result in results if not result.succeeded]
    print(f"completed={len(results) - len(failures)} failed={len(failures)}")
    return 1 if failures or not results else 0


if __name__ == "__main__":
    raise SystemExit(main())
