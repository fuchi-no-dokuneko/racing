"""Horse-result collection with explicit parsing and browser ownership."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
import re
import threading
from typing import Callable, Iterable
from urllib.request import urlopen

from bs4 import BeautifulSoup
import numpy as np

from pipeline_io import atomic_save_numpy


HORSE_COLUMNS = 8
MIN_SOURCE_COLUMNS = 17


class ParseStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    MISSING_HORSE_ID = "missing_horse_id"
    MISSING_RESULTS_TABLE = "missing_results_table"
    EMPTY_RESULTS = "empty_results"
    MALFORMED_ROWS = "malformed_rows"
    FETCH_FAILED = "fetch_failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class HorseParseResult:
    status: ParseStatus
    horse_id: str | None
    records: np.ndarray = field(
        default_factory=lambda: np.empty((0, HORSE_COLUMNS), dtype=int)
    )
    diagnostics: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return self.status in {ParseStatus.SUCCESS, ParseStatus.PARTIAL}


@dataclass(frozen=True)
class CollectionReport:
    results: dict[str, HorseParseResult]
    attempts: dict[str, int]

    @property
    def succeeded(self) -> bool:
        allowed = {ParseStatus.SUCCESS, ParseStatus.PARTIAL, ParseStatus.SKIPPED}
        return all(result.status in allowed for result in self.results.values())


def horse_id_from_url(url: str) -> str | None:
    match = re.search(r"HorseId=HK_([^&#]+)", url, flags=re.IGNORECASE)
    return match.group(1) if match else None


def _record_date_to_iso(value: int) -> str:
    text = str(value)
    formats = ["%Y%m%d"] if len(text) == 8 and int(text[:4]) >= 1900 else []
    formats.append("%d%m%Y" if len(text) >= 7 else "%d%m%y")
    for format_string in formats:
        try:
            return datetime.strptime(text.zfill(8 if "%Y" in format_string else 6), format_string).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"invalid parsed result date: {value}")


def _parse_row(values: list[str]) -> list[int]:
    if len(values) < MIN_SOURCE_COLUMNS:
        raise ValueError(f"expected at least {MIN_SOURCE_COLUMNS} columns, got {len(values)}")

    required = (values[0], values[2], values[4], values[5], values[13], values[15], values[16])
    if any(value == "" for value in required):
        raise ValueError("required column is empty")

    return [
        0 if "海外" in values[0] or "此季" in values[0] else int(values[0]),
        int(values[2].replace("/", "")),
        int(values[4]),
        int("好" in values[5]),
        int("快" in values[5]),
        0 if values[13] == "--" else int(values[13]),
        0 if values[16] == "--" else int(values[16]),
        0 if values[15].replace(".", "") == "--" else int(values[15].replace(".", "")),
    ]


def parse_horse_html(html: str | bytes, source_url: str) -> HorseParseResult:
    """Parse a captured horse page without any Selenium dependency."""
    horse_id = horse_id_from_url(source_url)
    if horse_id is None:
        return HorseParseResult(
            ParseStatus.MISSING_HORSE_ID,
            None,
            diagnostics=("source URL has no HorseId=HK_ identifier",),
        )

    soup = BeautifulSoup(html, "html.parser")
    anchor = soup.find(string=lambda value: value is not None and "馬場/跑道/" in value)
    table = anchor.find_parent("table") if anchor is not None else None
    if table is None:
        return HorseParseResult(
            ParseStatus.MISSING_RESULTS_TABLE,
            horse_id,
            diagnostics=("results-table anchor '馬場/跑道/' was not found",),
        )

    records: list[list[int]] = []
    diagnostics: list[str] = []
    candidate_count = 0
    for row_number, row in enumerate(table.find_all("tr"), start=1):
        cells = [cell.get_text(strip=True) for cell in row.find_all("td")]
        is_structural = row.find("td", colspan=True) is not None
        has_header = any("馬季" in cell or "途程" in cell for cell in cells)
        if not cells or not any(cells) or is_structural or has_header:
            continue
        candidate_count += 1
        try:
            records.append(_parse_row(cells))
        except (TypeError, ValueError, IndexError) as exc:
            diagnostics.append(f"row {row_number}: {exc}")

    if not records:
        status = ParseStatus.MALFORMED_ROWS if candidate_count else ParseStatus.EMPTY_RESULTS
        message = "no valid result rows" if candidate_count else "results table contains no data rows"
        return HorseParseResult(status, horse_id, diagnostics=tuple(diagnostics or [message]))

    status = ParseStatus.PARTIAL if diagnostics else ParseStatus.SUCCESS
    return HorseParseResult(
        status,
        horse_id,
        records=np.asarray(records, dtype=int),
        diagnostics=tuple(diagnostics),
    )


def url_to_file(
    url: str,
    driver=None,
    debugprint: bool = False,
    folder: str = "data",
    fetch_timeout: float = 30,
) -> HorseParseResult:
    """Fetch, parse, and save one horse result file when parsing succeeds."""
    try:
        if driver is None:
            with urlopen(url, timeout=fetch_timeout) as response:
                html = response.read()
        else:
            driver.get(url)
            html = driver.page_source
    except Exception as exc:
        return HorseParseResult(
            ParseStatus.FETCH_FAILED,
            horse_id_from_url(url),
            diagnostics=(f"{type(exc).__name__}: {exc}",),
        )

    result = parse_horse_html(html, url)
    if debugprint:
        print(BeautifulSoup(html, "html.parser").prettify())
    if result.usable and result.horse_id is not None:
        output_dir = Path(folder)
        output_dir.mkdir(parents=True, exist_ok=True)
        source_date = _record_date_to_iso(int(result.records[0][1]))
        atomic_save_numpy(
            output_dir / f"{result.horse_id}.npy",
            result.records,
            source=url,
            source_date=source_date,
            schema_version="horse-results-v2",
            details={"parse_status": result.status.value, "diagnostics": list(result.diagnostics)},
        )
    return result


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


def reget(
    links: Iterable[str],
    node: int,
    foder: str = "data",
    *,
    driver_factory: Callable[[], object] = _chrome_driver,
    page_load_timeout: float = 30,
    cancel_event: threading.Event | None = None,
) -> CollectionReport:
    """Collect URLs with at most ``node`` retries and no leaked owned driver."""
    if node < 0:
        raise ValueError("retry count must be non-negative")
    if page_load_timeout <= 0:
        raise ValueError("page-load timeout must be positive")

    output_dir = Path(foder)
    output_dir.mkdir(parents=True, exist_ok=True)
    unique_links = list(dict.fromkeys(links))
    pending = list(unique_links)
    results: dict[str, HorseParseResult] = {}
    attempts = {url: 0 for url in unique_links}

    for attempt in range(node + 1):
        if not pending:
            break
        if cancel_event is not None and cancel_event.is_set():
            for url in pending:
                results[url] = HorseParseResult(
                    ParseStatus.CANCELLED,
                    horse_id_from_url(url),
                    diagnostics=("collection cancelled before browser start",),
                )
            break

        driver = None
        next_pending: list[str] = []
        attempted_this_round: set[str] = set()
        try:
            driver = driver_factory()
            if hasattr(driver, "set_page_load_timeout"):
                driver.set_page_load_timeout(page_load_timeout)
            for url in pending:
                horse_id = horse_id_from_url(url)
                if horse_id and (output_dir / f"{horse_id}.npy").exists():
                    results[url] = HorseParseResult(ParseStatus.SKIPPED, horse_id)
                    continue
                if cancel_event is not None and cancel_event.is_set():
                    results[url] = HorseParseResult(
                        ParseStatus.CANCELLED,
                        horse_id,
                        diagnostics=("collection cancelled",),
                    )
                    continue
                attempts[url] += 1
                attempted_this_round.add(url)
                result = url_to_file(url, driver=driver, folder=str(output_dir))
                results[url] = result
                if not result.usable and attempt < node:
                    next_pending.append(url)
        except Exception as exc:
            for url in pending:
                if url not in results or not results[url].usable:
                    if url not in attempted_this_round:
                        attempts[url] += 1
                    results[url] = HorseParseResult(
                        ParseStatus.FETCH_FAILED,
                        horse_id_from_url(url),
                        diagnostics=(f"driver failure: {type(exc).__name__}: {exc}",),
                    )
                    if attempt < node:
                        next_pending.append(url)
        finally:
            if driver is not None:
                driver.quit()
        pending = list(dict.fromkeys(next_pending))

    return CollectionReport(results=results, attempts=attempts)


linklist = [
    "https://racing.hkjc.com/racing/information/chinese/Horse/Horse.aspx?HorseId=HK_2019_D205",
    "https://racing.hkjc.com/racing/information/Chinese/Horse/Horse.aspx?HorseId=HK_2020_E025&Option=1",
]
