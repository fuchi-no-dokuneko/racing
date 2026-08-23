from pathlib import Path
import threading

import numpy as np
import pytest

import hoursedata


FIXTURES = Path(__file__).parent / "fixtures"
CAPTURED_URL = (
    "https://racing.hkjc.com/racing/information/chinese/Horse/"
    "Horse.aspx?HorseId=HK_2019_D205"
)
EXPECTED_CAPTURED_RECORDS = [
    [292, 29122021, 1800, 1, 0, 133, 0, 0],
    [181, 17112021, 1800, 1, 0, 133, 1166, 15140],
    [127, 27102021, 1800, 1, 0, 126, 1188, 15026],
    [733, 6062021, 1650, 1, 0, 126, 1156, 13934],
    [598, 17042021, 1650, 1, 0, 132, 1143, 13906],
    [500, 13032021, 1800, 1, 0, 126, 1159, 14833],
    [407, 6022021, 1650, 1, 0, 127, 1166, 13939],
    [348, 17012021, 1650, 1, 0, 127, 1186, 13919],
    [300, 26122020, 1650, 1, 0, 121, 1181, 13927],
    [239, 6122020, 1800, 1, 0, 123, 1179, 14913],
    [163, 4112020, 1650, 1, 0, 118, 1172, 14014],
    [81, 4102020, 1650, 1, 0, 118, 1184, 14061],
    [38, 20092020, 1650, 0, 0, 120, 1177, 13925],
    [769, 27062020, 1650, 1, 0, 132, 1153, 14019],
    [696, 27052020, 1650, 1, 0, 114, 1171, 13924],
    [652, 13052020, 1650, 1, 0, 117, 1182, 14101],
    [615, 29042020, 1200, 1, 1, 119, 1175, 11156],
    [548, 5042020, 1400, 1, 0, 121, 1189, 12355],
    [492, 14032020, 1200, 1, 0, 123, 1163, 11066],
    [457, 1032020, 1200, 1, 0, 127, 1179, 11036],
    [418, 16022020, 1200, 1, 0, 125, 1169, 11134],
]


def horse_html(rows):
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><tr><td>馬場/跑道/</td><td>馬季</td></tr>{body}</table>"


class Driver:
    def __init__(self, page_source=None, navigation_error=None):
        self.page_source = page_source
        self.navigation_error = navigation_error
        self.quit_called = False
        self.timeout = None

    def set_page_load_timeout(self, timeout):
        self.timeout = timeout

    def get(self, _url):
        if self.navigation_error:
            raise self.navigation_error

    def quit(self):
        self.quit_called = True


def test_captured_real_html_has_expected_records_and_diagnostics():
    html = (FIXTURES / "captured/hkjc_horse_2019_D205.html").read_bytes()

    result = hoursedata.parse_horse_html(html, CAPTURED_URL)

    assert result.status == hoursedata.ParseStatus.SUCCESS
    assert result.records.tolist() == EXPECTED_CAPTURED_RECORDS
    assert result.diagnostics == ()


def test_missing_anchor_returns_named_result():
    html = (FIXTURES / "horse_missing_anchor.html").read_text(encoding="utf-8")

    result = hoursedata.parse_horse_html(html, CAPTURED_URL)

    assert result.status == hoursedata.ParseStatus.MISSING_RESULTS_TABLE
    assert result.records.shape == (0, 8)
    assert result.diagnostics == ("results-table anchor '馬場/跑道/' was not found",)


def test_malformed_columns_return_named_result():
    html = (FIXTURES / "horse_malformed_row.html").read_text(encoding="utf-8")

    result = hoursedata.parse_horse_html(html, CAPTURED_URL)

    assert result.status == hoursedata.ParseStatus.MALFORMED_ROWS
    assert result.records.shape == (0, 8)
    assert result.diagnostics == ("row 2: expected at least 17 columns, got 2",)


def test_url_to_file_preserves_valid_extraction_and_writes_provenance(tmp_path):
    cells = [
        "1", "unused", "2024/01/01", "unused", "1200", "好快",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "3", "unused", "123.4", "2",
    ]
    url = "https://example.test/HorseId=HK_2024_A123"
    driver = Driver(horse_html([cells]))

    result = hoursedata.url_to_file(url, driver=driver, folder=str(tmp_path))

    assert result.status == hoursedata.ParseStatus.SUCCESS
    parsed = np.load(tmp_path / "2024_A123.npy")
    assert parsed.tolist() == [[1, 20240101, 1200, 1, 1, 3, 2, 1234]]
    metadata = (tmp_path / "2024_A123.npy.json").read_text(encoding="utf-8")
    assert '"completion_status": "complete"' in metadata
    assert '"schema_version": "horse-results-v2"' in metadata
    assert '"source_date": "2024-01-01"' in metadata


def test_forced_navigation_failure_stops_at_bound_and_quits_every_driver(tmp_path):
    drivers = []

    def factory():
        driver = Driver(navigation_error=TimeoutError("forced"))
        drivers.append(driver)
        return driver

    url = "https://example.test/HorseId=HK_2024_A123"
    report = hoursedata.reget(
        [url],
        2,
        foder=str(tmp_path),
        driver_factory=factory,
        page_load_timeout=7,
    )

    assert report.attempts[url] == 3
    assert report.results[url].status == hoursedata.ParseStatus.FETCH_FAILED
    assert len(drivers) == 3
    assert all(driver.timeout == 7 and driver.quit_called for driver in drivers)


def test_success_quits_owned_driver(tmp_path):
    cells = [
        "1", "unused", "2024/01/01", "unused", "1200", "好",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "3", "unused", "123.4", "2",
    ]
    drivers = []

    def factory():
        driver = Driver(horse_html([cells]))
        drivers.append(driver)
        return driver

    url = "https://example.test/HorseId=HK_2024_A123"
    report = hoursedata.reget([url], 2, foder=str(tmp_path), driver_factory=factory)

    assert report.succeeded
    assert report.attempts[url] == 1
    assert len(drivers) == 1
    assert drivers[0].quit_called


def test_pre_cancelled_collection_starts_no_driver(tmp_path):
    cancelled = threading.Event()
    cancelled.set()

    report = hoursedata.reget(
        ["https://example.test/HorseId=HK_2024_A123"],
        2,
        foder=str(tmp_path),
        driver_factory=lambda: (_ for _ in ()).throw(AssertionError("must not start")),
        cancel_event=cancelled,
    )

    assert next(iter(report.results.values())).status == hoursedata.ParseStatus.CANCELLED


def test_invalid_retry_and_timeout_checks_survive_optimized_python(tmp_path):
    try:
        hoursedata.reget([], -1, foder=str(tmp_path))
    except ValueError as exc:
        assert str(exc) == "retry count must be non-negative"
    else:
        raise AssertionError("negative retry count was accepted")

    try:
        hoursedata.reget([], 0, foder=str(tmp_path), page_load_timeout=0)
    except ValueError as exc:
        assert str(exc) == "page-load timeout must be positive"
    else:
        raise AssertionError("zero timeout was accepted")


def test_parser_names_missing_id_empty_table_and_required_empty_field():
    empty_table = "<table><tr><td>馬場/跑道/</td><td>馬季</td></tr></table>"
    empty_required = [
        "1", "unused", "", "unused", "1200", "好", "x", "x", "x",
        "x", "x", "x", "x", "--", "x", "--", "--",
    ]

    missing_id = hoursedata.parse_horse_html(empty_table, "https://example.test/no-id")
    empty = hoursedata.parse_horse_html(empty_table, CAPTURED_URL)
    malformed = hoursedata.parse_horse_html(horse_html([empty_required]), CAPTURED_URL)

    assert missing_id.status == hoursedata.ParseStatus.MISSING_HORSE_ID
    assert empty.status == hoursedata.ParseStatus.EMPTY_RESULTS
    assert empty.diagnostics == ("results table contains no data rows",)
    assert malformed.status == hoursedata.ParseStatus.MALFORMED_ROWS
    assert malformed.diagnostics == ("row 2: required column is empty",)


def test_parser_preserves_overseas_and_missing_numeric_conventions():
    cells = [
        "海外", "unused", "2024/01/01", "unused", "1200", "泥地",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "--", "unused", "--", "--",
    ]

    result = hoursedata.parse_horse_html(horse_html([cells]), CAPTURED_URL)

    assert result.status == hoursedata.ParseStatus.SUCCESS
    assert result.records.tolist() == [[0, 20240101, 1200, 0, 0, 0, 0, 0]]


@pytest.mark.parametrize(
    "value, expected",
    [(20240101, "2024-01-01"), (1012024, "2024-01-01"), (10124, "2024-01-01")],
)
def test_parsed_result_dates_are_normalized(value, expected):
    assert hoursedata._record_date_to_iso(value) == expected


def test_invalid_parsed_result_date_is_rejected():
    with pytest.raises(ValueError, match="invalid parsed result date"):
        hoursedata._record_date_to_iso(999)


def test_urlopen_fetch_path_and_debug_output(monkeypatch, tmp_path, capsys):
    cells = [
        "1", "unused", "2024/01/01", "unused", "1200", "好",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "3", "unused", "123.4", "2",
    ]
    html = horse_html([cells]).encode("utf-8")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return html

    monkeypatch.setattr(hoursedata, "urlopen", lambda _url, timeout: Response())
    result = hoursedata.url_to_file(CAPTURED_URL, folder=str(tmp_path), fetch_timeout=4, debugprint=True)

    assert result.status == hoursedata.ParseStatus.SUCCESS
    assert "<table>" in capsys.readouterr().out


def test_reget_skips_existing_file_and_handles_mid_run_cancellation(tmp_path):
    existing = "https://example.test/HorseId=HK_2024_A001"
    second = "https://example.test/HorseId=HK_2024_A002"
    third = "https://example.test/HorseId=HK_2024_A003"
    np.save(tmp_path / "2024_A001.npy", np.asarray([[1]]))
    cancelled = threading.Event()
    cells = [
        "1", "unused", "2024/01/01", "unused", "1200", "好",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "3", "unused", "123.4", "2",
    ]

    class CancellingDriver:
        page_source = horse_html([cells])

        def get(self, _url):
            cancelled.set()

        def quit(self):
            self.closed = True

    driver = CancellingDriver()
    report = hoursedata.reget(
        [existing, second, third],
        0,
        foder=str(tmp_path),
        driver_factory=lambda: driver,
        cancel_event=cancelled,
    )

    assert report.results[existing].status == hoursedata.ParseStatus.SKIPPED
    assert report.results[second].status == hoursedata.ParseStatus.SUCCESS
    assert report.results[third].status == hoursedata.ParseStatus.CANCELLED
    assert driver.closed


def test_driver_factory_failure_is_named_and_bounded(tmp_path):
    url = "https://example.test/HorseId=HK_2024_A123"
    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        raise RuntimeError("driver unavailable")

    report = hoursedata.reget([url], 1, foder=str(tmp_path), driver_factory=factory)

    assert calls == 2
    assert report.attempts[url] == 2
    assert not report.succeeded
    assert report.results[url].status == hoursedata.ParseStatus.FETCH_FAILED
    assert report.results[url].diagnostics == ("driver failure: RuntimeError: driver unavailable",)
