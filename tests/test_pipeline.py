from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import geturl
import hoursedata
import main
from pipeline_io import OutputValidationError, atomic_save_numpy, atomic_write_json


ROOT = Path(__file__).parents[1]


class RaceDriver:
    def __init__(self, page_source):
        self.page_source = page_source
        self.urls = []
        self.timeout = None
        self.quit_called = False

    def get(self, url):
        self.urls.append(url)

    def set_page_load_timeout(self, timeout):
        self.timeout = timeout

    def quit(self):
        self.quit_called = True


def race_url(day="2024/01/02", venue="ST", race_number=1):
    return (
        "https://racing.hkjc.com/racing/information/chinese/Racing/LocalResults.aspx"
        f"?RaceDate={day}&Racecourse={venue}&RaceNo={race_number}"
    )


def race_html(links=True, distance="1200", race_number=1):
    anchors = ""
    if links:
        anchors = """
        <a href="/horse?HorseId=HK_2024_A001">one</a>
        <a href="/horse?HorseId=HK_2024_A001">duplicate</a>
        <a href="/horse?HorseId=HK_2024_A002">two</a>
        """
    return f"<html><body><h1>{race_number} 場 (測試)</h1><p>{distance}米</p>{anchors}</body></html>"


def horse_rows(race_number=1):
    return np.asarray(
        [
            [race_number, 20240102, 1200, 1, 1, 3, 2, 1234],
            [9, 20240101, 1200, 1, 0, 4, 3, 1245],
        ],
        dtype=int,
    )


def test_imports_have_no_external_effect_under_normal_and_optimized_python(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    environment["PYTHONWARNINGS"] = "ignore"
    command = "import geturl, main"

    normal = subprocess.run(
        [sys.executable, "-c", command], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=10
    )
    optimized = subprocess.run(
        [sys.executable, "-O", "-c", command],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert normal.returncode == optimized.returncode == 0
    assert normal.stdout == optimized.stdout == ""
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "module, invocation",
    [
        ("geturl", "raise SystemExit(geturl.main(['--start-date','bad']))"),
        ("main", "raise SystemExit(main.main(['--horses','1']))"),
    ],
)
def test_invalid_inputs_fail_identically_with_python_optimization(tmp_path, module, invocation):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    environment["PYTHONWARNINGS"] = "ignore"
    code = f"import {module}; {invocation}"

    normal = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=10
    )
    optimized = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert normal.returncode == optimized.returncode == 2
    assert normal.stdout == optimized.stdout


def test_race_parser_deduplicates_links_and_validates_source_schema():
    parsed = geturl.parse_race_html(race_html(), race_url())

    assert parsed.status == geturl.RaceStatus.SUCCESS
    assert parsed.source_date == date(2024, 1, 2)
    assert parsed.venue == "ST"
    assert parsed.race_number == 1
    assert parsed.distance == 1200
    assert parsed.horse_links == (
        "https://racing.hkjc.com/horse?HorseId=HK_2024_A001",
        "https://racing.hkjc.com/horse?HorseId=HK_2024_A002",
    )

    empty = geturl.parse_race_html(race_html(links=False), race_url())
    malformed = geturl.parse_race_html(race_html(distance="unknown"), race_url())
    bad_url = geturl.parse_race_html(race_html(), "https://example.test/no-query")
    assert empty.status == geturl.RaceStatus.EMPTY_SOURCE
    assert empty.diagnostics == ("page contains no horse links",)
    assert malformed.status == geturl.RaceStatus.MALFORMED_SOURCE
    assert malformed.diagnostics == ("race distance was not found",)
    assert bad_url.status == geturl.RaceStatus.MALFORMED_SOURCE


def test_collect_race_writes_deduplicated_atomic_result_with_provenance(monkeypatch, tmp_path):
    links = [
        "https://racing.hkjc.com/horse?HorseId=HK_2024_A001&Option=1",
        "https://racing.hkjc.com/horse?HorseId=HK_2024_A002&Option=1",
    ]
    report = hoursedata.CollectionReport(
        results={
            links[0]: hoursedata.HorseParseResult(hoursedata.ParseStatus.SKIPPED, "2024_A001"),
            links[1]: hoursedata.HorseParseResult(hoursedata.ParseStatus.SKIPPED, "2024_A002"),
        },
        attempts={link: 0 for link in links},
    )
    monkeypatch.setattr(geturl, "reget", lambda *_args, **_kwargs: report)
    driver = RaceDriver(race_html())

    result = geturl.collect_race(
        race_url(),
        driver,
        horse_folder=str(tmp_path / "horses"),
        race_folder=str(tmp_path / "races"),
    )

    assert result.succeeded
    assert np.load(result.output).tolist() == ["2024_A001", "2024_A002", "1200"]
    metadata = json.loads(result.output.with_suffix(".npy.json").read_text(encoding="utf-8"))
    assert metadata["source_date"] == "2024-01-02"
    assert metadata["schema_version"] == "race-entry-v2"
    assert metadata["completion_status"] == "complete"


def test_run_collection_closes_driver_and_stops_on_empty_page(tmp_path):
    driver = RaceDriver(race_html(links=False))

    results = geturl.run_collection(
        date(2024, 1, 2),
        1,
        ["ST"],
        horse_folder=str(tmp_path / "horses"),
        race_folder=str(tmp_path / "races"),
        driver_factory=lambda: driver,
    )

    assert len(results) == 1
    assert results[0].parse_result.status == geturl.RaceStatus.EMPTY_SOURCE
    assert driver.timeout == 30
    assert driver.quit_called


def test_invalid_or_empty_array_never_replaces_known_good_output(tmp_path):
    output = tmp_path / "known.npy"
    np.save(output, np.asarray([7, 8, 9]))

    with pytest.raises(OutputValidationError, match="non-empty"):
        atomic_save_numpy(
            output,
            np.asarray([]),
            source="fixture",
            source_date="2024-01-02",
            schema_version="test-v1",
        )

    assert np.load(output).tolist() == [7, 8, 9]
    assert not output.with_suffix(".npy.json").exists()


def test_atomic_json_replaces_complete_document(tmp_path):
    output = tmp_path / "status.json"
    atomic_write_json(output, {"status": "complete", "count": 2})

    assert json.loads(output.read_text(encoding="utf-8")) == {"count": 2, "status": "complete"}
    assert not list(tmp_path.glob("*.tmp"))


def test_dataset_build_is_deterministic_and_records_status(tmp_path):
    races = tmp_path / "races"
    horses = tmp_path / "horses"
    races.mkdir()
    horses.mkdir()
    np.save(races / "02_02012024_ST_001.npy", np.asarray(["2024_A001", "2024_A002", "1200"]))
    np.save(horses / "2024_A001.npy", horse_rows())
    np.save(horses / "2024_A002.npy", horse_rows())
    first_output = tmp_path / "first.npy"
    second_output = tmp_path / "second.npy"

    first = main.build_dataset(races, horses, first_output, no_of_horses=2, required_history=1, seed=9)
    second = main.build_dataset(races, horses, second_output, no_of_horses=2, required_history=1, seed=9)

    assert first.status == second.status == "complete"
    assert first.completed_races == second.completed_races == 1
    left = np.load(first_output, allow_pickle=True)
    right = np.load(second_output, allow_pickle=True)
    assert left.shape == right.shape == (1, 4)
    for left_part, right_part in zip(left[0][:-1], right[0][:-1]):
        np.testing.assert_array_equal(left_part, right_part)
    assert left[0][-1] == right[0][-1]
    metadata = json.loads(first_output.with_suffix(".npy.json").read_text(encoding="utf-8"))
    status = json.loads(first_output.with_suffix(".status.json").read_text(encoding="utf-8"))
    assert metadata["source_date"] == "2024-01-02"
    assert metadata["schema_version"] == "model-dataset-v2"
    assert status["status"] == "complete"


def test_empty_pipeline_records_failure_without_overwriting_known_good(tmp_path):
    races = tmp_path / "races"
    horses = tmp_path / "horses"
    races.mkdir()
    horses.mkdir()
    output = tmp_path / "model.npy"
    np.save(output, np.asarray([99]))

    summary = main.build_dataset(races, horses, output, no_of_horses=2, required_history=1)

    assert summary.status == "failed"
    assert summary.output is None
    assert np.load(output).tolist() == [99]
    status = json.loads(output.with_suffix(".status.json").read_text(encoding="utf-8"))
    assert status["completion_status"] if "completion_status" in status else status["status"] == "failed"


def test_offline_metadata_backfill_preserves_legacy_payload(tmp_path):
    legacy = tmp_path / "legacy.npy"
    np.save(legacy, np.asarray([[1, 2], [3, 4]]))

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/backfill_metadata.py"),
            str(tmp_path),
            "--schema-version",
            "legacy-test-v1",
            "--source-date",
            "2024-01-02",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert completed.returncode == 0
    assert completed.stdout.strip() == "migrated=1"
    assert np.load(legacy).tolist() == [[1, 2], [3, 4]]
    metadata = json.loads(legacy.with_suffix(".npy.json").read_text(encoding="utf-8"))
    assert metadata["source_date"] == "2024-01-02"
    assert metadata["schema_version"] == "legacy-test-v1"


@pytest.mark.parametrize(
    "start, days, venues, message",
    [
        (date(2024, 1, 2), 0, ["ST"], "days must be positive"),
        (date.today().replace(year=date.today().year + 1), 1, ["ST"], "future"),
        (date(2024, 1, 2), 1, [], "venue must be ST or HV"),
        (date(2024, 1, 2), 1, ["XX"], "venue must be ST or HV"),
    ],
)
def test_collection_argument_validation(start, days, venues, message):
    with pytest.raises(ValueError, match=message):
        geturl.validate_collection_args(start, days, venues)


def test_date_and_request_identity_validation():
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        geturl.parse_date("2024-02-30")
    assert geturl.validate_collection_args(date(2024, 1, 2), 1, ["st", "ST", "hv"]) == ("ST", "HV")
    assert geturl._request_identity(race_url(venue="XX")) == (None, None, None)
    assert geturl._request_identity(race_url(race_number=21)) == (None, None, None)


def test_race_parser_reports_displayed_race_mismatch():
    parsed = geturl.parse_race_html(race_html(race_number=2), race_url(race_number=1))

    assert parsed.status == geturl.RaceStatus.MALFORMED_SOURCE
    assert parsed.diagnostics == ("displayed race number does not match source URL",)


def test_history_link_variants():
    assert geturl._all_history_link("https://example.test/horse") == "https://example.test/horse?Option=1"
    assert geturl._all_history_link("https://example.test/horse?x=1") == "https://example.test/horse?x=1&Option=1"
    assert geturl._all_history_link("https://example.test/horse?Option=3") == "https://example.test/horse?Option=3"


def test_collect_race_reports_fetch_parse_horse_and_empty_record_failures(monkeypatch, tmp_path):
    class BrokenDriver:
        def get(self, _url):
            raise TimeoutError("race timeout")

    fetched = geturl.collect_race(race_url(), BrokenDriver())
    parsed = geturl.collect_race(race_url(), RaceDriver(race_html(links=False)))
    assert fetched.parse_result.status == geturl.RaceStatus.FETCH_FAILED
    assert parsed.parse_result.status == geturl.RaceStatus.EMPTY_SOURCE

    failure = hoursedata.HorseParseResult(hoursedata.ParseStatus.FETCH_FAILED, "2024_A001")
    failed_report = hoursedata.CollectionReport({"one": failure}, {"one": 3})
    monkeypatch.setattr(geturl, "reget", lambda *_args, **_kwargs: failed_report)
    failed_horses = geturl.collect_race(race_url(), RaceDriver(race_html()), race_folder=str(tmp_path))
    assert failed_horses.diagnostics == ("one or more horse pages failed after bounded retries",)

    empty_report = hoursedata.CollectionReport(
        {"one": hoursedata.HorseParseResult(hoursedata.ParseStatus.SKIPPED, None)}, {"one": 0}
    )
    monkeypatch.setattr(geturl, "reget", lambda *_args, **_kwargs: empty_report)
    empty_horses = geturl.collect_race(race_url(), RaceDriver(race_html()), race_folder=str(tmp_path))
    assert empty_horses.diagnostics == ("no horse records were collected",)


def test_run_collection_validates_maximum_and_iterates_dates_and_venues(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="between 1 and 20"):
        geturl.run_collection(
            date(2024, 1, 2), 1, ["ST"], horse_folder=str(tmp_path), race_folder=str(tmp_path), max_races=0
        )

    collected_urls = []

    def collect(url, _driver, **_kwargs):
        collected_urls.append(url)
        parsed = geturl.parse_race_html(race_html(), url)
        return geturl.RaceCollectionResult(parsed, output=tmp_path / "race.npy")

    monkeypatch.setattr(geturl, "collect_race", collect)
    driver = RaceDriver("")
    results = geturl.run_collection(
        date(2024, 1, 2),
        2,
        ["ST", "HV"],
        horse_folder=str(tmp_path),
        race_folder=str(tmp_path),
        max_races=2,
        driver_factory=lambda: driver,
    )

    assert len(results) == len(collected_urls) == 8
    assert "RaceDate=2024/01/01" in collected_urls[-1]
    assert "Racecourse=HV" in collected_urls[-1]
    assert driver.quit_called


@pytest.mark.parametrize(
    "target,array,kwargs,message",
    [
        ("bad.bin", np.asarray([1]), {}, "extension"),
        ("bad.npy", np.asarray([1]), {"status": "failed"}, "only complete"),
        ("bad.npy", np.asarray([1]), {"source": ""}, "required"),
        ("bad.npy", np.asarray([1]), {"source_date": "20240102"}, "YYYY-MM-DD"),
        ("bad.npy", [1], {}, "non-empty"),
    ],
)
def test_atomic_output_rejects_invalid_contracts(tmp_path, target, array, kwargs, message):
    values = {"source": "fixture", "source_date": "2024-01-02", "schema_version": "test-v1"}
    values.update(kwargs)
    with pytest.raises(OutputValidationError, match=message):
        atomic_save_numpy(tmp_path / target, array, **values)


@pytest.mark.parametrize(
    "value, expected",
    [("20124", date(2024, 1, 2)), ("020124", date(2024, 1, 2)), ("2012024", date(2024, 1, 2)), ("02012024", date(2024, 1, 2))],
)
def test_supported_racing_date_formats(value, expected):
    assert main.strdate_to_date(value) == expected


def test_invalid_date_time_and_race_identity_are_named():
    with pytest.raises(main.PipelineInputError, match="invalid racing date"):
        main.strdate_to_date("not-a-date")
    with pytest.raises(main.PipelineInputError, match="finishing time"):
        main.fsecond_to_ltime(12)
    with pytest.raises(main.PipelineInputError, match="filename"):
        main._race_identity(Path("bad.npy"))
    assert main.fsecond_to_ltime(11234) == 7234


def test_horse_history_rejects_schema_missing_target_and_short_history(tmp_path):
    malformed = tmp_path / "malformed.npy"
    np.save(malformed, np.asarray([[1, 2, 3]]))
    with pytest.raises(main.PipelineInputError, match="row schema"):
        main._load_horse_history(malformed, source_date=date(2024, 1, 2), race_number=1, required_history=1)

    missing_target = tmp_path / "missing.npy"
    np.save(missing_target, np.asarray([[9, 20240101, 1200, 1, 1, 3, 2, 1234]]))
    with pytest.raises(main.PipelineInputError, match="target race"):
        main._load_horse_history(missing_target, source_date=date(2024, 1, 2), race_number=1, required_history=1)

    short = tmp_path / "short.npy"
    np.save(short, np.asarray([[1, 20240102, 1200, 1, 1, 3, 2, 1234]]))
    with pytest.raises(main.PipelineInputError, match="fewer than 1"):
        main._load_horse_history(short, source_date=date(2024, 1, 2), race_number=1, required_history=1)


def test_transform_and_dataset_input_errors_are_reported(tmp_path):
    horses = tmp_path / "horses"
    races = tmp_path / "races"
    horses.mkdir()
    races.mkdir()
    wrong_shape = races / "02_02012024_ST_001.npy"
    np.save(wrong_shape, np.asarray([["A", "B", "1200"]]))
    with pytest.raises(main.PipelineInputError, match="one-dimensional"):
        main.transform_race(wrong_shape, horses, no_of_horses=2, required_history=1, seed=0)

    np.save(wrong_shape, np.asarray(["A", "1200"]))
    with pytest.raises(main.PipelineInputError, match="expected 2 horses"):
        main.transform_race(wrong_shape, horses, no_of_horses=2, required_history=1, seed=0)

    with pytest.raises(main.PipelineInputError, match="history must be positive"):
        main.build_dataset(races, horses, tmp_path / "out.npy", no_of_horses=2, required_history=0)
    with pytest.raises(main.PipelineInputError, match="folders must exist"):
        main.build_dataset(tmp_path / "none", horses, tmp_path / "out.npy", no_of_horses=2, required_history=1)


def test_dataset_skips_duplicate_and_invalid_races_with_custom_status_path(tmp_path):
    races = tmp_path / "races"
    horses = tmp_path / "horses"
    races.mkdir()
    horses.mkdir()
    np.save(races / "02_02012024_ST_001.npy", np.asarray(["A", "B", "1200"]))
    np.save(races / "03_02012024_ST_001.npy", np.asarray(["A", "B", "C", "1200"]))
    status_path = tmp_path / "custom-status.json"

    summary = main.build_dataset(
        races, horses, tmp_path / "output.npy", no_of_horses=2, required_history=1, status_output=status_path
    )

    assert summary.status == "failed"
    assert summary.source_files == 2
    assert summary.skipped_races == 2
    assert any("No such file" in diagnostic for diagnostic in summary.diagnostics)
    assert any("duplicate race skipped" in diagnostic for diagnostic in summary.diagnostics)
    assert status_path.exists()


def test_collection_summary_and_cli_venue_default(monkeypatch, tmp_path):
    parsed = geturl.parse_race_html(race_html(), race_url())
    success = geturl.RaceCollectionResult(parsed, output=tmp_path / "race.npy")
    failure = geturl.RaceCollectionResult(parsed, diagnostics=("failed",))
    assert geturl.collection_summary([success])["completion_status"] == "complete"
    assert geturl.collection_summary([success, failure])["failed"] == 1
    assert geturl.collection_summary([])["completion_status"] == "failed"

    received_venues = []

    def run(_date, _days, venues, **_kwargs):
        received_venues.extend(venues)
        return []

    monkeypatch.setattr(geturl, "run_collection", run)
    status = tmp_path / "status.json"
    exit_code = geturl.main(["--start-date", "2024-01-02", "--venue", "HV", "--status-output", str(status)])

    assert exit_code == 1
    assert received_venues == ["HV"]
    assert json.loads(status.read_text(encoding="utf-8"))["completion_status"] == "failed"
