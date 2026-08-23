import json
from pathlib import Path
import time

import numpy as np
import pytest

import geturl
import hoursedata
import main
import model_workflow
from tests.support.controlled_source import ControlledRacingSource


def model_dataset():
    dataset = np.empty((2, 4), dtype=object)
    dataset[0] = [np.full((1, 8), 1), np.full((1, 8), 2), np.full((1, 8), 1200), 0]
    dataset[1] = [np.full((1, 8), 4), np.full((1, 8), 3), np.full((1, 8), 1400), 1]
    return dataset


def test_real_model_artifact_round_trip_is_deterministic(tmp_path):
    dataset_path = tmp_path / "dataset.npy"
    model_path = tmp_path / "model.joblib"
    np.save(dataset_path, model_dataset())

    model_workflow.train_model(dataset_path, model_path)
    first = model_workflow.predict_model(model_path, dataset_path)
    second = model_workflow.predict_model(model_path, dataset_path)

    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(second, first)
    metadata = json.loads(model_path.with_suffix(".joblib.json").read_text(encoding="utf-8"))
    assert metadata == {
        "completion_status": "complete",
        "feature_count": 24,
        "random_state": 0,
        "schema_version": "racing-tree-v1",
        "training_rows": 2,
    }


@pytest.mark.parametrize(
    "dataset, message",
    [
        (np.empty((0, 4), dtype=object), "dataset must contain"),
        (np.asarray([[np.asarray([float("nan")]), [], [], 0]], dtype=object), "finite numbers"),
    ],
)
def test_model_rejects_invalid_real_arrays(dataset, message):
    with pytest.raises(model_workflow.ModelInputError, match=message):
        model_workflow.dataset_to_xy(dataset)


def _owned_driver(processes):
    driver = geturl._chrome_driver()
    processes.append(driver.service.process)
    return driver


def _wait_for_processes(processes):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(process.poll() is None for process in processes):
        time.sleep(0.05)
    return all(process.poll() is not None for process in processes)


@pytest.mark.browser
def test_real_browser_collects_controlled_source_and_closes_processes(tmp_path):
    processes = []
    with ControlledRacingSource() as source:
        driver = _owned_driver(processes)
        try:
            result = geturl.collect_race(
                source.race_url,
                driver,
                horse_folder=str(tmp_path / "horses"),
                race_folder=str(tmp_path / "races"),
                horse_retries=0,
                horse_driver_factory=lambda: _owned_driver(processes),
            )
        finally:
            driver.quit()

    assert result.succeeded, result.diagnostics
    assert len(list((tmp_path / "horses").glob("*.npy"))) == 2
    assert np.load(result.output).tolist() == ["2024_A001", "2024_A002", "1200"]
    assert _wait_for_processes(processes)


@pytest.mark.browser
def test_real_browser_failure_is_bounded_and_closes_processes(tmp_path):
    processes = []
    url = "not-a-valid-navigation-url?HorseId=HK_2024_A001"

    report = hoursedata.reget(
        [url],
        1,
        foder=str(tmp_path),
        driver_factory=lambda: _owned_driver(processes),
        page_load_timeout=3,
    )

    assert report.attempts[url] == 2
    assert report.results[url].status == hoursedata.ParseStatus.FETCH_FAILED
    assert len(processes) == 2
    assert _wait_for_processes(processes)


def test_transformed_fixture_runs_through_real_model(tmp_path):
    races = tmp_path / "races"
    horses = tmp_path / "horses"
    races.mkdir()
    horses.mkdir()
    np.save(races / "02_02012024_ST_001.npy", np.asarray(["2024_A001", "2024_A002", "1200"]))
    rows = np.asarray(
        [[1, 20240102, 1200, 1, 1, 3, 2, 1234], [9, 20240101, 1200, 1, 0, 4, 3, 1245]]
    )
    np.save(horses / "2024_A001.npy", rows)
    np.save(horses / "2024_A002.npy", rows)
    dataset = tmp_path / "dataset.npy"
    model = tmp_path / "model.joblib"

    summary = main.build_dataset(races, horses, dataset, no_of_horses=2, required_history=1)
    model_workflow.train_model(dataset, model)
    predictions = model_workflow.predict_model(model, dataset)

    assert summary.status == "complete"
    assert predictions.tolist() == [int(np.load(dataset, allow_pickle=True)[0, -1])]
