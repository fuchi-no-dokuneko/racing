from pathlib import Path
import time

from behave import given, then, when
import numpy as np

import geturl
import main
import model_workflow
from tests.support.controlled_source import ControlledRacingSource


def _owned_driver(context):
    driver = geturl._chrome_driver()
    context.driver_processes.append(driver.service.process)
    return driver


def _all_drivers_closed(context):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if all(process.poll() is not None for process in context.driver_processes):
            return True
        time.sleep(0.05)
    return False


@given("a controlled racing source is running on IPv4 localhost")
def step_controlled_source(context):
    context.source = ControlledRacingSource().start()
    context.cleanup_controlled_source = context.source.close
    context.work = context.output_dir / "work"
    context.work.mkdir(parents=True, exist_ok=True)
    context.driver_processes = []


@when("I collect its race with real headless Chrome")
def step_collect(context):
    driver = _owned_driver(context)
    try:
        context.collection = geturl.collect_race(
            context.source.race_url,
            driver,
            horse_folder=str(context.work / "horses"),
            race_folder=str(context.work / "races"),
            horse_retries=0,
            horse_driver_factory=lambda: _owned_driver(context),
        )
        assert driver.save_screenshot(str(context.output_dir / "racing.png"))
    finally:
        driver.quit()


@then("every owned browser process is closed")
def step_drivers_closed(context):
    assert context.driver_processes
    assert _all_drivers_closed(context)


@then("captured horse records and diagnostics are stored")
def step_captured_records(context):
    assert context.collection.succeeded, context.collection.diagnostics
    assert len(list((context.work / "horses").glob("*.npy"))) == 2
    assert context.collection.output.exists()
    assert context.collection.output.with_suffix(".npy.json").exists()


@when("I transform the collected race into a model dataset")
def step_transform(context):
    context.dataset = context.work / "dataset.npy"
    context.summary = main.build_dataset(
        context.work / "races",
        context.work / "horses",
        context.dataset,
        no_of_horses=2,
        required_history=1,
        seed=0,
    )
    assert context.summary.status == "complete"


@when("I train and reload the maintained racing model")
def step_model(context):
    context.model = context.work / "model.joblib"
    model_workflow.train_model(context.dataset, context.model)
    context.first_predictions = model_workflow.predict_model(context.model, context.dataset)
    context.second_predictions = model_workflow.predict_model(context.model, context.dataset)


@then("deterministic predictions and a screenshot are recorded")
def step_evidence(context):
    np.testing.assert_array_equal(context.first_predictions, context.second_predictions)
    assert context.first_predictions.size == 1
    screenshot = context.output_dir / "racing.png"
    assert screenshot.exists() and screenshot.stat().st_size > 0
