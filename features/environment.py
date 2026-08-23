"""Behave lifecycle and generic Sonar report output."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from xml.etree import ElementTree

from behave.model_core import Status

from pipeline_io import atomic_write_json


def before_all(context):
    context.started_at = datetime.now(timezone.utc)
    context.scenario_reports = []
    context.output_dir = Path(os.environ.get("UAT_OUTPUT_DIR", "uat-output"))
    context.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(context.output_dir / "work", ignore_errors=True)


def before_scenario(context, _scenario):
    context.scenario_started = time.monotonic()


def after_scenario(context, scenario):
    cleanup = getattr(context, "cleanup_controlled_source", None)
    if cleanup is not None:
        cleanup()
    context.scenario_reports.append(
        {
            "name": scenario.name,
            "passed": scenario.status == Status.passed,
            "duration_seconds": round(time.monotonic() - context.scenario_started, 3),
            "diagnostics": [str(step.exception) for step in scenario.steps if step.exception],
        }
    )


def after_all(context):
    finished_at = datetime.now(timezone.utc)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    overall = bool(context.scenario_reports) and all(item["passed"] for item in context.scenario_reports)
    checklist = {
        "repository": "racing",
        "commit": commit,
        "started_at": context.started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "overall": overall,
        "scenarios": context.scenario_reports,
    }
    atomic_write_json(context.output_dir / "checklist.json", checklist)

    executions = ElementTree.Element("testExecutions", version="1")
    file_node = ElementTree.SubElement(executions, "file", path="features/daily_racing.feature")
    for report in context.scenario_reports:
        case = ElementTree.SubElement(
            file_node,
            "testCase",
            name=report["name"],
            duration=str(int(report["duration_seconds"] * 1000)),
        )
        if not report["passed"]:
            ElementTree.SubElement(case, "failure", message="; ".join(report["diagnostics"]))
    descriptor, temporary_name = tempfile.mkstemp(prefix="sonar-test-", suffix=".xml", dir=context.output_dir)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        ElementTree.ElementTree(executions).write(temporary, encoding="utf-8", xml_declaration=True)
        temporary.replace(context.output_dir / "sonar-test-execution.xml")
    finally:
        temporary.unlink(missing_ok=True)
