"""Build a deterministic model dataset from collected racing files."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
import random
import re

import numpy as np

from pipeline_io import atomic_save_numpy, atomic_write_json


RACE_FILE = re.compile(
    r"^(?P<count>\d{2})_(?P<date>\d{8})_(?P<venue>ST|HV)_(?P<race>\d{3})\.npy$"
)


class PipelineInputError(ValueError):
    pass


@dataclass(frozen=True)
class PipelineSummary:
    status: str
    source_files: int
    completed_races: int
    skipped_races: int
    diagnostics: tuple[str, ...]
    output: str | None


def strdate_to_date(value: object) -> date:
    text = str(value).strip()
    formats = []
    if len(text) == 8 and text[:4].isdigit() and int(text[:4]) >= 1900:
        formats.append("%Y%m%d")
    if len(text) in {5, 6}:
        text = text.zfill(6)
        formats.append("%d%m%y")
    elif len(text) in {7, 8}:
        text = text.zfill(8)
        formats.append("%d%m%Y")
    for format_string in formats:
        try:
            return datetime.strptime(text, format_string).date()
        except ValueError:
            continue
    raise PipelineInputError(f"invalid racing date: {value!r}")


def fsecond_to_ltime(value: object) -> int:
    text = str(int(value))
    if len(text) < 4 or len(text) > 5:
        raise PipelineInputError(f"invalid finishing time: {value!r}")
    return int(text[-4:]) + (int(text[0]) * 6000 if len(text) == 5 else 0)


def _race_identity(path: Path) -> tuple[int, date, str, int]:
    match = RACE_FILE.match(path.name)
    if match is None:
        raise PipelineInputError("race filename does not match NN_DDMMYYYY_VV_RRR.npy")
    return (
        int(match.group("count")),
        datetime.strptime(match.group("date"), "%d%m%Y").date(),
        match.group("venue"),
        int(match.group("race")),
    )


def _load_horse_history(
    path: Path,
    *,
    source_date: date,
    race_number: int,
    required_history: int,
) -> np.ndarray:
    rows = np.load(path, allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != 8:
        raise PipelineInputError(f"{path.name}: expected row schema (*, 8), got {rows.shape}")

    valid_rows = []
    target_found = False
    for row in rows:
        if np.array_equal(row, np.zeros(8, dtype=int)):
            continue
        if any(int(row[index]) == 0 for index in (0, 1, 2, 5, 6, 7)):
            continue
        row_date = strdate_to_date(row[1])
        if int(row[0]) == race_number and row_date == source_date:
            target_found = True
        elif row_date < source_date:
            valid_rows.append((row_date, row.copy()))

    if not target_found:
        raise PipelineInputError(f"{path.name}: target race was not found")
    valid_rows.sort(key=lambda item: item[0], reverse=True)
    if len(valid_rows) < required_history:
        raise PipelineInputError(f"{path.name}: fewer than {required_history} prior rows")

    output = []
    for row_date, row in valid_rows[:required_history]:
        row[1] = (row_date - source_date).days
        row[7] = fsecond_to_ltime(row[7])
        output.append(row)
    return np.asarray(output, dtype=int)


def transform_race(
    race_file: Path,
    data_folder: Path,
    *,
    no_of_horses: int,
    required_history: int,
    seed: int,
) -> list[object]:
    declared_count, source_date, _venue, race_number = _race_identity(race_file)
    race = np.load(race_file, allow_pickle=False)
    if race.ndim != 1:
        raise PipelineInputError(f"{race_file.name}: race schema must be one-dimensional")
    if declared_count != no_of_horses or len(race) != no_of_horses + 1:
        raise PipelineInputError(f"{race_file.name}: expected {no_of_horses} horses plus distance")

    histories = []
    for horse_id in race[:-1]:
        history = _load_horse_history(
            data_folder / f"{horse_id}.npy",
            source_date=source_date,
            race_number=race_number,
            required_history=required_history,
        )
        histories.append(history)

    order = list(range(no_of_horses))
    random.Random(f"{seed}:{race_file.name}").shuffle(order)
    shuffled = [histories[index] for index in order]
    winner_index = order.index(1)
    distance = int(race[-1])
    distance_block = np.full((required_history, 8), distance, dtype=int)
    return [*shuffled, distance_block, winner_index]


def build_dataset(
    race_folder: str | Path,
    data_folder: str | Path,
    output: str | Path,
    *,
    no_of_horses: int = 12,
    required_history: int = 3,
    seed: int = 0,
    status_output: str | Path | None = None,
) -> PipelineSummary:
    if no_of_horses < 2:
        raise PipelineInputError("number of horses must be at least two")
    if required_history <= 0:
        raise PipelineInputError("required history must be positive")

    race_folder = Path(race_folder)
    data_folder = Path(data_folder)
    output = Path(output)
    if not race_folder.is_dir() or not data_folder.is_dir():
        raise PipelineInputError("race and horse data folders must exist")

    candidates = sorted(path for path in race_folder.glob("*.npy") if RACE_FILE.match(path.name))
    seen = set()
    samples = []
    source_dates = []
    diagnostics = []
    for race_file in candidates:
        try:
            identity = _race_identity(race_file)[1:]
            if identity in seen:
                diagnostics.append(f"{race_file.name}: duplicate race skipped")
                continue
            seen.add(identity)
            samples.append(
                transform_race(
                    race_file,
                    data_folder,
                    no_of_horses=no_of_horses,
                    required_history=required_history,
                    seed=seed,
                )
            )
            source_dates.append(identity[0])
        except (OSError, PipelineInputError, ValueError) as exc:
            diagnostics.append(f"{race_file.name}: {exc}")

    if samples:
        dataset = np.empty((len(samples), no_of_horses + 2), dtype=object)
        for row_index, sample in enumerate(samples):
            dataset[row_index, :] = sample
        atomic_save_numpy(
            output,
            dataset,
            source=str(race_folder),
            source_date=max(source_dates).isoformat(),
            schema_version="model-dataset-v2",
            details={
                "no_of_horses": no_of_horses,
                "required_history": required_history,
                "seed": seed,
                "oldest_source_date": min(source_dates).isoformat(),
            },
        )

    summary = PipelineSummary(
        status="complete" if samples else "failed",
        source_files=len(candidates),
        completed_races=len(samples),
        skipped_races=len(candidates) - len(samples),
        diagnostics=tuple(diagnostics),
        output=str(output) if samples else None,
    )
    summary_path = Path(status_output) if status_output else output.with_suffix(".status.json")
    atomic_write_json(summary_path, asdict(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a validated racing model dataset")
    parser.add_argument("--race-folder", default="race2")
    parser.add_argument("--data-folder", default="data3")
    parser.add_argument("--output", default="12_3_F.npy")
    parser.add_argument("--horses", type=int, default=12)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = build_dataset(
            args.race_folder,
            args.data_folder,
            args.output,
            no_of_horses=args.horses,
            required_history=args.history,
            seed=args.seed,
        )
    except PipelineInputError as exc:
        print(f"invalid input: {exc}")
        return 2
    print(
        f"status={summary.status} completed={summary.completed_races} "
        f"skipped={summary.skipped_races}"
    )
    return 0 if summary.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
