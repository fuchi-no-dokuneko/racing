"""Validated atomic output helpers shared by collection and transformation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


class OutputValidationError(ValueError):
    pass


def metadata_path(target: Path) -> Path:
    return target.with_suffix(target.suffix + ".json")


def _temporary_path(parent: Path, prefix: str) -> Path:
    handle, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=parent)
    os.close(handle)
    return Path(name)


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_save_numpy(
    target: str | Path,
    array: np.ndarray,
    *,
    source: str,
    source_date: str,
    schema_version: str,
    status: str = "complete",
    details: dict[str, Any] | None = None,
) -> Path:
    """Replace a valid output and its provenance without exposing partial files."""
    target = Path(target)
    if target.suffix != ".npy":
        raise OutputValidationError("target must use the .npy extension")
    if status != "complete":
        raise OutputValidationError("only complete outputs may replace known-good data")
    if not source or not source_date or not schema_version:
        raise OutputValidationError("source, source_date, and schema_version are required")
    try:
        datetime.strptime(source_date, "%Y-%m-%d")
    except ValueError as exc:
        raise OutputValidationError("source_date must use YYYY-MM-DD") from exc
    if not isinstance(array, np.ndarray) or array.size == 0:
        raise OutputValidationError("output array must be non-empty")

    target.parent.mkdir(parents=True, exist_ok=True)
    sidecar = metadata_path(target)
    data_temp = _temporary_path(target.parent, target.name + ".")
    metadata_temp = _temporary_path(target.parent, sidecar.name + ".")
    metadata = {
        "schema_version": schema_version,
        "source": source,
        "source_date": source_date,
        "completion_status": status,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "shape": list(array.shape),
    }
    if details:
        metadata["details"] = details

    try:
        with data_temp.open("wb") as output:
            np.save(output, array)
            output.flush()
            os.fsync(output.fileno())
        with metadata_temp.open("w", encoding="utf-8") as output:
            json.dump(metadata, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        data_temp.replace(target)
        metadata_temp.replace(sidecar)
        _fsync_directory(target.parent)
    finally:
        data_temp.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
    return target


def atomic_write_json(target: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(target.parent, target.name + ".")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(target)
        _fsync_directory(target.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return target
