"""Offline metadata backfill for legacy racing .npy files."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline_io import atomic_save_numpy, metadata_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--schema-version", required=True)
    parser.add_argument("--source-date", default=date.today().isoformat())
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("folder must exist")

    migrated = 0
    for path in sorted(args.folder.glob("*.npy")):
        if metadata_path(path).exists():
            continue
        array = np.load(path, allow_pickle=True)
        atomic_save_numpy(
            path,
            array,
            source=f"legacy:{path.name}",
            source_date=args.source_date,
            schema_version=args.schema_version,
            details={"migration": "offline-backfill"},
        )
        migrated += 1
    print(f"migrated={migrated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
