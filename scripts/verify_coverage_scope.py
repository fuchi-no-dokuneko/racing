"""Fail when a maintained module is absent from coverage and Sonar ownership."""

from pathlib import Path


def main() -> int:
    maintained = {
        line.strip() for line in Path("MAINTAINED_MODULES.txt").read_text(encoding="utf-8").splitlines() if line.strip()
    }
    coverage = Path(".coveragerc").read_text(encoding="utf-8")
    sonar = Path("sonar-project.properties").read_text(encoding="utf-8")
    missing = [path for path in maintained if path.removesuffix(".py") not in coverage or path not in sonar]
    if missing:
        raise SystemExit(f"maintained modules missing from quality ownership: {', '.join(sorted(missing))}")
    print(f"maintained_modules={len(maintained)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
