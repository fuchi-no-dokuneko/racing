"""Run one bounded live browser parse and report source-contract changes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geturl import RaceStatus, _chrome_driver, parse_race_html


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--output", type=Path, default=Path("uat-output/live-contract.json"))
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if args.timeout <= 0 or args.timeout > 60:
        parser.error("timeout must be between 0 and 60 seconds")

    driver = None
    try:
        driver = _chrome_driver()
        driver.set_page_load_timeout(args.timeout)
        driver.get(args.url)
        result = parse_race_html(driver.page_source, args.url)
    except Exception as exc:
        payload = {"status": RaceStatus.FETCH_FAILED.value, "diagnostics": [f"{type(exc).__name__}: {exc}"]}
        exit_code = 1
    else:
        payload = asdict(result)
        payload["status"] = result.status.value
        payload["source_date"] = result.source_date.isoformat() if result.source_date else None
        exit_code = 0 if result.usable else 1
    finally:
        if driver is not None:
            driver.quit()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
