# Quality and acceptance gates

`MAINTAINED_MODULES.txt` owns the code measured by coverage and Sonar. CI runs every
unit, parser, NumPy, scikit-learn, real-browser integration, and Gherkin acceptance
test before the Sonar quality gate. Coverage fails below 95 percent.

Run locally:

```bash
python -m pytest -m "not live" --cov --cov-report=term-missing
python -m behave --dry-run --no-skipped
UAT_OUTPUT_DIR=uat-output python -m behave --no-capture
```

The UAT writes `checklist.json`, `sonar-test-execution.xml`, and `racing.png` with
repository, commit, timestamps, boolean scenario results, and diagnostics. The live
contract workflow is isolated and bounded. Set repository variable
`HKJC_LIVE_CONTRACT_URL` only when scheduled access to that source is permitted; a
manual dispatch can instead provide one approved URL.
