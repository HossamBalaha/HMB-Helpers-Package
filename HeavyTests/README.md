# Heavy tests — HMB Helpers Package

This folder holds the **framework-dependent** suite: tests that import PyTorch,
TensorFlow, timm, or Ultralytics and therefore dominate the runtime of a full run.

## The two lanes

| Lane | Where | Runs | Requires |
| --- | --- | --- | --- |
| Main (framework-free) | `tests/` | `make test`, bare `pytest`, the CI core subset | only the light dependencies |
| Heavy (framework-dependent) | `HeavyTests/` | `make heavy-test`, `pytest -q HeavyTests/Test_*.py` | the full `requirements.txt` stack |

The split is a hard rule for `tests/`: **no file under `tests/` may import
torch, TensorFlow, or a framework helper module at collection time**, so the
main suite always collects on a runner without the deep-learning stack. The
framework-dependent tests of the improvement and migration batches live in
`Test_Framework_Improvements.py` and `Test_Migration_Heavy.py` here.

## What ships and what runs

The test files below are included in the repository archive but are **never
executed by the main test run**:

- `pytest.ini` pins `testpaths = tests`, so a bare `pytest` never collects
  anything in here.
- CI (`ci.yml`) enumerates the framework-free test files explicitly.
- `make test` and `python -m pytest -q` run the main suite only.

Run this lane explicitly when the full `requirements.txt` stack is installed:

```bash
pytest -q HeavyTests/Test_Framework_Improvements.py HeavyTests/Test_Migration_Heavy.py
```

Most modules below degrade to *skipped* (not failed) when their framework is
missing; the two extracted files above import their frameworks at module level,
so they error rather than skip on a box without them — run them only in the
heavy lane.

The main (framework-independent) suite under `tests/` runs in seconds on a
CPU-only environment without PyTorch or TensorFlow installed:

```bash
pytest -q
```
