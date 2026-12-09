# Heavy tests — HMB Helpers Package

This folder holds the **framework-dependent** suite: tests that import PyTorch,
TensorFlow, timm, or Ultralytics and therefore dominate the runtime of a full run.

## What ships and what runs

The test files below are included in the repository archive but are **never
executed by the main test run**:

- `pytest.ini` pins `testpaths = tests`, so a bare `pytest` never collects
  anything in here.
- CI (`ci.yml`) enumerates the framework-free test files explicitly.
- `make test` and `python -m pytest -q` run the main suite only.

Run this suite explicitly when the full `requirements.txt` stack is installed:

```bash
pytest -q HeavyTests/
```

Every module below degrades to *skipped* (not failed) when its framework is
missing, so `pytest HeavyTests/` is always safe to invoke on a CPU-only box.

The main (framework-independent) suite under `tests/` runs in seconds on a
CPU-only environment without PyTorch or TensorFlow installed:

```bash
pytest -q
```
