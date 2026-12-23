<!--
CONTRIBUTING.md for HMB-Helpers-Package
This file provides clear, practical instructions for contributors: how to report issues, set up a
development environment on Windows (cmd.exe) or POSIX systems, run tests, follow code style, and
submit pull requests.
-->

# Contributing to HMB-Helpers-Package

Thank you for your interest in improving HMB-Helpers-Package! This document explains how to report
issues, propose changes, run the project locally, and submit pull requests so maintainers can
review and merge your work quickly.

---

## Table of Contents

- [Getting started (quick setup)](#getting-started-quick-setup)
- [Development environment](#development-environment)
- [Running tests](#running-tests)
- [Linting and static checks](#linting-and-static-checks)
- [Documentation and examples](#documentation-and-examples)
- [How to contribute (issues & pull requests)](#how-to-contribute-issues--pull-requests)
- [Pull request checklist](#pull-request-checklist)
- [Code style, commit messages & branching](#code-style-commit-messages--branching)
- [Releasing and versioning](#releasing-and-versioning)
- [Reporting security issues](#reporting-security-issues)
- [Contact](#contact)

---

## Getting started (quick setup)

1. Fork the repository on GitHub and clone your fork locally.
2. Create and switch to a feature branch:

```bat
git checkout -b feature/my-awesome-change
```

3. Install a development environment (see next section).

## Development environment

This project supports development on Windows using `cmd.exe` (the repository includes `make.bat`) and
POSIX systems. The easiest way to get a development environment is with a virtual environment.

Recommended steps (Windows cmd.exe):

```bat
:: Clone your fork
git clone https://github.com/<your-user>/HMB-Helpers-Package.git
cd HMB-Helpers-Package

:: Create a venv and activate it (Windows)
python -m venv .venv
.venv\Scripts\activate

:: Install development extras
pip install -e ".[dev]"

:: (Optional) Install all extras if you need the full stack
pip install -e ".[all]"
```

POSIX (bash) alternative:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Notes:

- The project `setup.py` defines extras groups like `pytorch`, `pdf`, `nlp`, `dev`, and `all`.
- Many optional dependencies are large (PyTorch, TensorFlow, etc.) — install only what you need.

## Development workflow at a glance

Every routine task has a single command. On Windows use `make.bat <target>` (or copy the command from the table); on macOS/Linux use `make <target>`.

| Command | What it runs | When to use it |
|---|---|---|
| `make test` | Full main suite (`python -m pytest -q`) | Before every push |
| `make fast-test` | The CI core subset (pinned file list) | Quick feedback while editing |
| `make heavy-test` | The framework lane (`HeavyTests/`) | After touching PyTorch/TF modules |
| `make lint` | Pyflakes undefined-name gate + warning budget | After any import or symbol change |
| `make type` | mypy typing pilot (five annotated modules) | After editing the utility modules |
| `make check` | Repository structure checks (counts, freshness gates) | After touching docs, tests, or site files |
| `make smoke` | Import every framework-free module | After adding or moving modules |
| `make coverage` | Main suite with branch coverage gate | Before a release |
| `make docs` | Sphinx build into `build/html` | After docstring or guide changes |
| `make build` | sdist + wheel into `dist/` | Before publishing |
| `make sync-version` | Propagate `HMB/version.py` into every embedded literal | After bumping the version |

```mermaid
flowchart LR
    A["Edit code"] --> B["make fast-test"]
    B --> C{"Framework code touched?"}
    C -- Yes --> D["make heavy-test"]
    C -- No --> E["make lint"]
    D --> E
    E --> F["make check + make smoke"]
    F --> G["make docs still builds"]
    G --> H["Open pull request"]
    H --> I["CI runs the same gates"]
    I --> J["Merge"]
```

## Running tests

Unit tests live under `tests/`. There are two supported ways to run tests:

- Using the bundled test runner (portable):

```bat
:: From repository root (Windows)
python tests/run_tests.py

:: Run a specific test file
python tests/run_tests.py Test_ImagesHelper.py
```

- Using pytest (recommended for contributors with pytest installed):

```bat
pytest -q
pytest -q tests/Test_ImagesHelper.py
```

If you added or modified functionality, include unit tests that exercise new behavior. Aim for
deterministic tests that run quickly and do not require GPU by default.

## Linting and static checks

This project includes recommended dev tools in the `dev` extra: `black`, `flake8`, and `mypy`.
Run them before submitting a PR.

Format with Black:

```bat
black .
```

Run flake8:

```bat
flake8 HMB tests
```

Run mypy (type checks):

```bat
mypy HMB
```

If you prefer, run these as part of a pre-commit hook (not provided by default) or integrate them
with your editor/IDE.

## Documentation and examples

- Documentation source is under `source/`. Build docs locally with Sphinx.

Windows (cmd.exe):

```bat
make.bat docs
:: Output will be in build\html\
```

POSIX (from the repository root):

```bash
make docs
```

- Examples live under `HMB/Examples`. Use the platform wrapper scripts in
  `HMB/Examples/BAT Files` (Windows) and `HMB/Examples/SH Files` (POSIX) to run platform-specific
  scenarios. You can also run individual Python example files directly.

## How to contribute (issues & pull requests)

1. Open an issue to discuss large or design-changing work before implementing it. For small bugfixes
   or documentation edits you can open a PR directly.
2. Fork, create a branch, implement changes, add tests and documentation updates.
3. Run the test and linting suite locally and ensure all checks pass.
4. Push your branch and open a pull request against `main` (or the default branch).

When opening an issue or PR, include:

- A clear and descriptive title
- A short summary of the problem or feature
- Steps to reproduce (for bugs) and expected vs actual behavior
- The platform and Python version used
- Any screenshots, stack traces, or minimal reproducible examples

## Pull request checklist

Before marking your PR as ready for review, ensure the following:

- [ ] The change addresses a single logical set of functionality (avoid huge mixed PRs)
- [ ] All new and existing tests pass (run `pytest` or the test runner)
- [ ] New code includes unit tests and docstrings
- [ ] Documentation (`.rst` or README) updated when behavior or public API changes
- [ ] Code formatted with `black` and checked with `flake8` / `mypy` as appropriate
- [ ] Commit messages are clear and follow the project's commit style (see below)
- [ ] CI checks (if present) are green

Maintainers may request changes — please address review comments and push updates to the same branch.

## Code style, commit messages & branching

- Follow PEP 8 for Python style. Use `black` to auto-format code.
- Keep functions and classes small and focused; add docstrings for public APIs following NumPy or
  Google style (the codebase primarily uses docstrings in module files).
- Type hints are appreciated; add them when modifying public APIs.

Branch naming recommendations:

- `feature/<short-description>`
- `fix/<short-description>`
- `docs/<short-description>`
- `test/<short-description>`

Commit message guidance (keep them informative):

```
<type>(<scope>): <short summary>

Longer description, if necessary. Explain why the change was made and
mention any backwards incompatible changes.

Examples of <type>: feat, fix, docs, style, refactor, test, chore
```

## Releasing and versioning

Releases are managed in `setup.py` (version string). If you are a maintainer preparing a release,
update the version in `setup.py`, update `CHANGELOG.md` (if you maintain one), and create a GitHub
release with the appropriate tag.

If you are a contributor, do not modify the package version; open a PR against the `main` branch and
the maintainer will manage releases.

## Reporting security issues

If you discover a security vulnerability, please do not open a public issue. Contact the maintainer
directly at h3ossam@gmail.com and include sufficient detail to reproduce and mitigate the issue. The
maintainer will coordinate a fix and disclosure timeline.

## Contact

For questions, bug reports, or contribution help:

- Open an issue on GitHub: https://github.com/HossamBalaha/HMB-Helpers-Package/issues
- Email: h3ossam@gmail.com

Thanks for contributing — we look forward to your improvements!

## Repository Health Contracts

### Lint warning budget (`.lint-warning-budget`)

`python -m pyflakes HMB/*.py` must never report an `undefined name` (those are latent
runtime crashes and always fail CI). Every other finding category counts against the
number on the last line of `.lint-warning-budget` — currently 133, down from the 331
baseline recorded at the v0.6.0 release. The number may only move DOWN: fix findings,
re-count with `python -m pyflakes HMB/*.py | grep -v 'unable to detect' | wc -l`, and lower
the number in the same change. Raising it requires explicit justification in the PR.

### `.github/scripts/check_repo.py` and `.github/scripts/smoke_test.py`

CI runs two repository-local verification scripts before the test suite:
`check_repo.py` validates structural invariants (version strings in sync across
`setup.py`, `HMB/version.py`, `CITATION.cff`, and the docs; module counts; registry
consistency), and `smoke_test.py` imports every framework-free module to catch
import-time regressions early. Run them locally before pushing:

```bash
python .github/scripts/check_repo.py && python .github/scripts/smoke_test.py
```

### Heavy tests policy

The main suite under `tests/` must keep collecting on a CPU-only environment
without PyTorch or TensorFlow — **no test file under `tests/` may import torch,
TensorFlow, or a framework helper module at module level.** Framework-dependent
tests go into the shipped `HeavyTests/` lane (see `HeavyTests/README.md`):
either a dedicated `HeavyTests/Test_*.py` file, or use `@unittest.skipUnless`
guards like the torch-gated classes in `tests/Test_Module_Coverage.py`.

### Typing pilot (`mypy`)

The core utility modules
(`LoggingHelper`, `FileSystemHelper`, `NumericHelper`, `CollectionsHelper`, and
`TimingHelper`) are fully annotated and must stay mypy-clean:
`python -m mypy HMB/LoggingHelper.py HMB/FileSystemHelper.py HMB/NumericHelper.py HMB/CollectionsHelper.py HMB/TimingHelper.py` reports no issues. New code in these
modules requires type hints; other modules stay unchecked until they are migrated
(see `mypy.ini`).

### Verbosity API

`HMB.LoggingHelper.SetVerbosity(0|1|2)` controls all package console output routed through
`fprint`. The default (1) matches the historical behavior exactly; tests that assert
on output can silence the package with `SetVerbosity(0)`.

## Typing pilot (mypy)

The utility modules (`LoggingHelper`, `FileSystemHelper`, `NumericHelper`,
`CollectionsHelper`, `TimingHelper`) are the typing pilot: they are fully
annotated and pass mypy with zero findings (`mypy.ini` pins the configuration).
New code in the
pilot modules must keep that bar — annotate new functions and run
`make type` before pushing. Other modules are annotated opportunistically;
`mypy` findings there do not block CI yet, but do not introduce new ones.
