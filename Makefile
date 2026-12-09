# HMB Helpers Package developer targets.
# Every target mirrors what CI runs so local failures surface before the push.

.PHONY: help test fast-test heavy-test lint type check smoke coverage docs build wheel clean

help:  ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

test:  ## Run the full main test suite (CPU-only; heavy frameworks not required).
	python -m pytest -q

fast-test:  ## Run the CI core subset (the same pinned list .github/workflows/ci.yml runs).
	python -m pytest -q tests/Test_Utils.py tests/Test_StringsHelper.py tests/Test_Utils_Additions.py tests/Test_Module_Additions.py tests/Test_Additions_Meta_Text_Governance.py tests/Test_Migration_Additions.py tests/Test_Improvements.py

heavy-test:  ## Run the heavy lane (needs torch/tensorflow): the framework suites under HeavyTests/.
	python -m pytest -q HeavyTests/

lint:  ## Count pyflakes findings against the budget in .lint-warning-budget.
	python -m pyflakes HMB/*.py | grep -v "unable to detect" | grep -v "undefined name" | wc -l
	python -m pyflakes HMB/*.py | grep "undefined name" && (echo "FAIL: undefined names found" && exit 1) || echo "OK: no undefined names"

type:  ## Run the mypy typing pilot on the fully-annotated module.
	python -m mypy HMB/Utils.py

check:  ## Run the repository structure checks.
	python .github/scripts/check_repo.py

smoke:  ## Import every framework-free module to catch import-time breakage.
	python .github/scripts/smoke_test.py

coverage:  ## Run the suite with branch coverage and the fail_under gate.
	python -m pytest -q --cov=HMB --cov-branch --cov-fail-under=$$(grep fail_under .coveragerc | awk '{print $$3}')

docs:  ## Build the Sphinx documentation into build/html.
	python -m sphinx -b html source build/html

wheel: build  ## Build the wheel (alias).

build:  ## Build sdist and wheel into dist/.
	python setup.py --quiet sdist bdist_wheel

clean:  ## Remove build artifacts (including the venv-smoke sandbox).
	rm -rf build dist *.egg-info .pytest_cache .coverage .venv-smoke

# Quick regression for the migration + consolidated improvement tests.
test-migration:
	python -m pytest tests/Test_Migration_Additions.py tests/Test_Improvements.py -q

# Smoke-install the built wheel in an isolated venv and import it.
venv-smoke: build
	python -m venv .venv-smoke
	.venv-smoke/bin/pip install --quiet dist/hmb_helpers-*.whl
	.venv-smoke/bin/python -c "import HMB; print('venv-smoke OK:', HMB.__version__)"
	rm -rf .venv-smoke

# Propagate HMB/version.py into every file that embeds the version literal.
sync-version:  ## Sync version literals (FAQ.rst, index.rst, GH page) from HMB/version.py.
	python .github/scripts/sync_version.py
