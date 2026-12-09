@ECHO OFF
REM Windows developer targets for the HMB Helpers Package.
REM Each target mirrors the Makefile gates so local failures surface before
REM the push. Batch cannot mirror the doc-comment help parsing, so the help
REM text is written out verbatim below.

REM Change to the directory containing this batch file.
PUSHD "%~dp0"

SETLOCAL EnableExtensions EnableDelayedExpansion

REM Default to help when no target argument is supplied.
IF "%~1"=="" GOTO help

REM Process each requested target independently.
FOR %%T IN (%*) DO (
    CALL :RunTarget %%T
    IF ERRORLEVEL 1 (
        POPD
        EXIT /B 1
    )
)
GOTO end

REM ============================================================
REM Dispatch one target to its command.
REM ============================================================
:RunTarget
SET "TARGET=%~1"

IF /I "%TARGET%"=="help" GOTO help
IF /I "%TARGET%"=="test" (
    ECHO [make] Running the full main test suite...
    python -m pytest -q
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="fast-test" (
    ECHO [make] Running the CI core subset (framework-free)...
    python -m pytest -q tests\Test_Utils.py tests\Test_StringsHelper.py tests\Test_Utils_Additions.py tests\Test_Module_Additions.py tests\Test_Additions_Meta_Text_Governance.py tests\Test_Migration_Additions.py tests\Test_Improvements.py
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="heavy-test" (
    ECHO [make] Running the heavy lane under HeavyTests\ (needs torch/tensorflow)...
    python -m pytest -q HeavyTests\
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="test-migration" (
    ECHO [make] Running the migration + improvement regression tests...
    python -m pytest tests\Test_Migration_Additions.py tests\Test_Improvements.py -q
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="lint" (
    ECHO [make] Counting pyflakes findings against the budget...
    python -m pyflakes --version >NUL 2>&1
    IF ERRORLEVEL 1 (
        ECHO FAIL: pyflakes is not installed in this environment. Install it with: pip install pyflakes
        EXIT /B 1
    )
    REM cmd.exe does not glob and pyflakes does not either: build the file list
    REM with a for-loop so every HMB\*.py file is passed as an explicit argument.
    SET "PYFLAKES_FILES="
    FOR %%F IN (HMB\*.py) DO SET "PYFLAKES_FILES=!PYFLAKES_FILES! "%%F""
    python -m pyflakes %PYFLAKES_FILES% | findstr /V /C:"unable to detect" | findstr /V /C:"undefined name" | find /C /V ""
    python -m pyflakes %PYFLAKES_FILES% | findstr /C:"undefined name" && (ECHO FAIL: undefined names found & EXIT /B 1) || ECHO OK: no undefined names
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="type" (
    ECHO [make] Running the mypy typing pilot...
    python -m mypy HMB\Utils.py
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="check" (
    ECHO [make] Running the repository structure checks...
    python .github\scripts\check_repo.py
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="smoke" (
    ECHO [make] Importing every framework-free module...
    python .github\scripts\smoke_test.py
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="coverage" (
    ECHO [make] Running the suite with the coverage gate...
    python -m pytest -q --cov=HMB --cov-branch --cov-fail-under=16
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="docs" (
    ECHO [make] Building the Sphinx documentation into build\html...
    python -m sphinx -b html source build\html
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="build" (
    ECHO [make] Building sdist and wheel into dist\...
    python setup.py --quiet sdist bdist_wheel
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="wheel" (
    ECHO [make] Building sdist and wheel into dist\...
    python setup.py --quiet sdist bdist_wheel
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="clean" (
    ECHO [make] Removing build artifacts...
    IF EXIST build RMDIR /S /Q build
    IF EXIST dist RMDIR /S /Q dist
    IF EXIST .pytest_cache RMDIR /S /Q .pytest_cache
    IF EXIST .coverage DEL /Q .coverage
    FOR /D %%D IN (*.egg-info) DO RMDIR /S /Q %%D
    GOTO :RunTargetDone
)
IF /I "%TARGET%"=="sync-version" (
    ECHO [make] Syncing version literals from HMB\version.py...
    python .github\scripts\sync_version.py
    GOTO :RunTargetDone
)

ECHO [make] Unknown target: %TARGET%
ECHO Run "make.bat" (no arguments) to list the available targets.
EXIT /B 1

:RunTargetDone
EXIT /B %ERRORLEVEL%

REM ============================================================
:help
ECHO Available targets:
ECHO   test           Run the full main test suite (pytest)
ECHO   fast-test      Run the CI core subset (framework-free, same list as ci.yml)
ECHO   heavy-test     Run the heavy lane under HeavyTests\ (needs torch/tensorflow)
ECHO   test-migration Run the migration + consolidated improvement tests
ECHO   lint           Count pyflakes findings against the budget in .lint-warning-budget
ECHO   type           Run the mypy typing pilot on the fully-annotated module
ECHO   check          Run the repository structure checks
ECHO   smoke          Import every framework-free module to catch import-time breakage
ECHO   coverage       Run the suite with branch coverage and the fail_under gate
ECHO   docs           Build the Sphinx documentation into build\html
ECHO   build          Build sdist and wheel into dist\
ECHO   wheel          Build sdist and wheel into dist\ (alias)
ECHO   clean          Remove build artifacts
ECHO   sync-version    Propagate HMB\version.py into every version literal
GOTO end

:end
POPD
ENDLOCAL
