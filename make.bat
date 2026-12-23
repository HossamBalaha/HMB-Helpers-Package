@ECHO OFF
REM Windows developer targets for the HMB Helpers Package.
REM Each target mirrors the Makefile gates so local failures surface before
REM the push. This file uses pure label-based dispatch (no parenthesized IF
REM blocks around command sequences and no ellipsis tokens in ECHO
REM text) because cmd.exe parses those blocks up front and can abort the
REM whole script with "was unexpected at this time" before any target banner
REM prints. The help text is written out verbatim below.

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
IF /I "%TARGET%"=="test" GOTO test
IF /I "%TARGET%"=="fast-test" GOTO fast-test
IF /I "%TARGET%"=="heavy-test" GOTO heavy-test
IF /I "%TARGET%"=="test-migration" GOTO test-migration
IF /I "%TARGET%"=="lint" GOTO lint
IF /I "%TARGET%"=="type" GOTO type
IF /I "%TARGET%"=="check" GOTO check
IF /I "%TARGET%"=="smoke" GOTO smoke
IF /I "%TARGET%"=="coverage" GOTO coverage
IF /I "%TARGET%"=="docs" GOTO docs
IF /I "%TARGET%"=="build" GOTO build
IF /I "%TARGET%"=="wheel" GOTO build
IF /I "%TARGET%"=="clean" GOTO clean
IF /I "%TARGET%"=="sync-version" GOTO sync-version

ECHO [make] Unknown target: %TARGET%
ECHO Run "make.bat" with no arguments to list the available targets.
EXIT /B 1

:test
ECHO [make] Running the full main test suite
python -m pytest -q
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:fast-test
ECHO [make] Running the CI core subset (framework-free)
python -m pytest -q tests\Test_Utils.py tests\Test_StringsHelper.py tests\Test_Utils_Additions.py tests\Test_Module_Additions.py tests\Test_Additions_Meta_Text_Governance.py tests\Test_Migration_Additions.py tests\Test_Improvements.py
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:heavy-test
ECHO [make] Running the heavy lane under HeavyTests (needs torch/tensorflow)
python -m pytest -q HeavyTests\
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:test-migration
ECHO [make] Running the migration and improvement regression tests
python -m pytest tests\Test_Migration_Additions.py tests\Test_Improvements.py -q
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:lint
ECHO [make] Counting pyflakes findings against the budget
python -m pyflakes --version >NUL 2>&1
IF ERRORLEVEL 1 (
    ECHO FAIL: pyflakes is not installed in this environment. Install it with: pip install pyflakes
    EXIT /B 1
)
REM cmd.exe does not glob and pyflakes does not either: build the file list
REM with a for-loop so every HMB py file is passed as an explicit argument.
SET "PYFLAKES_FILES="
FOR %%F IN (HMB\*.py) DO SET "PYFLAKES_FILES=!PYFLAKES_FILES! %%F"
REM Undefined-name hard gate: identical contract to the CI job. The
REM "unable to detect" filter MUST run first because star-import lines are
REM reported as "may be undefined, or defined from star imports" and the
REM "unable to detect undefined names" phrasing of tf.keras/typed-literal
REM imports would otherwise false-fail the gate.
REM findstr semantics: exit code 0 = at least one match printed, 1 = no match.
REM So ERRORLEVEL 1 means NO undefined names were found (the pass case); the
REM gate fails only when a line IS printed. The previous inverted check
REM failed the build exactly when the source tree was clean.
python -m pyflakes %PYFLAKES_FILES% 2>NUL | findstr /V /C:"unable to detect" | findstr /C:"undefined name" >NUL
IF ERRORLEVEL 1 GOTO lint-budget
GOTO lint-names-found

:lint-names-found
ECHO FAIL: undefined names found (latent runtime crashes)
python -m pyflakes %PYFLAKES_FILES% 2>NUL | findstr /V /C:"unable to detect" | findstr /C:"undefined name"
EXIT /B 1

:lint-budget
REM Budget ratchet: the non-undefined-name count may never exceed the last
REM plain number line of .lint-warning-budget (same file CI reads).
SET "BUDGET="
FOR /F "usebackq delims=" %%L IN (.lint-warning-budget) DO (
    SET "RAW=%%L"
    SET "TRIM=!RAW: =!"
    SET "FIRST=!TRIM:~0,1!"
    IF NOT "!FIRST!"=="#" IF NOT "!FIRST!"=="" IF NOT DEFINED BUDGET SET "BUDGET=!RAW!"
)
FOR /F "usebackq delims=" %%L IN (.lint-warning-budget) DO (
    SET "RAW=%%L"
    SET "FIRST=!RAW:~0,1!"
    IF NOT "!FIRST!"=="#" SET "BUDGET=!RAW!"
)
ECHO Budget: !BUDGET!
REM find /C /V "" prints the line count; its exit code is 0 when at least
REM one line is counted and 1 when the count is zero. Zero findings must
REM PASS the budget check, so the printed count is captured into FINDINGS
REM and compared with a label-based GOTO (no parenthesized block, per the
REM file header contract; the previous exit-code check failed on a
REM zero-finding tree).
SET "FINDINGS=0"
FOR /F "usebackq delims=" %%C IN (`python -m pyflakes %PYFLAKES_FILES% 2^>NUL ^| findstr /V /C:"unable to detect" ^| findstr /V /C:"undefined name" ^| find /C /V ""`) DO SET "FINDINGS=%%C"
ECHO Findings: !FINDINGS! against budget: !BUDGET!
IF !FINDINGS! GTR !BUDGET! GOTO lint-budget-fail
ECHO OK: no undefined names and findings within budget
GOTO :RunTargetDone

:lint-budget-fail
ECHO FAIL: lint findings !FINDINGS! exceed the budget !BUDGET!
EXIT /B 1
ECHO OK: no undefined names and findings within budget
GOTO :RunTargetDone

:type
ECHO [make] Running the mypy typing pilot
python -m mypy HMB\LoggingHelper.py HMB\FileSystemHelper.py HMB\NumericHelper.py HMB\CollectionsHelper.py HMB\TimingHelper.py
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:check
ECHO [make] Running the repository structure checks
python .github\scripts\check_repo.py
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:smoke
ECHO [make] Importing every framework-free module
python .github\scripts\smoke_test.py
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:coverage
ECHO [make] Running the suite with the coverage gate
python -m pytest -q --cov=HMB --cov-branch --cov-fail-under=16
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:docs
ECHO [make] Building the Sphinx documentation into build\html
python -m sphinx -b html source build\html
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:build
ECHO [make] Building sdist and wheel into dist
python setup.py --quiet sdist bdist_wheel
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:wheel
ECHO [make] Building sdist and wheel into dist (alias of build)
python setup.py --quiet sdist bdist_wheel
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:clean
ECHO [make] Removing build artifacts
IF EXIST build RMDIR /S /Q build
IF EXIST dist RMDIR /S /Q dist
IF EXIST .pytest_cache RMDIR /S /Q .pytest_cache
IF EXIST .coverage DEL /Q .coverage
FOR /D %%D IN (*.egg-info) DO RMDIR /S /Q %%D
GOTO :RunTargetDone

:sync-version
ECHO [make] Syncing version literals from HMB\version.py
python .github\scripts\sync_version.py
IF ERRORLEVEL 1 EXIT /B 1
GOTO :RunTargetDone

:RunTargetDone
EXIT /B 0

REM ============================================================
:help
ECHO Available targets:
ECHO   test           Run the full main test suite (pytest)
ECHO   fast-test      Run the CI core subset (framework-free, same list as ci.yml)
ECHO   heavy-test     Run the heavy lane under HeavyTests (needs torch/tensorflow)
ECHO   test-migration Run the migration and consolidated improvement tests
ECHO   lint           Count pyflakes findings against the budget in .lint-warning-budget
ECHO   type           Run the mypy typing pilot on the fully-annotated module
ECHO   check          Run the repository structure checks
ECHO   smoke          Import every framework-free module to catch import-time breakage
ECHO   coverage       Run the suite with branch coverage and the fail_under gate
ECHO   docs           Build the Sphinx documentation into build\html
ECHO   build          Build sdist and wheel into dist\
ECHO   wheel          Build sdist and wheel into dist\ (alias)
ECHO   clean          Remove build artifacts
ECHO   sync-version   Propagate HMB\version.py into every version literal
GOTO end

:end
POPD
ENDLOCAL
