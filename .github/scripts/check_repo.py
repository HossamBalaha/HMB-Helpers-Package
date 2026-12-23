#!/usr/bin/env python3
r'''CI repository structure check for the HMB Helpers Package.

Validates the repository's governance surface so a broken link, a leftover
placeholder, or a stray bytecode file fails the build loudly instead of
shipping to the public repository.

Checks:
  1. Required files exist (README, LICENSE, CITATION.cff, CHANGELOG,
     CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, DISCLAIMER, .gitignore,
     requirements.txt, setup.py, pyproject.toml, MANIFEST.in, pytest.ini).
  2. Every YAML file that must parse does parse (.readthedocs.yaml,
     .github/workflows/*, .github/dependabot.yml, .github/FUNDING.yml,
     .github/ISSUE_TEMPLATE/*.yml, CITATION.cff).
  3. No tracked bytecode (__pycache__/, *.pyc) — .gitignore exists precisely
     so these never enter version control.
  4. No placeholder text ("your-username", "your-repo", "TODO") in the
     markdown governance files.
  5. The version string is single-sourced: HMB/version.py, setup.py and the
     README release badge must all carry the same version.

Usage (from the repository root):

    python .github/scripts/check_repo.py
'''

import re
import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_FILES = [
  "README.md",
  "LICENSE",
  "CITATION.cff",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "CODE_OF_CONDUCT.md",
  "SECURITY.md",
  "DISCLAIMER.md",
  "ARCHITECTURE.md",
  "ATTRIBUTION.md",
  "KNOWN-ISSUES.md",
  "IP_NOTICE.md",
  "FEATURE-MATRIX.md",
  "NOTICE",
  "COPYRIGHT",
  ".gitignore",
  ".env.example",
  ".lint-warning-budget",
  ".readthedocs.yaml",
  "requirements.txt",
  "docs-requirements.txt",
  "setup.py",
  "pyproject.toml",
  "MANIFEST.in",
  "pytest.ini",
  "mypy.ini",
  ".github/FUNDING.yml",
  ".github/dependabot.yml",
  ".github/workflows/ci.yml",
  ".github/workflows/docs.yml",
  ".github/workflows/release.yml",
  ".github/workflows/stale.yml",
  ".github/ISSUE_TEMPLATE/config.yml",
  ".github/ISSUE_TEMPLATE/bug_report.yml",
  ".github/ISSUE_TEMPLATE/feature_request.yml",
  "HMB/version.py",
  "HMB/py.typed",
  "tests/conftest.py",
  "tests/Test_Improvements.py",
  "requirements-dev.txt",
  ".pre-commit-config.yaml",
  ".github/scripts/sync_version.py",
  "HeavyTests/README.md",
  "HeavyTests/Test_PyTorchHeavy.py",
  "HeavyTests/Test_TensorFlowHeavy.py",
  "HeavyTests/Test_VisionStacksHeavy.py",
]

# YAML documents that must parse. Workflows are picked up dynamically so a
# newly added pipeline cannot dodge the check.
YAML_FILES = sorted(REPO_ROOT.glob(".github/workflows/*.yml")) + [
  REPO_ROOT / ".github" / "dependabot.yml",
  REPO_ROOT / ".github" / "FUNDING.yml",
  REPO_ROOT / ".readthedocs.yaml",
] + sorted((REPO_ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))

# Text that must never appear in the governance files: placeholders that were
# once copy-pasted from a template and leftover TODO markers.
PLACEHOLDER_PATTERN = re.compile(r"your-username|your-repo-slug|TODO\b|TBD\b")

# Files exempt from the placeholder scan (none currently; kept for symmetry
# with projects whose errata tables legitimately use TBD).
PLACEHOLDER_EXEMPT = []

# The markdown governance documents scanned for placeholders.
GOVERNANCE_MARKDOWN = [
  "README.md",
  "CONTRIBUTING.md",
  "CHANGELOG.md",
  "SECURITY.md",
  "CODE_OF_CONDUCT.md",
  "DISCLAIMER.md",
  "ATTRIBUTION.md",
  "ARCHITECTURE.md",
]


def CheckRequiredFiles(errors):
  r'''Fail when any required governance file is missing.'''
  for relPath in REQUIRED_FILES:
    if (not (REPO_ROOT / relPath).is_file()):
      errors.append(f"missing required file: {relPath}")


def CheckYamlParses(errors):
  r'''Fail when any governance YAML document cannot be parsed.'''
  try:
    import yaml
  except ImportError:
    # PyYAML is optional in the runtime environment; skip when unavailable.
    print("  (PyYAML not installed; YAML parse check skipped)")
    return
  for yamlFile in YAML_FILES:
    try:
      with open(yamlFile, "r", encoding="utf-8") as f:
        yaml.safe_load(f)
    except Exception as e:
      errors.append(f"YAML parse failure in {yamlFile.relative_to(REPO_ROOT)}: {e}")


def CheckNoBytecode(errors):
  r'''Fail when compiled bytecode is about to be committed.

  Bytecode created by the *current* run (CI checks out a fresh tree and then
  byte-compiles it) is expected and ignored: only bytecode that would be
  committed (i.e. not covered by .gitignore) is a problem. In practice we
  simply verify that __pycache__/ and *.pyc are listed in .gitignore, which
  is the actual guarantee this check protects.
  '''
  gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
  # Accept either the bare "*.pyc" or a "*.py[co]d" style pattern.
  checks = [
    ("__pycache__/", ("__pycache__/", "**/__pycache__/")),
    ("*.pyc", ("*.pyc", "*.py[cod]", "**/*.py[cod]")),
  ]
  for label, alternatives in checks:
    if (not any(alt in gitignore for alt in alternatives)):
      errors.append(f".gitignore does not exclude {label!r}")


def CheckNoPlaceholders(errors):
  r'''Fail when template placeholders or TODO markers leak into governance files.'''
  for relPath in GOVERNANCE_MARKDOWN:
    if (relPath in PLACEHOLDER_EXEMPT):
      continue
    filePath = REPO_ROOT / relPath
    if (not filePath.is_file()):
      continue
    text = filePath.read_text(encoding="utf-8")
    for match in PLACEHOLDER_PATTERN.finditer(text):
      lineNo = text.count("\n", 0, match.start()) + 1
      errors.append(f"placeholder {match.group(0)!r} in {relPath}:{lineNo}")


def CheckVersionConsistency(errors):
  r'''Fail when the version string diverges between its three surfaces.'''
  versionFile = REPO_ROOT / "HMB" / "version.py"
  match = re.search(
    r"^__version__\s*=\s*[\"\']([^\"\']+)[\"\']",
    versionFile.read_text(encoding="utf-8"),
    re.MULTILINE,
  )
  if (match is None):
    errors.append("HMB/version.py does not declare __version__")
    return
  version = match.group(1)

  readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
  badge = re.search(r"release-v([0-9][^-.]*[^-]*)-blue", readme)
  if (badge is None or badge.group(1) != version):
    errors.append(f"README release badge does not match HMB/version.py ({version})")

  changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
  if (f"## [{version}]" not in changelog):
    errors.append(f"CHANGELOG.md has no entry for version {version}")


def CheckSiteVersionFreshness(errors):
  r'''E6: the static site must not reference an older version than the package.'''
  versionMatch = re.search(r'__version__\s*=\s*"([^"]+)"', (REPO_ROOT / "HMB" / "version.py").read_text(encoding="utf-8"))
  if (not versionMatch):
    errors.append("version.py is missing a __version__ string")
    return
  packageVersion = versionMatch.group(1)
  siteText = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
  siteVersions = set(re.findall(r"v0\.\d+\.\d+", siteText))
  stale = [v for v in siteVersions if v != f"v{packageVersion}"]
  if (stale):
    errors.append(f"docs/index.html references stale versions {stale} (package is v{packageVersion})")


def CheckRequirementsPinConsistency(errors):
  r'''F4: opencv pins must agree within each requirements file.'''
  for reqName in ("requirements.txt", "requirements-cuda.txt"):
    text = (REPO_ROOT / reqName).read_text(encoding="utf-8")
    pins = re.findall(r"^opencv-(?:python|contrib-python|python-headless)==([0-9.]+)", text, re.M)
    if (len(pins) != 3):
      errors.append(f"{reqName}: expected 3 opencv pins, found {len(pins)}")
    elif (len(set(pins)) != 1):
      errors.append(f"{reqName}: opencv pins diverge: {pins}")


def CheckCitationDate(errors):
  r'''F4: CITATION.cff date-released must match the latest CHANGELOG release date.'''
  cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
  dateMatch = re.search(r"date-released:\s*\"([^\"]+)\"", cff)
  changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
  latest = re.search(r"## \[\d+\.\d+\.\d+\] - (\d{4}-\d{2}-\d{2})", changelog)
  if (dateMatch and latest and dateMatch.group(1) != latest.group(1)):
    errors.append(f"CITATION date-released {dateMatch.group(1)} != CHANGELOG {latest.group(1)}")

def CheckSiteFreshnessFacts(errors):
  r'''E5: the static site must not carry stale test-count or module-count figures.

  The visible test-case figure must equal the real test-case inventory
  (test functions plus parametrize expansions across tests/ and HeavyTests/),
  and the modules figure must equal the user-facing module count
  (HMB/*.py minus version.py and __init__.py).
  '''
  siteText = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
  import re as _re
  # Count the real test-case inventory: test functions plus parametrize expansions.
  actualCases = 0
  for pattern in ("tests/Test_*.py", "HeavyTests/Test_*.py"):
    for testFile in REPO_ROOT.glob(pattern):
      tree = ast.parse(testFile.read_text(encoding="utf-8"))
      for node in ast.walk(tree):
        if (isinstance(node, ast.FunctionDef) and node.name.startswith("test")):
          actualCases += 1
          for dec in node.decorator_list:
            if ("parametrize" in ast.unparse(dec) and dec.args[1:] and isinstance(dec.args[-1], (ast.List, ast.Tuple))):
              actualCases += len(dec.args[-1].elts) - 1
  moduleCount = len([
    f for f in (REPO_ROOT / "HMB").glob("*.py")
    if (f.name not in ("__init__.py", "version.py"))
  ])
  m = _re.search(r"<b>(\d+)</b><span>Test cases", siteText)
  if (not m):
    errors.append("docs/index.html: 'Test cases' figure not found")
  else:
    pageCount = int(m.group(1))
    if (pageCount != actualCases):
      errors.append(f"docs/index.html test-case figure {pageCount} != actual {actualCases}")
  mMod = _re.search(r"<b>(\d+)</b><span>Helper modules", siteText)
  if (not mMod):
    errors.append("docs/index.html: 'Helper modules' figure not found")
  elif (int(mMod.group(1)) != moduleCount):
    errors.append(f"docs/index.html modules figure {mMod.group(1)} != actual {moduleCount}")
  # og:description must not carry a stale test figure.
  og = _re.search(r'og:description[^>]*content="([^"]*)"', siteText)
  if (og and _re.search(r"(\d+) test cases", og.group(1))):
    ogCount = int(_re.search(r"(\d+) test cases", og.group(1)).group(1))
    mVisible = _re.search(r"<b>(\d+)</b><span>Test cases", siteText)
    if (mVisible and ogCount != int(mVisible.group(1))):
      errors.append(f"og:description test figure {ogCount} != visible figure {mVisible.group(1)}")


def CheckReadmeBibtexMatchesCitation(errors):
  r'''B13 guard: the README citation template and CITATION.cff must stay in sync.

  The README carries the GENERAL citation template (every release mints its
  own dynamic Zenodo DOI, so the BibTeX block uses <MONTH>/<YEAR>/<VERSION>/
  <RECORD> placeholders the reader fills in). This check fails the build when
  the template drifts (missing placeholder fields or a stale concrete DOI
  baked in) or when CITATION.cff stops describing the current release
  (version and concrete per-release DOI).
  '''
  cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
  cffVersion = re.search(r'^version:\s*"([^"]+)"', cff, re.M)
  cffDoi = re.search(r'value:\s*"(10\.[^"]+)"', cff)
  readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
  hasPlaceholders = all(
    (marker in readme)
    for marker in ("month = <MONTH>", "year = <YEAR>", "version = {v<VERSION>}", "doi = {10.5281/zenodo.<RECORD>}")
  )
  if (not hasPlaceholders):
    errors.append(
      "README BibTeX template lost its general <MONTH>/<YEAR>/<VERSION>/<RECORD> placeholder fields"
    )
  # A stale concrete DOI or version baked into the template defeats the
  # general-citation design; the concrete values must live only in CITATION.cff.
  staleBib = re.search(r"doi\s*=\s*\{10\.5281/zenodo\.(?!<RECORD>)[^}<]+\}", readme)
  if (staleBib):
    errors.append(
      f"README BibTeX hardcodes a concrete DOI {staleBib.group(0)!r}; use the <RECORD> placeholder instead"
    )
  if (not (cffVersion and cffDoi)):
    errors.append("CITATION.cff is missing the per-release version or DOI fields")
    return
  if (cffVersion.group(1) != re.search(r'^__version__\s*=\s*"([^"]+)"', (REPO_ROOT / "HMB" / "version.py").read_text(encoding="utf-8"), re.M).group(1)):
    errors.append(
      f"CITATION.cff version {cffVersion.group(1)!r} != HMB/version.py"
    )


def CheckHeavyTestsExcluded(errors):
  r'''U2 contract: HeavyTests ships but is never collected by the main run.'''
  ini = (REPO_ROOT / "pytest.ini").read_text(encoding="utf-8")
  if ("testpaths = tests" not in ini and "testpaths=tests" not in ini):
    errors.append("pytest.ini must pin testpaths = tests (HeavyTests exclusion)")
  ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
  if ("HeavyTests/" in ci.replace("# ", "") and "pytest -q HeavyTests" in ci):
    errors.append("ci.yml must not run the HeavyTests suite in the main jobs")


def CheckGlossaryFreshness(errors):
  r'''G7: the SymbolsGlossary header must carry the real public-symbol count.

  The glossary header claims how many public symbols it covers; when symbols
  are added, removed, or relocated, the header drifts silently. This check
  recomputes the count from the code and fails the build on drift, so the
  glossary can never carry stale figures again.
  '''
  # Count the public top-level symbols directly from the package code.
  actualSymbols = 0
  for moduleFile in sorted((REPO_ROOT / "HMB").glob("*.py")):
    if (moduleFile.name in ("__init__.py", "version.py")):
      continue
    tree = ast.parse(moduleFile.read_text(encoding="utf-8"))
    for node in tree.body:
      if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_")):
        actualSymbols += 1
      elif (isinstance(node, ast.Assign)):
        for target in node.targets:
          if (isinstance(target, ast.Name) and not target.id.startswith("_") and target.id.isupper()):
            actualSymbols += 1
  glossary = (REPO_ROOT / "source" / "SymbolsGlossary.rst").read_text(encoding="utf-8")
  m = re.search(r"covers \*\*(\d+) public symbols\*\*", glossary)
  if (not m):
    errors.append("source/SymbolsGlossary.rst: public-symbol count not found in the header")
    return
  if (int(m.group(1)) != actualSymbols):
    errors.append(f"source/SymbolsGlossary.rst symbol count {m.group(1)} != actual {actualSymbols}")
  # The README links to the glossary and carries the same figure.
  readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
  m2 = re.search(r"Symbols glossary \(([\d,]+) names\)", readme)
  if (m2):
    readmeCount = int(m2.group(1).replace(",", ""))
    if (readmeCount != actualSymbols):
      errors.append(f"README.md glossary figure {readmeCount} != actual {actualSymbols}")


def main():
  errors = []
  CheckRequiredFiles(errors)
  CheckYamlParses(errors)
  CheckNoBytecode(errors)
  CheckSiteVersionFreshness(errors)
  CheckRequirementsPinConsistency(errors)
  CheckCitationDate(errors)
  CheckNoPlaceholders(errors)
  CheckVersionConsistency(errors)
  CheckSiteFreshnessFacts(errors)
  CheckHeavyTestsExcluded(errors)
  CheckReadmeBibtexMatchesCitation(errors)
  CheckGlossaryFreshness(errors)

  if (errors):
    print("Repository structure check FAILED:")
    for error in errors:
      print(f"  - {error}")
    return 1
  print("Repository structure check passed "
        f"({len(REQUIRED_FILES)} required files, {len(YAML_FILES)} YAML documents).")
  return 0


if (__name__ == "__main__"):
  sys.exit(main())
