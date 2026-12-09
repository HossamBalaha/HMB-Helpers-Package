#!/usr/bin/env python3
"""sync_version.py — propagate HMB/version.py into every version-literal surface.

Targets rewritten (B14/E2):
  - source/FAQ.rst   : the "Package version" line
  - source/index.rst : the **Version:** field
  - docs/index.html  : the version-eyebrow line and the PyPI badge value

Idempotent: a second run reports 0 changes. Exits non-zero when a target
pattern cannot be found (so drift is loud, not silent).
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
version = re.search(
    r'^__version__\s*=\s*[\"\']([^\"\']+)[\"\']',
    (REPO / "HMB" / "version.py").read_text(encoding="utf-8"),
    re.M,
).group(1)

CHANGES = []


def rewrite(path, pattern, repl, label):
    raw = path.read_bytes()
    crlf = raw.count(b"\r\n") > 0
    text = raw.decode("utf-8").replace("\r\n", "\n")
    newText, n = re.subn(pattern, repl, text, count=1)
    if (n == 0):
        print(f"FAIL: pattern for {label} not found in {path.relative_to(REPO)}")
        CHANGES.append((label, "MISSING"))
        return
    if (newText == text):
        CHANGES.append((label, "already current"))
        return
    if (crlf):
        newText = newText.replace("\n", "\r\n")
    path.write_bytes(newText.encode("utf-8"))
    CHANGES.append((label, f"updated -> v{version}"))


# FAQ.rst: "- **Package version**: 0.6.0 (`Changelog <...>`_)."
rewrite(
    REPO / "source" / "FAQ.rst",
    r"(\*\*Package version\*\*: )[\d.]+",
    lambda m: m.group(1) + version,
    "FAQ.rst package-version line",
)
# index.rst: "**Version:** 0.6.0 — see the full changelog..."
rewrite(
    REPO / "source" / "index.rst",
    r"(\*\*Version:\*\* )[\d.]+",
    lambda m: m.group(1) + version,
    "index.rst Version field",
)
# GH page: "✦ v0.6.0 · Released ..." eyebrow
rewrite(
    REPO / "docs" / "index.html",
    r"(version-eyebrow\">✦ v)[\d.]+",
    lambda m: m.group(1) + version,
    "page version-eyebrow",
)
# GH page: PyPI badge value "<span class=\"badge-value blue\">v0.6.0</span>" (first occurrence after PyPI label)
rewrite(
    REPO / "docs" / "index.html",
    r'(badge-label\">PyPI</span><span class=\"badge-value blue\">v)[\d.]+',
    lambda m: m.group(1) + version,
    "page PyPI badge",
)

bad = [c for c in CHANGES if (c[1] == "MISSING")]
for label, status in CHANGES:
    print(f"  {label}: {status}")
if (bad):
    print("sync_version: FAILED — missing patterns")
    sys.exit(1)
print(f"sync_version: OK (version {version})")
