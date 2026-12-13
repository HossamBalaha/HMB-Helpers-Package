#!/usr/bin/env python3
r'''CI smoke test for the HMB Helpers Package.

Imports every HMB module in a controlled order, treating ImportError caused
by missing optional frameworks (torch, tensorflow, ...) as SKIPs rather than
failures, and verifies the package version single-sourcing. This catches
syntax errors, bad relative imports, and missing internal dependencies that
byte-compilation alone would not surface.

Usage (from the repository root):

    python .github/scripts/smoke_test.py
'''

import importlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# Modules whose import requires heavy optional frameworks. Their failure is
# reported as SKIP; everything else must import cleanly.
OPTIONAL_FRAMEWORK_PREFIXES = (
  "HMB.PyTorch",      # torch / torchvision / timm / clip
  "HMB.TF",           # tensorflow / keras
  "HMB.AttentionMapsHelper",  # transformers + torch
  "HMB.ExplainabilityHelper",  # shap / grad-cam
  "HMB.YOLOHelper",   # ultralytics
  "HMB.ImagesToEmbeddings",   # sentence-transformers
  "HMB.EmbeddingsToTextHelper",  # transformers
  "HMB.DatasetsHelper",        # imports torch for dataset splits
  "HMB.TextGenerationMetrics",  # imports torch metrics
  "HMB.WSIHelper",             # imports torch for transform pipelines
)

MODULES = sorted(
  p.stem for p in (REPO_ROOT / "HMB").glob("*.py")
  if (p.name not in ("__init__.py", "version.py"))
)


def main():
  failures = []
  skipped = []
  imported = 0

  for moduleName in MODULES:
    qualifiedName = f"HMB.{moduleName}"
    try:
      importlib.import_module(qualifiedName)
      imported += 1
    except ModuleNotFoundError as e:
      isOptional = any(qualifiedName.startswith(prefix) for prefix in OPTIONAL_FRAMEWORK_PREFIXES)
      if (isOptional):
        skipped.append(f"{qualifiedName} (missing optional dependency: {e.name})")
      else:
        failures.append(f"{qualifiedName}: ModuleNotFoundError: {e}")
    except Exception as e:
      failures.append(f"{qualifiedName}: {type(e).__name__}: {e}")

  # Verify the version single-sourcing: HMB/__init__ must expose the same
  # version string as HMB/version.py.
  import HMB
  versionFile = (REPO_ROOT / "HMB" / "version.py").read_text(encoding="utf-8")
  match = re.search(
    r"^__version__\s*=\s*[\"\']([^\"\']+)[\"\']",
    versionFile,
    re.MULTILINE,
  )
  declaredVersion = match.group(1) if (match) else None
  if (declaredVersion is None):
    failures.append("HMB/version.py does not declare __version__")
  elif (HMB.__version__ != declaredVersion):
    failures.append(
      f"version mismatch: HMB.__version__={HMB.__version__} "
      f"vs HMB/version.py={declaredVersion}"
    )

  print(f"Imported {imported}/{len(MODULES)} modules cleanly.")
  for entry in skipped:
    print(f"  SKIP {entry}")
  if (failures):
    print("Smoke test FAILED:")
    for failure in failures:
      print(f"  - {failure}")
    return 1
  print("Smoke test passed.")
  return 0


if (__name__ == "__main__"):
  sys.exit(main())
