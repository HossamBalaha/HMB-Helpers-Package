# Regression tests for the repository hygiene fixes and packaging guarantees:
# opencv pin alignment (A1), raw-string regexes without SyntaxWarnings (A2),
# star-import elimination with no undefined names (A7/A8), the package
# __all__ registry (A10), the wheel content for Examples subfolders (G5),
# and configuration consistency between requirements and setup.py.
import os
import re
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRequirementsConsistency(unittest.TestCase):
  r'''Regression tests for the opencv pin alignment fix.'''

  def _read(self, name):
    # Read a requirements-style file from the repository root.
    return (REPO_ROOT / name).read_text(encoding="utf-8")

  def test_opencv_versions_aligned(self):
    # All three opencv packages must carry the exact same version pin.
    for name in ("requirements.txt", "requirements-cuda.txt"):
      pins = re.findall(r"^opencv-(?:python|contrib-python|python-headless)==([0-9.]+)", self._read(name), re.M)
      self.assertEqual(len(pins), 3, f"{name}: expected three opencv pins, found {len(pins)}")
      self.assertEqual(len(set(pins)), 1, f"{name}: opencv pins diverge: {pins}")

  def test_opencv_pins_within_setup_floors(self):
    # The pinned opencv version must satisfy the setup.py floor (>=4.13.0.92).
    setupText = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    floors = re.findall(r"opencv-[a-z-]+>=([0-9.]+)", setupText)
    self.assertGreaterEqual(len(floors), 3)
    pins = re.findall(r"^opencv-(?:python|contrib-python|python-headless)==([0-9.]+)", self._read("requirements.txt"), re.M)
    for pin in pins:
      for floor in floors:
        self.assertEqual(
          tuple(int(x) for x in pin.split(".")) >= tuple(int(x) for x in floor.split(".")),
          True,
          f"opencv pin {pin} violates floor {floor}",
        )


class TestRegexRawStrings(unittest.TestCase):
  r'''Regression tests for the ArabicTextHelper raw-string fix (A2).'''

  def test_arabic_text_helper_compiles_without_syntax_warning(self):
    # Compiling the module must not emit any invalid-escape SyntaxWarning.
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      source = (REPO_ROOT / "HMB" / "ArabicTextHelper.py").read_text(encoding="utf-8")
      compile(source, "ArabicTextHelper.py", "exec")
    syntaxWarnings = [w for w in caught if issubclass(w.category, SyntaxWarning)]
    self.assertEqual(syntaxWarnings, [], f"SyntaxWarnings emitted: {[str(w.message) for w in syntaxWarnings]}")

  def test_all_modules_compile_without_syntax_warnings(self):
    # Every package module must compile free of invalid-escape warnings.
    offenders = []
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      for path in sorted((REPO_ROOT / "HMB").glob("*.py")):
        if ("Examples" in str(path)):
          continue
        caught.clear()
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        for w in caught:
          if (issubclass(w.category, SyntaxWarning)):
            offenders.append(f"{path.name}: {w.message}")
    self.assertEqual(offenders, [], f"SyntaxWarnings: {offenders}")


class TestStarImportElimination(unittest.TestCase):
  r'''Regression tests for the explicit-import conversion (A7/A8).'''

  def test_no_hmb_star_imports_in_package(self):
    # HMB-internal star imports are banned; third-party framework stars
    # (sklearn, tensorflow.keras) are allowed by the repo's convention.
    offenders = []
    for path in sorted((REPO_ROOT / "HMB").glob("*.py")):
      if ("Examples" in str(path)):
        continue
      for lineNumber, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        match = re.match(r"^from\s+(\S+)\s+import\s+\*", line)
        if (match and (match.group(1) == "typing" or match.group(1).startswith("HMB."))):
          offenders.append(f"{path.name}:{lineNumber}")
    self.assertEqual(offenders, [], f"HMB/typing star imports found: {offenders}")

  def test_wsi_helper_has_transforms_import(self):
    # Regression for the latent NameError: StainJitter needs torchvision.transforms.
    source = (REPO_ROOT / "HMB" / "WSIHelper.py").read_text(encoding="utf-8")
    self.assertIn("import torchvision.transforms as transforms", source)

  def test_wsi_helper_imports_numpy(self):
    # Regression for the latent NameError: bare `numpy.` in stain code.
    source = (REPO_ROOT / "HMB" / "WSIHelper.py").read_text(encoding="utf-8")
    self.assertTrue(re.search(r"^import numpy", source, re.M) is not None, "WSIHelper must import numpy")

  def test_pytorch_helper_imports_image_filter(self):
    # Regression for the latent NameError: ImageFilter in augmentation lambdas.
    source = (REPO_ROOT / "HMB" / "PyTorchHelper.py").read_text(encoding="utf-8")
    self.assertRegex(source, r"from PIL import Image, ImageFilter")


class TestPackageRegistry(unittest.TestCase):
  r'''Regression tests for the package __all__ registry (A10).'''

  def test_init_registry_lists_all_modules(self):
    # Every public module file must appear in HMB/__init__.py's __all__.
    import HMB
    modules = {
      p.stem for p in (REPO_ROOT / "HMB").glob("*.py")
      if (p.stem not in ("__init__", "version") and not p.stem.startswith("_"))
    }
    self.assertEqual(set(HMB.__all__), modules)

  def test_init_registry_names_importable(self):
    # Every registry entry must be a real module file next to __init__.py.
    import HMB
    for name in HMB.__all__:
      with self.subTest(module=name):
        # Framework modules are name-checked here; importing them is covered
        # by the gated tests in Test_Module_Coverage.py.
        self.assertTrue(
          (REPO_ROOT / "HMB" / f"{name}.py").exists(),
          f"Registry entry {name} has no module file",
        )


class TestFStringPlaceholders(unittest.TestCase):
  r'''Regression tests for the stray f-prefix cleanup (A9).'''

  def _pyflakesFindings(self):
    # Run pyflakes (the authoritative checker used by the lint budget).
    try:
      result = subprocess.run(
        [sys.executable, "-m", "pyflakes"] + [str(p) for p in sorted((REPO_ROOT / "HMB").glob("*.py"))],
        capture_output=True,
        text=True,
        timeout=120,
      )
    except (subprocess.TimeoutExpired, FileNotFoundError):
      self.skipTest("pyflakes unavailable")
    return [l for l in result.stdout.splitlines() if "f-string is missing placeholders" in l]

  def test_no_placeholderless_fstrings(self):
    # pyflakes must report zero f-strings without placeholders.
    findings = self._pyflakesFindings()
    self.assertEqual(findings, [], f"f-strings without placeholders: {findings}")


class TestHeavyTestsFolder(unittest.TestCase):
  r'''Regression test for the README/HeavyTests path fix (A5).'''

  def test_heavy_tests_folder_exists(self):
    # The folder referenced by README.md must exist with its README.
    heavy = REPO_ROOT / "HeavyTests"
    self.assertTrue(heavy.is_dir(), "HeavyTests/ folder must exist")
    self.assertTrue((heavy / "README.md").is_file(), "HeavyTests/README.md must exist")


class TestWheelPackaging(unittest.TestCase):
  r'''Build the wheel and verify its contents (G5).'''

  @classmethod
  def setUpClass(cls):
    # Build the wheel once for the whole class into a temp directory.
    import tempfile
    cls.tempDir = tempfile.mkdtemp(prefix="hmb_wheel_test_")
    cls.wheelDir = Path(cls.tempDir)
    try:
      subprocess.run(
        [sys.executable, "setup.py", "--quiet", "bdist_wheel", "--dist-dir", str(cls.wheelDir)],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        timeout=600,
      )
    except Exception:
      # Fall back to pip wheel when the legacy path is unavailable.
      subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(cls.wheelDir), str(REPO_ROOT)],
        check=True,
        capture_output=True,
        timeout=600,
      )
    cls.wheels = list(cls.wheelDir.glob("*.whl"))
    assert cls.wheels, "no wheel was produced"

  @classmethod
  def tearDownClass(cls):
    # Remove the built wheel and metadata.
    import shutil
    shutil.rmtree(cls.tempDir, ignore_errors=True)

  def test_wheel_contains_package_modules(self):
    # Core package modules must be inside the wheel.
    import zipfile
    with zipfile.ZipFile(self.wheels[0]) as wheel:
      names = wheel.namelist()
    self.assertTrue(any(n == "HMB/__init__.py" for n in names), "HMB/__init__.py missing from wheel")
    # The retired umbrella module must stay out of the wheel.
    self.assertFalse(any(n == "HMB/Utils.py" for n in names), "HMB/Utils.py must not ship in the wheel")

  def test_wheel_contains_examples_with_spaces(self):
    # The Examples subfolders with spaces must be packaged (G5).
    import zipfile
    with zipfile.ZipFile(self.wheels[0]) as wheel:
      names = wheel.namelist()
    batOk = any("Examples/BAT Files/" in n and n.endswith(".bat") for n in names)
    shOk = any("Examples/SH Files/" in n and n.endswith(".sh") for n in names)
    self.assertTrue(batOk, "Examples/BAT Files/*.bat missing from wheel")
    self.assertTrue(shOk, "Examples/SH Files/*.sh missing from wheel")

  def test_wheel_contains_py_typed(self):
    # The PEP 561 marker must ship for typed package consumers.
    import zipfile
    with zipfile.ZipFile(self.wheels[0]) as wheel:
      names = wheel.namelist()
    self.assertIn("HMB/py.typed", names)


if __name__ == "__main__":
  unittest.main()
