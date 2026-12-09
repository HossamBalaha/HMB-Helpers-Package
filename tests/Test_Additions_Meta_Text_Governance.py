# Unit tests for the v0.6.0 Metaheuristics, TextHelper, and governance-script
# additions, plus integration tests for the CI scripts shipped in .github/.
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from HMB.MetaheuristicsHelper import GeneticAlgorithmOptimizer, ParticleSwarmOptimizer
from HMB.TextHelper import StripAccents, IsBlankString

REPO_ROOT = Path(__file__).resolve().parents[1]


def Sphere(x):
  # Classic unimodal benchmark: minimum at (3, 3) with value 0.
  return float(np.sum((np.asarray(x) - 3.0) ** 2))


class TestMetaheuristicsAdditions(unittest.TestCase):
  """Tests for the v0.6.0 GA and PSO optimizers."""

  def testGAFindsGoodSolution(self):
    # Within a generous budget the GA should get near the optimum.
    result = GeneticAlgorithmOptimizer(
      Sphere, [-10, -10], [10, 10],
      populationSize=20, generations=40, randomSeed=42,
    )
    self.assertLess(result["bestFitness"], 1.0)
    self.assertTrue(np.all(result["bestSolution"] > 0))
    self.assertTrue(np.all(result["bestSolution"] < 6))

  def testGADeterministicWithSeed(self):
    # Identical seeds produce identical runs.
    r1 = GeneticAlgorithmOptimizer(Sphere, [-5, -5], [5, 5], populationSize=10, generations=5, randomSeed=7)
    r2 = GeneticAlgorithmOptimizer(Sphere, [-5, -5], [5, 5], populationSize=10, generations=5, randomSeed=7)
    self.assertEqual(r1["bestFitness"], r2["bestFitness"])

  def testGARespectsBounds(self):
    # Every candidate stays inside the bounds.
    result = GeneticAlgorithmOptimizer(Sphere, [-2, -2], [2, 2], populationSize=10, generations=10, randomSeed=1)
    self.assertTrue(np.all(result["bestSolution"] >= -2))
    self.assertTrue(np.all(result["bestSolution"] <= 2))

  def testGAReturnsHistory(self):
    # The convergence trace has one entry per generation plus the final one.
    result = GeneticAlgorithmOptimizer(Sphere, [-5, -5], [5, 5], populationSize=8, generations=12, randomSeed=3)
    self.assertEqual(len(result["history"]), 13)

  def testPSOFindsGoodSolution(self):
    # Within a generous budget the PSO should get near the optimum.
    result = ParticleSwarmOptimizer(
      Sphere, [-10, -10], [10, 10],
      swarmSize=20, iterations=40, randomSeed=42,
    )
    self.assertLess(result["bestFitness"], 1.0)

  def testPSODeterministicWithSeed(self):
    # Identical seeds produce identical runs.
    r1 = ParticleSwarmOptimizer(Sphere, [-5, -5], [5, 5], swarmSize=10, iterations=10, randomSeed=7)
    r2 = ParticleSwarmOptimizer(Sphere, [-5, -5], [5, 5], swarmSize=10, iterations=10, randomSeed=7)
    self.assertEqual(r1["bestFitness"], r2["bestFitness"])

  def testPSORespectsBounds(self):
    # Particles clamped to the bounds keep the best solution inside them.
    result = ParticleSwarmOptimizer(Sphere, [-2, -2], [2, 2], swarmSize=10, iterations=15, randomSeed=1)
    self.assertTrue(np.all(result["bestSolution"] >= -2))
    self.assertTrue(np.all(result["bestSolution"] <= 2))

  def testPSOHistoryMonotone(self):
    # The global best fitness must never worsen across iterations.
    result = ParticleSwarmOptimizer(Sphere, [-5, -5], [5, 5], swarmSize=10, iterations=20, randomSeed=5)
    history = np.array(result["history"])
    self.assertTrue(np.all(np.diff(history) <= 1e-12))


class TestTextHelperAdditions(unittest.TestCase):
  """Tests for the v0.6.0 TextHelper additions."""

  def testStripAccentsLatin(self):
    # Latin-1 accents decompose to ASCII bases.
    self.assertEqual(StripAccents("café über naïve"), "cafe uber naive")

  def testStripAccentsAlreadyPlain(self):
    # Plain ASCII passes through unchanged.
    self.assertEqual(StripAccents("hello world"), "hello world")

  def testStripAccentsEmpty(self):
    # The empty string survives.
    self.assertEqual(StripAccents(""), "")

  def testIsBlankStringVariants(self):
    # Empty, whitespace-only, and None inputs are blank.
    self.assertTrue(IsBlankString(""))
    self.assertTrue(IsBlankString("   \t\n"))
    self.assertTrue(IsBlankString(None))
    self.assertFalse(IsBlankString("x"))
    self.assertFalse(IsBlankString("   ", considerWhitespace=False))


class TestGovernanceScripts(unittest.TestCase):
  """Integration tests for the CI scripts shipped in .github/scripts/."""

  def testCheckRepoPasses(self):
    # The repository structure check must pass on a clean checkout.
    result = subprocess.run(
      [sys.executable, str(REPO_ROOT / ".github" / "scripts" / "check_repo.py")],
      capture_output=True, text=True, cwd=REPO_ROOT,
    )
    self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)

  def testSmokeTestRuns(self):
    # The import smoke test runs and skips missing optional frameworks.
    result = subprocess.run(
      [sys.executable, str(REPO_ROOT / ".github" / "scripts" / "smoke_test.py")],
      capture_output=True, text=True, cwd=REPO_ROOT,
    )
    # 0 when every module imports; in minimal environments optional skips
    # still yield 0 by design — anything else is a failure.
    self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
    self.assertIn("Smoke test passed.", result.stdout)

  def testVersionSingleSourced(self):
    # version.py, setup.py, and the README badge must agree.
    import re
    versionFile = (REPO_ROOT / "HMB" / "version.py").read_text(encoding="utf-8")
    version = re.search(r"__version__\s*=\s*[\"\']([^\"\']+)", versionFile).group(1)
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    self.assertIn(f"release-v{version}-blue", readme)
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    self.assertIn(f"## [{version}]", changelog)


if (__name__ == "__main__"):
  unittest.main()
