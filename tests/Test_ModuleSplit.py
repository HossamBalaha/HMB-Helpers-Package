import unittest
import os
import json
import tempfile
from pathlib import Path

# Import every module-split symbol from its single canonical home.
from HMB.GPUHelper import (
  IsProcessAlive,
  AcquireGpuLease,
  ReleaseGpuLease,
  ProbeNvidiaGpus,
  GetGPUInfo,
  EnsureCUDAAvailable,
  ClearTensorFlowSession,
)
from HMB.SerializationHelper import (
  WritePickleFile,
  ReadPickleFile,
  WriteTextFile,
  ReadTextFile,
  DumpJsonFile,
  ReadJsonFile,
  LoadYaml,
  SaveYaml,
  AtomicWriteText,
  AtomicWriteJson,
  AtomicWriteBytes,
  BuildCacheKey,
  SaveCachedArray,
  LoadCachedArray,
  AppendRowsCsvSafe,
  WriteLatestPointer,
  ReadLatestPointer,
  GetFileHash,
  ComputeSha256Hash,
  ConvertToJsonSerializable,
  SimpleSerializeForJson,
  PrintHyperParamsList,
  ComputeArrayDigest,
  ResolvePath,
  FindLatestDirWith,
  GenerateExperimentTag,
  WarnIfDiskLow,
)
from HMB.PlotsHelper import UpdateMatplotlibSettings


class TestGPUHelperModule(unittest.TestCase):
  r'''
  Unit tests for the GPUHelper module (GPU lease and probe contracts).

  '''

  def test_process_alive_check(self):
    # The current process is alive; impossible PIDs are not.
    self.assertTrue(IsProcessAlive(os.getpid()))
    self.assertFalse(IsProcessAlive(-1))
    self.assertFalse(IsProcessAlive(999999999))

  def test_gpu_lease_acquire_release_cycle(self):
    with tempfile.TemporaryDirectory() as tmp:
      lockPath = Path(tmp) / "gpu.lock"
      acquired, owner = AcquireGpuLease("unit-test", lockPath)
      self.assertTrue(acquired)
      self.assertEqual(owner["task"], "unit-test")
      # Same-process re-request confirms the held lease.
      again, info = AcquireGpuLease("unit-test-2", lockPath)
      self.assertTrue(again)
      self.assertTrue(info.get("alreadyHeld"))
      # Release is idempotent.
      self.assertTrue(ReleaseGpuLease(lockPath))
      self.assertFalse(ReleaseGpuLease(lockPath))
      self.assertFalse(lockPath.exists())

  def test_gpu_lease_stale_takeover(self):
    with tempfile.TemporaryDirectory() as tmp:
      stale = Path(tmp) / "stale.lock"
      stale.write_text(json.dumps({"pid": 999999999, "token": "dead", "task": "x", "host": "h"}))
      acquired, info = AcquireGpuLease("reviver", stale)
      self.assertFalse(acquired)
      self.assertTrue(info.get("staleLockRemoved"))
      # After the stale removal the next attempt acquires.
      acquired2, _ = AcquireGpuLease("reviver", stale)
      self.assertTrue(acquired2)
      ReleaseGpuLease(stale)

  def test_nvidia_probe_shape(self):
    # The probe requires nvidia-smi; on hosts without it, it raises RuntimeError (documented).
    import shutil
    if (not shutil.which("nvidia-smi")):
      with self.assertRaises(RuntimeError):
        ProbeNvidiaGpus()
      return
    snapshots = ProbeNvidiaGpus()
    self.assertIsInstance(snapshots, list)
    for snap in snapshots:
      for key in ("Index", "Name", "TotalMb", "UsedMb", "FreeMb", "UtilizationPct"):
        self.assertIn(key, snap)

  def test_gpu_info_and_cuda_helpers(self):
    # The GPU info collector and the CUDA/session helpers are canonical GPUHelper callables.
    self.assertTrue(callable(GetGPUInfo))
    self.assertTrue(callable(EnsureCUDAAvailable))
    self.assertTrue(callable(ClearTensorFlowSession))


class TestSerializationHelperModule(unittest.TestCase):
  r'''
  Unit tests for the SerializationHelper module (safe I/O, cache, run-directory atoms).

  '''

  def test_pickle_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "data.pkl")
      WritePickleFile(path, {"a": [1, 2, 3]})
      self.assertEqual(ReadPickleFile(path), {"a": [1, 2, 3]})

  def test_text_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "note.txt")
      WriteTextFile(path, "hello")
      self.assertEqual(ReadTextFile(path), "hello")

  def test_json_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "config.json")
      DumpJsonFile(path, {"x": 1})
      self.assertEqual(ReadJsonFile(path), {"x": 1})

  def test_yaml_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "config.yaml")
      SaveYaml(path, {"k": "v"})
      self.assertEqual(LoadYaml(path), {"k": "v"})

  def test_atomic_writes(self):
    with tempfile.TemporaryDirectory() as tmp:
      AtomicWriteText(os.path.join(tmp, "a.txt"), "content")
      AtomicWriteJson(os.path.join(tmp, "a.json"), {"n": 2})
      AtomicWriteBytes(os.path.join(tmp, "a.bin"), b"\x00\x01")
      self.assertEqual(ReadTextFile(os.path.join(tmp, "a.txt")), "content")
      self.assertEqual(ReadJsonFile(os.path.join(tmp, "a.json")), {"n": 2})
      with open(os.path.join(tmp, "a.bin"), "rb") as fh:
        self.assertEqual(fh.read(), b"\x00\x01")

  def test_cache_key_and_array_cache(self):
    key = BuildCacheKey({"model": "x", "seed": 1})
    self.assertEqual(len(key), 32)
    self.assertEqual(key, BuildCacheKey({"seed": 1, "model": "x"}))
    with tempfile.TemporaryDirectory() as tmp:
      arrayPath, _ = SaveCachedArray(tmp, key, [1.0, 2.0, 3.0], {"note": "t"})
      arr, meta = LoadCachedArray(tmp, key)
      self.assertEqual(list(arr), [1.0, 2.0, 3.0])
      self.assertEqual(meta["note"], "t")
      # A missing key degrades to a clean miss.
      self.assertEqual(LoadCachedArray(tmp, "nope"), (None, None))

  def test_csv_ledger_append(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "ledger.csv")
      AppendRowsCsvSafe(path, [{"fold": 1, "score": 0.9}])
      rows = AppendRowsCsvSafe(path, [{"fold": 1, "score": 0.95}, {"fold": 2, "score": 0.8}], dedupKeys=["fold"])
      # Fold 1 is replaced (later row wins), fold 2 appended.
      self.assertEqual(rows, 2)

  def test_latest_pointer_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      WriteLatestPointer(tmp, "run-42")
      self.assertEqual(ReadLatestPointer(tmp), "run-42")

  def test_file_hashing_family(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "blob.bin")
      with open(path, "wb") as fh:
        fh.write(b"payload")
      # The generalized hasher and its SHA-256 alias agree.
      self.assertEqual(GetFileHash(path), ComputeSha256Hash(path))
      self.assertEqual(len(GetFileHash(path, algorithm="md5")), 32)

  def test_json_serialization_atoms(self):
    # Best-effort converters and array digests are canonical here.
    import numpy as np
    self.assertEqual(ConvertToJsonSerializable(np.float32(1.5)), 1.5)
    payload = SimpleSerializeForJson({"a": [1, 2]})
    self.assertEqual(payload["a"], [1, 2])
    self.assertTrue(Callable := callable(PrintHyperParamsList))
    digestA = ComputeArrayDigest(np.zeros((10, 2)))
    self.assertEqual(digestA, ComputeArrayDigest(np.zeros((10, 2))))

  def test_run_directory_atoms(self):
    with tempfile.TemporaryDirectory() as tmp:
      # The resolver anchors relative paths to a run root.
      self.assertEqual(ResolvePath(r"r\a", rootPath=tmp), os.path.join(tmp, "r", "a"))
      os.makedirs(os.path.join(tmp, "run-1"), exist_ok=True)
      os.makedirs(os.path.join(tmp, "run-2"), exist_ok=True)
      # The latest-dir finder returns the newest complete run directory (full path).
      Path(tmp, "run-2", "summary.json").write_text("{}")
      self.assertEqual(FindLatestDirWith(tmp, "run-", "summary.json"), os.path.join(tmp, "run-2"))
      # Directories without the required artifact are skipped (run-1 has no summary).
      self.assertEqual(FindLatestDirWith(tmp, "run-", "missing.txt"), None)
      # Experiment tags are deterministic, filesystem-safe strings.
      tag = GenerateExperimentTag("exp")
      self.assertTrue(tag.startswith("exp"))
      # The disk-space guard returns a usable number on a real directory.
      free = WarnIfDiskLow(tmp)
      self.assertTrue((free == float("inf")) or (free >= 0))

  def test_matplotlib_settings_home(self):
    # The rcParams stylist is a canonical PlotsHelper callable.
    self.assertTrue(callable(UpdateMatplotlibSettings))


if (__name__ == "__main__"):
  unittest.main()
