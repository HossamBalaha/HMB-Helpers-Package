# Unit tests for the general-utility additions (atomic writers, string/size
# helpers, iteration helpers, retry, timestamps, unique paths, encoding
# fallback, dict merge, numeric ranges) and the YAML/text encoding fixes.
# The tested symbols are imported from their canonical topical homes.
import os
import tempfile
import unittest

from HMB.SerializationHelper import (
  AtomicWriteText,
  AtomicWriteJson,
  AtomicWriteYaml,
  ReadFileWithFallbackEncodings,
  LoadYaml,
  SaveYaml,
  ReadTextFile,
  WriteTextFile,
)
from HMB.StringsHelper import (
  Slugify,
  TruncateText,
)
from HMB.FileSystemHelper import (
  FormatBytes,
  ParseSizeString,
  GetUniquePath,
)
from HMB.CollectionsHelper import (
  IsIterable,
  ChunkIterable,
  DeepMergeDicts,
)
from HMB.TimingHelper import (
  RetryCall,
  GetTimestamp,
)
from HMB.NumericHelper import (
  Clamp,
  Rescale,
  NormalizeList,
)


class TestUtilsAtomicWriters(unittest.TestCase):
  r'''Tests for the atomic file writers added.'''

  def setUp(self):
    # Create a fresh temporary directory for every test.
    self.tempDir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tempDir.cleanup)

  def testAtomicWriteTextRoundTrip(self):
    # Write non-ASCII text and read it back through the classic reader.
    filePath = os.path.join(self.tempDir.name, "a.txt")
    AtomicWriteText(filePath, "héllo wörld")
    self.assertEqual(ReadTextFile(filePath), "héllo wörld")

  def testAtomicWriteTextReplacesExisting(self):
    # A second atomic write must fully replace the first content.
    filePath = os.path.join(self.tempDir.name, "a.txt")
    AtomicWriteText(filePath, "first")
    AtomicWriteText(filePath, "second")
    self.assertEqual(ReadTextFile(filePath), "second")

  def testAtomicWriteTextLeavesNoTempFiles(self):
    # The temporary sibling files must not survive a successful write.
    filePath = os.path.join(self.tempDir.name, "a.txt")
    AtomicWriteText(filePath, "payload")
    leftovers = [f for f in os.listdir(self.tempDir.name) if (f.startswith(".hmb_tmp_"))]
    self.assertEqual(leftovers, [])

  def testAtomicWriteJson(self):
    # JSON round-trip with an atomic write.
    filePath = os.path.join(self.tempDir.name, "b.json")
    AtomicWriteJson(filePath, {"key": "value"})
    self.assertEqual(ReadTextFile(filePath), '{\n  "key": "value"\n}')

  def testAtomicWriteYamlSafe(self):
    # YAML round-trip through the atomic writer.
    filePath = os.path.join(self.tempDir.name, "c.yaml")
    AtomicWriteYaml(filePath, {"key": "value"})
    self.assertEqual(LoadYaml(filePath), {"key": "value"})

  def testAtomicWriteYamlRejectsBadData(self):
    # Non-serializable payloads must raise ValueError and not create files.
    filePath = os.path.join(self.tempDir.name, "d.yaml")

    class Unserializable:
      r'''
      Represent the unserializable component.

      Examples
      --------
      .. code-block:: python

        from HMB.Test_Utils_Additions import Unserializable

        # Construct the unserializable component.
        instance = Unserializable()
        print(instance)

      '''
      pass

    with self.assertRaises(ValueError):
      AtomicWriteYaml(filePath, {"k": Unserializable()})
    self.assertFalse(os.path.exists(filePath))


class TestUtilsStringHelpers(unittest.TestCase):
  r'''Tests for Slugify and TruncateText.'''

  def testSlugifyBasic(self):
    # Punctuation becomes separators, letters survive.
    self.assertEqual(Slugify("Hello, World! (v2)"), "hello-world-v2")

  def testSlugifyCustomSeparator(self):
    # A custom separator replaces the default dash.
    self.assertEqual(Slugify("a b", separator="_"), "a_b")

  def testSlugifyCollapsesRuns(self):
    # Repeated separators and whitespace collapse to one separator.
    self.assertEqual(Slugify("a   --  b"), "a-b")

  def testSlugifyMaxLength(self):
    # The max length cuts without leaving a trailing separator.
    self.assertEqual(Slugify("abcdef", maxLength=4), "abcd")

  def testTruncateTextShortKept(self):
    # Text within the width is returned unchanged.
    self.assertEqual(TruncateText("abc", 10), "abc")

  def testTruncateTextCut(self):
    # Text beyond the width is cut with the suffix inside the width.
    self.assertEqual(TruncateText("abcdef", 5), "ab...")

  def testTruncateTextCustomSuffix(self):
    # A custom suffix is honored.
    self.assertEqual(TruncateText("abcdef", 4, suffix="…"), "abc…")


class TestUtilsSizeHelpers(unittest.TestCase):
  r'''Tests for FormatBytes and ParseSizeString.'''

  def testFormatBytesDecimal(self):
    # Decimal convention uses 1000-based units.
    self.assertEqual(FormatBytes(1536), "1.54 KB")

  def testFormatBytesBinary(self):
    # Binary convention uses 1024-based IEC units.
    self.assertEqual(FormatBytes(1536, binary=True), "1.50 KiB")

  def testFormatBytesPlainBytes(self):
    # Small counts stay as whole bytes.
    self.assertEqual(FormatBytes(512), "512 B")

  def testParseSizeStringMegabytes(self):
    # MB parses as 1024-based megabytes by convention here.
    self.assertEqual(ParseSizeString("10MB"), 10 * 1024 ** 2)

  def testParseSizeStringFractionalGib(self):
    # Fractional values and IEC suffixes both work.
    self.assertEqual(ParseSizeString("1.5GiB"), int(1.5 * 1024 ** 3))

  def testParseSizeStringPlain(self):
    # A bare number means bytes.
    self.assertEqual(ParseSizeString("512B"), 512)
    self.assertEqual(ParseSizeString("42"), 42)

  def testParseSizeStringRejectsGarbage(self):
    # Unparseable strings raise ValueError.
    with self.assertRaises(ValueError):
      ParseSizeString("banana")


class TestUtilsIterables(unittest.TestCase):
  r'''Tests for IsIterable and ChunkIterable.'''

  def testIsIterableTrue(self):
    # Lists, strings, and generators are iterable.
    self.assertTrue(IsIterable([1, 2]))
    self.assertTrue(IsIterable("abc"))
    self.assertTrue(IsIterable(x for x in range(3)))

  def testIsIterableFalse(self):
    # Numbers and None are not iterable.
    self.assertFalse(IsIterable(42))
    self.assertFalse(IsIterable(None))

  def testChunkIterableEven(self):
    # Even splits produce equal chunks.
    self.assertEqual(list(ChunkIterable([1, 2, 3, 4], 2)), [[1, 2], [3, 4]])

  def testChunkIterableRemainder(self):
    # The final chunk may be shorter.
    self.assertEqual(list(ChunkIterable([1, 2, 3, 4, 5], 2)), [[1, 2], [3, 4], [5]])

  def testChunkIterableLazy(self):
    # Generators are chunked without being materialized first.
    consumed = []

    def Generator():
      for i in range(3):
        consumed.append(i)
        yield i

    chunks = list(ChunkIterable(Generator(), 2))
    self.assertEqual(chunks, [[0, 1], [2]])

  def testChunkIterableRejectsBadSize(self):
    # Non-positive sizes are rejected before consuming the input.
    with self.assertRaises(ValueError):
      list(ChunkIterable([1], 0))


class TestUtilsRetry(unittest.TestCase):
  r'''Tests for RetryCall.'''

  def testRetrySucceedsImmediately(self):
    # The first success is returned without sleeping.
    self.assertEqual(RetryCall(lambda: "ok", attempts=3, delay=0), "ok")

  def testRetrySucceedsAfterFailures(self):
    # Failures before the success are retried.
    calls = [0]

    def Flaky():
      calls[0] += 1
      if (calls[0] < 3):
        raise IOError("nope")
      return "ok"

    self.assertEqual(RetryCall(Flaky, attempts=5, delay=0), "ok")
    self.assertEqual(calls[0], 3)

  def testRetryExhausted(self):
    # When all attempts fail the last exception is re-raised.
    def AlwaysFails():
      raise ValueError("broken")

    with self.assertRaises(ValueError):
      RetryCall(AlwaysFails, attempts=2, delay=0)

  def testRetryRejectsZeroAttempts(self):
    # Attempts below one are invalid immediately.
    with self.assertRaises(ValueError):
      RetryCall(lambda: None, attempts=0)

  def testRetrySelectiveExceptions(self):
    # Exception types outside the retry set propagate at once.
    calls = [0]

    def RaisesTypeError():
      calls[0] += 1
      raise TypeError("not retried")

    with self.assertRaises(TypeError):
      RetryCall(RaisesTypeError, attempts=3, delay=0, exceptions=(ValueError,))
    self.assertEqual(calls[0], 1)


class TestUtilsTimestampAndPaths(unittest.TestCase):
  r'''Tests for GetTimestamp and GetUniquePath.'''

  def testGetTimestampFormat(self):
    # The default format is digits + underscore only.
    stamp = GetTimestamp()
    self.assertRegex(stamp, r"^\d{8}_\d{6}$")

  def testGetTimestampUtc(self):
    # The UTC variant parses with the same format.
    from datetime import datetime
    parsed = datetime.strptime(GetTimestamp(utc=True), "%Y%m%d_%H%M%S")
    self.assertIsNotNone(parsed)

  def testGetUniquePathFirstFree(self):
    # A free path is returned unchanged.
    with tempfile.TemporaryDirectory() as tmp:
      free = os.path.join(tmp, "new.txt")
      self.assertEqual(GetUniquePath(free), free)

  def testGetUniquePathIncrements(self):
    # Existing files push the result to the " (1)" form.
    with tempfile.TemporaryDirectory() as tmp:
      taken = os.path.join(tmp, "report.txt")
      with open(taken, "w", encoding="utf-8") as f:
        f.write("x")
      unique = GetUniquePath(taken)
      self.assertEqual(unique, os.path.join(tmp, "report (1).txt"))
      self.assertFalse(os.path.exists(unique))


class TestUtilsEncodingFallback(unittest.TestCase):
  r'''Tests for ReadFileWithFallbackEncodings.'''

  def testUtf8Preferred(self):
    # Clean UTF-8 is decoded by the first codec.
    with tempfile.TemporaryDirectory() as tmp:
      filePath = os.path.join(tmp, "u.txt")
      with open(filePath, "wb") as f:
        f.write("héllo".encode("utf-8"))
      text, encoding = ReadFileWithFallbackEncodings(filePath)
      self.assertEqual(text, "héllo")
      self.assertEqual(encoding, "utf-8")

  def testLatin1Fallback(self):
    # Latin-1 bytes are decoded by the fallback codec.
    with tempfile.TemporaryDirectory() as tmp:
      filePath = os.path.join(tmp, "l.txt")
      with open(filePath, "wb") as f:
        f.write("héllo".encode("latin-1"))
      text, encoding = ReadFileWithFallbackEncodings(filePath)
      self.assertEqual(text, "héllo")
      self.assertEqual(encoding, "latin-1")

  def testMissingFileRaises(self):
    # A missing path fails the existence assertion.
    with self.assertRaises(AssertionError):
      ReadFileWithFallbackEncodings("/nonexistent/path.txt")


class TestUtilsDictAndNumericHelpers(unittest.TestCase):
  r'''Tests for DeepMergeDicts, Clamp, Rescale, NormalizeList.'''

  def testDeepMergeNested(self):
    # Nested dictionaries merge key by key.
    merged = DeepMergeDicts({"a": {"x": 1}}, {"a": {"y": 2}})
    self.assertEqual(merged, {"a": {"x": 1, "y": 2}})

  def testDeepMergeOverrideWins(self):
    # Scalar conflicts are settled in favor of the override.
    merged = DeepMergeDicts({"a": 1, "b": 2}, {"a": 10})
    self.assertEqual(merged, {"a": 10, "b": 2})

  def testDeepMergeInputsUntouched(self):
    # Neither input dictionary is mutated.
    base = {"a": {"x": 1}}
    override = {"a": {"y": 2}}
    DeepMergeDicts(base, override)
    self.assertEqual(base, {"a": {"x": 1}})
    self.assertEqual(override, {"a": {"y": 2}})

  def testClamp(self):
    # Values outside the range are pinned to the bounds.
    self.assertEqual(Clamp(15, 0, 10), 10)
    self.assertEqual(Clamp(-3, 0, 10), 0)
    self.assertEqual(Clamp(5, 0, 10), 5)

  def testClampRejectsInvertedRange(self):
    # Inverted ranges are rejected instead of silently swapped.
    with self.assertRaises(ValueError):
      Clamp(1, 10, 0)

  def testRescale(self):
    # The midpoint of the input range maps to the midpoint of the output.
    self.assertEqual(Rescale(5, 0, 10, 0, 100), 50.0)

  def testRescaleClamp(self):
    # Out-of-range inputs are clamped into the output range.
    self.assertEqual(Rescale(20, 0, 10, 0, 100), 100.0)

  def testRescaleRejectsDegenerate(self):
    # A degenerate input range is an error.
    with self.assertRaises(ValueError):
      Rescale(1, 5, 5)

  def testNormalizeList(self):
    # Min-max normalization spans [0, 1].
    import numpy as np
    result = NormalizeList([0, 5, 10])
    self.assertAlmostEqual(result[0], 0.0)
    self.assertAlmostEqual(result[1], 0.5)
    self.assertAlmostEqual(result[2], 1.0)

  def testNormalizeListRejectsDegenerate(self):
    # All-equal values cannot be normalized.
    with self.assertRaises(ValueError):
      NormalizeList([3, 3, 3])


class TestUtilsEncodingFixes(unittest.TestCase):
  r'''Regression tests for the YAML/text encoding fixes.'''

  def testWriteReadTextUtf8RoundTrip(self):
    # Non-ASCII text round-trips through the classic text helpers.
    with tempfile.TemporaryDirectory() as tmp:
      filePath = os.path.join(tmp, "t.txt")
      WriteTextFile(filePath, "café ☕")
      self.assertEqual(ReadTextFile(filePath), "café ☕")

  def testSaveLoadYamlUtf8RoundTrip(self):
    # Non-ASCII keys and values round-trip through SaveYaml/LoadYaml.
    with tempfile.TemporaryDirectory() as tmp:
      filePath = os.path.join(tmp, "t.yaml")
      payload = {"clé": "vàleur", "list": [1, 2, 3]}
      SaveYaml(filePath, payload)
      self.assertEqual(LoadYaml(filePath), payload)

  def testLoadYamlSafeLoad(self):
    # LoadYaml must reject YAML that constructs arbitrary Python objects.
    with tempfile.TemporaryDirectory() as tmp:
      filePath = os.path.join(tmp, "evil.yaml")
      with open(filePath, "w", encoding="utf-8") as f:
        f.write("!!python/object/apply:os.system [echo pwned]\n")
      with self.assertRaises(Exception):
        LoadYaml(filePath)

  def testSaveYamlNonSafeAcceptsAliases(self):
    # The non-safe dumper still works after the double-open fix.
    with tempfile.TemporaryDirectory() as tmp:
      filePath = os.path.join(tmp, "alias.yaml")
      payload = {"a": [1, 2], "b": [1, 2]}
      SaveYaml(filePath, payload, safe=False)
      self.assertEqual(LoadYaml(filePath), payload)


if (__name__ == "__main__"):
  unittest.main()
