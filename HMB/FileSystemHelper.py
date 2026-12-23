r'''
Helper module of the HMB Helpers Package covering file system helper.

'''

# Import the operating system interface for all path operations.
import os  # Standard library for file and directory operations.
# Import the type hints used by the filesystem helpers.
from typing import Any, Iterable, Optional, Union  # Type hints for annotations.


def FormatBytes(size: Union[int, float], binary: bool = False) -> Any:
  r'''
  Format a byte count as a human-readable string.

  Parameters:
    size (int or float): Number of bytes (negative values are preserved).
    binary (bool, Optional): When True use 1024-based (KiB/MiB) units; otherwise 1000-based (KB/MB). Default is False.


  Returns:
    str: Human-readable size such as "1.50 MB" or "1.40 MiB".

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import FormatBytes

    print(FormatBytes(1536))  # 1.54 KB
    print(FormatBytes(1536, binary=True))  # 1.50 KiB

  '''

  # Pick the divisor and unit labels for the requested convention.
  divisor = 1024.0 if (binary) else 1000.0
  units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"] if (binary) else ["B", "KB", "MB", "GB", "TB", "PB"]
  # Preserve the sign so negative sizes round-trip sensibly.
  sign = "-" if (size < 0) else ""
  magnitude: float = abs(float(size))
  # Walk up the unit ladder while the value still shrinks meaningfully.
  unitIndex = 0
  while (magnitude >= divisor and unitIndex < len(units) - 1):
    magnitude /= divisor
    unitIndex += 1
  # Choose a precision that avoids trailing zeros for whole bytes.
  if (unitIndex == 0):
    return f"{sign}{int(size)} {units[unitIndex]}"
  # Format fractional sizes with two decimals.
  return f"{sign}{magnitude:.2f} {units[unitIndex]}"


def ParseSizeString(sizeText: str) -> int:
  r'''
  Parse a human-readable size string (for example "10MB" or "1.5 GiB") into bytes.

  Parameters:
    sizeText (str): Size string consisting of a number followed by an optional unit (B, KB, MB, GB, TB, KiB, MiB, GiB, TiB; case-insensitive).


  Returns:
    int: The size converted to bytes (a plain count, so binary units use 1024 and decimal units use 1000).


  Raises:
    ValueError: If the string cannot be parsed.

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import ParseSizeString

    print(ParseSizeString("10MB"))  # 10000000
    print(ParseSizeString("1.5GiB"))  # 1610612736

  '''

  # Import the regular expression module to split the numeric part from the unit.
  import re

  # Match an optional sign, a number, and a trailing unit made of letters.
  match = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$", str(sizeText))
  if (match is None):
    raise ValueError(f"Cannot parse size string: {sizeText!r}")
  # Convert the numeric part to float so fractional sizes are supported.
  value = float(match.group(1))
  # Normalize the unit to uppercase without the "I" of IEC prefixes.
  unit = match.group(2).upper().replace("I", "")
  # Multiplication table for the supported units (empty means plain bytes).
  factors = {
    "" : 1,
    "B": 1,
    "K": 1024, "KB": 1024,
    "M": 1024 ** 2, "MB": 1024 ** 2,
    "G": 1024 ** 3, "GB": 1024 ** 3,
    "T": 1024 ** 4, "TB": 1024 ** 4,
    "P": 1024 ** 5, "PB": 1024 ** 5,
  }
  # Reject units the table does not know about.
  if (unit not in factors):
    raise ValueError(f"Unknown size unit in: {sizeText!r}")
  # Scale the value and return it as an integral byte count.
  return int(value * factors[unit])


def GetUniquePath(basePath: str) -> Any:
  r'''
  Return a path that does not collide with existing files by appending " (1)", " (2)", ... before the extension.

  Parameters:
    basePath (str): Desired path (for example "results/model.pth").


  Returns:
    str: A path with the same directory and extension, guaranteed not to exist at call time.

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import GetUniquePath

    # With "report.txt" already existing in the target directory.
    print(GetUniquePath("report.txt"))  # report (1).txt

  '''

  # Split the requested path into directory, stem, and extension.
  directory = os.path.dirname(basePath) or "."
  fileName = os.path.basename(basePath)
  stem, ext = os.path.splitext(fileName)
  # Start with the requested path itself.
  candidate = basePath
  counter = 1
  # Keep incrementing the parenthetical suffix while the candidate exists.
  while (os.path.exists(candidate)):
    candidate = os.path.join(directory, f"{stem} ({counter}){ext}")
    counter += 1
  # Return the first free path.
  return candidate


def EnsureDirectory(path: str) -> str:
  r'''
  Create a directory (and parents) if it does not exist and return the path.

  This is a thin, race-tolerant wrapper around :func:`os.makedirs` with
  ``exist_ok=True``: concurrent creators do not raise, while real failures
  (permissions, a file occupying the path) still propagate.

  Parameters:
    path (str or os.PathLike): Directory path to create.


  Returns:
    str: The directory path that now exists, as a string.

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import EnsureDirectory
    EnsureDirectory("outputs/runs/run-001")

  '''

  # Create the directory tree, tolerating concurrent creation.
  os.makedirs(path, exist_ok=True)
  # Return the path for call chaining.
  return str(path)


def ListFiles(directory: str, extensions: Optional[Iterable] = None, recursive: bool = False,
              fullPath: bool = True) -> Any:
  r'''
  List files in a directory, optionally filtered by extension and recursion.

  Parameters:
    directory (str): Directory to scan.
    extensions (iterable, Optional): Case-insensitive extensions to keep (with or without the leading dot). Default is None (all files).
    recursive (bool, Optional): Whether to walk subdirectories. Default is False.
    fullPath (bool, Optional): Whether to return absolute paths instead of bare names. Default is True.


  Returns:
    list: Sorted list of matching file paths (or names).

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import ListFiles
    ListFiles("data", extensions=[".png", ".jpg"])

  '''

  import glob as _glob

  # Normalize the extension filter into a lowercase set with leading dots.
  exts = None
  if (extensions is not None):
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in extensions}
  # Choose a recursive or flat walk.
  pattern = "**/*" if recursive else "*"
  matches = _glob.glob(os.path.join(directory, pattern), recursive=recursive)
  # Keep only regular files.
  files = [m for m in matches if os.path.isfile(m)]
  # Apply the extension filter when requested.
  if (exts is not None):
    files = [f for f in files if os.path.splitext(f)[1].lower() in exts]
  # Sort for deterministic output regardless of file system order.
  files.sort()
  # Return either absolute paths or bare file names.
  if (fullPath):
    return [os.path.abspath(f) for f in files]
  return [os.path.basename(f) for f in files]


def GetDirectorySize(directory: str) -> Any:
  r'''
  Compute the total size, in bytes, of all files inside a directory tree.

  Parameters:
    directory (str): Directory to measure.


  Returns:
    int: Total size in bytes (0 when the directory is empty or missing).

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import GetDirectorySize
    GetDirectorySize("outputs")  # -> 1048576

  '''

  # Accumulate sizes across the tree, ignoring missing paths gracefully.
  total = 0
  for root, _, files in os.walk(directory):
    for name in files:
      path = os.path.join(root, name)
      try:
        total += os.path.getsize(path)
      except OSError:
        # Skip files that vanish or are unreadable mid-walk.
        continue
  # Return the accumulated size.
  return total


def SanitizeFileName(name: Any, replacement: str = "-", maxLength: Optional[int] = None) -> Any:
  r'''
  Sanitize a string so it is safe to use as a file name on common platforms.

  Characters that are problematic on Windows, macOS, or Linux (path separators,
  colons, wildcards, control characters) are replaced, leading/trailing dots
  and spaces are trimmed, and reserved device names (CON, PRN, AUX, NUL,
  COM1-9, LPT1-9) are prefixed with an underscore.

  Parameters:
    name (str): Proposed file name (without directory components).
    replacement (str, Optional): Replacement string for invalid characters. Default is "-".
    maxLength (int, Optional): If set, truncates the result to this length. Default is None.


  Returns:
    str: A sanitized file name safe for common file systems.

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import SanitizeFileName
    SanitizeFileName("my<report>*2026?.txt")  # -> "my-report-2026-.txt"

  '''

  import re

  # Guard against non-string inputs by stringifying them once.
  name = str(name)
  # Replace characters that are invalid or dangerous in file names.
  sanitized = re.sub(r'[\\/:*?"<>|\x00-\x1f]', replacement, name)
  # Collapse replacement runs introduced by adjacent invalid characters.
  if (replacement):
    sanitized = re.sub(re.escape(replacement) + "{2,}", replacement, sanitized)
  # Strip leading/trailing dots, spaces, and dangling replacement characters.
  sanitized = sanitized.strip(" ." + (replacement if replacement else ""))
  # Fall back to a non-empty default when nothing survives sanitization.
  if (not sanitized or (replacement and set(sanitized) <= set(replacement))):
    sanitized = "unnamed"
  # Prefix Windows reserved device names so they remain usable as files.
  reserved = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
  if (sanitized.upper() in reserved):
    sanitized = "_" + sanitized
  # Optionally truncate while keeping the extension intact when possible.
  if (maxLength is not None and len(sanitized) > maxLength):
    root, dot, ext = sanitized.rpartition(".")
    if (dot and len(ext) <= 10 and len(root) > 0):
      sanitized = root[:maxLength - len(ext) - 1] + "." + ext
    else:
      sanitized = sanitized[:maxLength]
  # Return the sanitized name.
  return sanitized


def DownloadFile(url, outputPath, timeout=60, retries=3, backoffFactor=1.5, chunkSize=8192):
  r'''
  Download a file from a URL to a local path with retries and streaming.

  The download is streamed in chunks so large files do not fit in memory, and
  transient failures (transport faults, HTTP 5xx, rate limiting) are retried
  with exponential backoff before the function gives up. Permanent client
  errors such as 404 fail immediately without burning retries. Partial files
  from failed attempts are removed.

  Parameters:
    url (str): URL of the file to download.
    outputPath (str or Path): Destination file path; parent directories are created.
    timeout (int, Optional): Per-request timeout in seconds. Default is 60.
    retries (int, Optional): Maximum number of attempts. Default is 3.
    backoffFactor (float, Optional): Multiplier for the exponential wait between retries. Default is 1.5.
    chunkSize (int, Optional): Streaming chunk size in bytes. Default is 8192.


  Returns:
    str: The path the file was written to.


  Raises:
    ValueError: If the URL scheme is not http/https or retries is negative.
    RuntimeError: If all attempts fail.

  Examples
  --------
  .. code-block:: python

    from HMB.FileSystemHelper import DownloadFile
    DownloadFile("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv", "downloads/tips.csv")

  '''

  # Import the HTTP machinery lazily so importing Utils stays lightweight.
  import time
  import urllib.request
  from urllib.parse import urlparse

  # Validate the URL scheme before doing any network work.
  scheme = urlparse(str(url)).scheme.lower()
  if (scheme not in ("http", "https")):
    raise ValueError(f"Only http/https URLs are supported, got scheme {scheme!r}")
  if (int(retries) < 0):
    raise ValueError(f"retries must be >= 0, got {retries}")
  # Make sure the destination directory exists.
  outputPath = os.path.abspath(str(outputPath))
  os.makedirs(os.path.dirname(outputPath) or ".", exist_ok=True)
  # Attempt the download with exponential backoff between failures.
  lastError = None
  for attempt in range(int(retries) + 1):
    try:
      request = urllib.request.Request(str(url), headers={"User-Agent": "HMB-Helpers-Package"})
      with urllib.request.urlopen(request, timeout=timeout) as response, open(outputPath, "wb") as out:
        while (True):
          chunk = response.read(chunkSize)
          if (not chunk):
            break
          out.write(chunk)
      return outputPath
    except Exception as error:
      # Remember the failure and clean the partial file before retrying.
      lastError = error
      if (os.path.exists(outputPath)):
        os.remove(outputPath)
      # Fail fast on permanent client errors (404 and friends); transport.
      # faults and transient server responses (5xx, 429) are retried.
      statusCode = getattr(error, "code", None)
      if (isinstance(statusCode, int) and 400 <= statusCode < 500 and statusCode != 429):
        raise RuntimeError(f"Download failed with HTTP {statusCode} (not retried): {url}") from error
      if (attempt < int(retries)):
        time.sleep(backoffFactor * (2 ** attempt))
  raise RuntimeError(f"Download failed after {retries + 1} attempt(s): {url}") from lastError


def FindDuplicates(paths, hashAlgorithm="sha256", followLinks=True):
  r'''
  Content-hash duplicate file finder across a list of paths.

  Parameters:
    paths (list): Files and/or directories to scan (directories are walked).
    hashAlgorithm (str, optional): Any hashlib algorithm name. Default is
    ``"sha256"``.
    followLinks (bool, optional): Follow directory symlinks when walking.
    Default is ``True``.


  Returns:
    dict: ``{"groups": [[path, ...], ...]}`` — one list per set of
    duplicates, sorted by size (largest groups first).

  Examples
  --------
  .. code-block:: python

    import tempfile
    from pathlib import Path
    from HMB.FileSystemHelper import FindDuplicates

    with tempfile.TemporaryDirectory() as d:
      _ = Path(d, "a.txt").write_text("same")
      _ = Path(d, "b.txt").write_text("same")
      result = FindDuplicates([d])
      print(len(result["groups"]))  # 1

  '''
  import os
  from collections import defaultdict
  candidates = []
  for p in paths:
    if (os.path.isdir(p)):
      for root, dirs, files in os.walk(p, followlinks=followLinks):
        for f in files:
          candidates.append(os.path.join(root, f))
    elif (os.path.isfile(p)):
      candidates.append(p)
  # Import the canonical file hasher from its module home.
  from HMB.SerializationHelper import GetFileHash
  byHash = defaultdict(list)
  for path in candidates:
    try:
      digest = GetFileHash(path, algorithm=hashAlgorithm)
    except OSError:
      continue
    if (digest):
      byHash[digest].append(path)
  groups = sorted((sorted(g) for g in byHash.values() if (len(g) > 1)), key=len, reverse=True)
  return {"groups": groups}
