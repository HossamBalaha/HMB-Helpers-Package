r'''
Helper module of the HMB Helpers Package covering initializations.

'''

IMAGE_SUFFIXES = {
  ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif", ".webp",
  ".JPG", ".JPEG", ".PNG", ".BMP", ".TIFF", ".TIF", ".GIF", ".WEBP"
}

VIDEO_SUFFIXES = {
  ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".mpeg", ".mpg", ".webm",
  ".MP4", ".AVI", ".MOV", ".MKV", ".FLV", ".WMV", ".MPEG", ".MPG", ".WEBM"
}


def CheckInstalledModules(modules):
  r'''
  Check if the specified modules are installed and can be imported.
  This function attempts to import each module in the provided list and prints the result.

  Parameters:
    modules (list): A list of module names (as strings) to check for installation.


  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import CheckInstalledModules

    # Check if the specified modules are installed and can be imported.
    CheckInstalledModules(modules=[1, 2, 3])

  '''

  for module in modules:
    print(f"Checking if module '{module}' is installed...")
    try:
      __import__(module)
      print(f"- Module '{module}' is installed and can be imported.")
    except ImportError:
      raise ImportError(
        f"- Module '{module}' is not installed. "
        f"Try to install it using 'pip install {module}' or search for installation instructions online."
      )


def SetMaxTextChunkSize(maxChunkSize=100 * (1024 ** 2)):
  r'''
  Set the maximum size for text chunks in PNG images.
  This is useful for controlling the size of metadata stored in PNG files.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import SetMaxTextChunkSize

    # Set the maximum size for text chunks in PNG images.
    SetMaxTextChunkSize(maxChunkSize=None)

  '''

  from PIL import PngImagePlugin

  # Set the maximum size for text chunks in PNG images to 100 MB.
  # This is useful for controlling the size of metadata stored in PNG files.
  # The default value is set to 100 MB (100 * 1024 * 1024 bytes).
  # Adjust this value as needed based on your requirements.
  PngImagePlugin.MAX_TEXT_CHUNK = maxChunkSize


def SetEnvironmentVariables(defaultThreads=6):
  r'''
  Set environment variables to control the number of threads used by libraries like OpenBLAS, MKL, and OMP.
  This is useful for optimizing performance and avoiding excessive CPU usage.

  Parameters:
    defaultThreads (int, Optional): Thread cap written to the environment. The historical
    default was a hardcoded 6; pass your own value (e.g. os.cpu_count) on machines
    where 6 is not appropriate.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import SetEnvironmentVariables

    # Set environment variables to control the number of threads used by libraries like OpenBLAS, MKL,...
    SetEnvironmentVariables(defaultThreads=6)

  '''

  import os

  # Set the number of threads for OpenBLAS, MKL, and OMP to a default value.
  # This helps in controlling the parallelism and resource usage of these libraries.
  # Adjust the value as needed based on your system's capabilities.
  os.environ["OPENBLAS_NUM_THREADS"] = f"{defaultThreads}"
  os.environ["MKL_NUM_THREADS"] = f"{defaultThreads}"
  os.environ["OMP_NUM_THREADS"] = f"{defaultThreads}"
  os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
  # Maximize the number of threads used by PyTorch.
  # This is useful for optimizing performance on multi-core CPUs.
  os.environ["PYTORCH_MAX_NUM_THREADS"] = f"{defaultThreads}"
  # Set the number of threads for NumPy to a default value.
  # This helps in controlling the parallelism and resource usage of NumPy.
  os.environ["NUMEXPR_NUM_THREADS"] = f"{defaultThreads}"


def MaximizeThreads():
  r'''
  Maximize the number of threads used by libraries like OpenBLAS, MKL, and OMP.
  This is useful for optimizing performance on multi-core CPUs.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import MaximizeThreads

    # Maximize the number of threads used by libraries like OpenBLAS, MKL, and OMP.
    MaximizeThreads()

  '''

  import multiprocessing

  # Get the maximum number of threads available on the system.
  # This is useful for optimizing performance on multi-core CPUs.
  maxThreads = multiprocessing.cpu_count() - 1
  # Set the number of threads for OpenBLAS, MKL, and OMP to the maximum value.
  SetEnvironmentVariables(defaultThreads=maxThreads)


def IgnoreWarnings():
  r'''
  Suppress all warnings globally.
  This function uses the `shutup` library to suppress warnings from various libraries.


  Returns:
    Any: The computed result (type depends on the inputs).

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import IgnoreWarnings

    # Suppress all warnings globally.
    result = IgnoreWarnings()
    print(result)

  '''

  import warnings, shutup, os

  # Capture the pristine warnings.warn before the shutup library replaces it so the compatibility wrapper closes over the real callable.
  pristineWarn = warnings.warn

  # Suppress all warnings using the `shutup` library.
  shutup.please()

  # Restore the pristine warnings.warn that shutup replaced with its rigid _warn stub (message, category, stacklevel, source) because the stub rejects modern keyword arguments such as skip_file_prefixes and crashes matplotlib's tight_layout on Python 3.12+.
  warnings.warn = pristineWarn

  # Suppress all warnings globally.
  warnings.filterwarnings("ignore")

  # Wrap warnings.warn into a shutup-compatible shim: it accepts and drops every keyword the active warn callable may not understand (skip_file_prefixes, source, ...) so matplotlib and other libraries calling the modern signature never raise a TypeError under any shutup state.
  def warn(*args, **kwargs):
    r'''
    Execute ``warn``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      the result of `pristineWarn(...)` when the arguments are accepted, otherwise None with the failure swallowed silently (warnings are being suppressed anyway).

    Examples
    --------
    .. code-block:: python

      from HMB.Initializations import warn

      # Execute ``warn``.
      result = warn(args=1)
      print(result)

    '''

    # Drop keyword arguments the pristine warnings.warn does not accept (matplotlib passes skip_file_prefixes on modern versions).
    acceptedKeywords = ("message", "category", "stacklevel", "source", "skip_file_prefixes")
    filteredKwargs = {key: value for key, value in kwargs.items() if (key in acceptedKeywords)}
    # Guard against callers passing a non-tuple skip_file_prefixes (the pristine warn validates the type) by silently dropping it.
    skipFilePrefixes = filteredKwargs.get("skip_file_prefixes")
    if ((skipFilePrefixes is not None) and (not isinstance(skipFilePrefixes, tuple))):
      # Remove the malformed keyword instead of letting the pristine callable raise.
      filteredKwargs.pop("skip_file_prefixes", None)
    # Invoke the pristine callable and swallow any residual signature mismatch because warnings are being suppressed anyway.
    try:
      # Prefer the pristine callable captured before shutup replaced it.
      return pristineWarn(*args, **filteredKwargs)
    except TypeError:
      # Return None when the pristine callable still rejects the filtered call (the warning is being suppressed regardless).
      return None

  # Install the compatibility shim over the pristine callable.
  warnings.warn = warn

  # Disable the TF warnings.
  # This is useful for TensorFlow users to suppress warnings related to TensorFlow.
  # Set the logging level to ERROR to suppress all warnings.
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow warnings.
  os.environ["TF_CPP_MIN_VLOG_LEVEL"] = "3"  # Suppress TensorFlow verbose logging.


def SeedEverything(seed=42, deterministic=True, benchmark=True):
  r'''
  Seed everything for reproducibility.
  This function sets the random seed for various libraries to ensure consistent results across runs.

  Parameters:
    seed (int): The random seed to use for seeding.
    deterministic (bool): If True, sets cuDNN to be deterministic.
    benchmark (bool): If True, enables cuDNN benchmark mode.


  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import SeedEverything

    # Seed everything for reproducibility.
    SeedEverything(seed=42)

  '''

  import numpy as np
  import random, os, torch

  # Set the random seed for reproducibility.
  os.environ["PYTHONHASHSEED"] = str(seed)
  random.seed(seed)  # Set the random seed for Python's built-in random module to ensure reproducibility.
  np.random.seed(seed)  # Set the random seed for NumPy to ensure reproducibility.
  torch.manual_seed(seed)  # Set the random seed for PyTorch to ensure reproducibility.
  # Check if CUDA is available for GPU operations.
  if (torch.cuda.is_available()):
    torch.cuda.manual_seed(seed)  # Set the random seed for CUDA to ensure reproducibility on GPU.
    torch.cuda.manual_seed_all(seed)  # Set the random seed for all GPUs to ensure reproducibility across multiple GPUs.

  # If cuDNN is available, set the random seed for cuDNN to ensure reproducibility.
  # This is useful for models that use cuDNN for optimized performance on NVIDIA GPUs.
  if (torch.backends.cudnn.is_available()):
    # Set the random seed for cuDNN to ensure reproducibility.
    # This is useful for models that use cuDNN for optimized performance on NVIDIA GPUs.
    # Setting this to True ensures that the same operations will produce the same results,
    # even if the hardware or software configuration changes.
    # This is useful for debugging and testing purposes.
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = deterministic
    # However, it may lead to slower performance in some cases.
    # If you want to disable this behavior, set it to False.
    # torch.backends.cudnn.deterministic = False.
    # PyTorch uses cuDNN for optimized performance on NVIDIA GPUs.
    # Enabling torch.backends.cudnn.benchmark allows cuDNN to find the optimal algorithms.
    # for your specific model and hardware configuration.
    # This allows cuDNN to select the best algorithms for the hardware and input sizes,
    # which can improve performance.
    torch.backends.cudnn.benchmark = benchmark


# However, setting this to True may lead to non-deterministic results,
# especially if the input sizes change frequently.
# If you want to ensure reproducibility, set it to False.
# torch.backends.cudnn.benchmark = False.


def DoRandomSeeding(verbose=False):
  r'''
  Perform random seeding for reproducibility.
  This function sets the random seed for various libraries to ensure consistent results across runs.

  Parameters:
    verbose (bool): If True, prints the random seed used for seeding. This is useful for tracking the seed value in logs or outputs for reproducibility purposes.


  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import DoRandomSeeding

    # Perform random seeding for reproducibility.
    DoRandomSeeding(verbose=False)

  '''

  import numpy as np

  # Set the random seed for reproducibility.
  maxInt = np.iinfo(np.int32).max
  rndNumber = np.random.randint(0, maxInt)
  SeedEverything(seed=rndNumber)
  if (verbose):
    print(f"Random seed set to: {rndNumber}")


def IncreaseSysRecursionLimit(limit=10000):
  r'''
  Increase the system recursion limit to allow deeper recursive calls.
  This is useful for algorithms that require deep recursion, such as certain tree or graph algorithms.

  Parameters:
    limit (int): The new recursion limit to set.


  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import IncreaseSysRecursionLimit

    # Increase the system recursion limit to allow deeper recursive calls.
    IncreaseSysRecursionLimit(limit=10000)

  '''

  import sys

  # Set the maximum recursion depth to a higher value.
  # This allows for deeper recursive calls without hitting the recursion limit.
  sys.setrecursionlimit(int(limit))
  print(f"System recursion limit increased to {limit}.")


# To initialize the environment, call the functions:
# IgnoreWarnings # Suppress all warnings globally.
# DownloadNLTKPackages # Download necessary NLTK packages for text processing.
# SetMaxTextChunkSize(maxChunkSize=100 * (1024 ** 2)) # Set the maximum size for text chunks in PNG images.
# MaximizeThreads # Set the maximum number of threads available on the system.
# DoRandomSeeding # Set the random seed for reproducibility.
# ShowGPUUtilization # Show GPU utilization at the start.

# # -------------------------------------------------- #
# # Suppress all warnings globally.
# IgnoreWarnings.
# print("All warnings should be suppressed.").
# print("Downloading NLTK packages...").
# # Download necessary NLTK packages for text processing.
# DownloadNLTKPackages.
# # Maximum integer value for 32-bit integers.
# maxInt = np.iinfo(np.int32).max.
# # Set the random seed for reproducibility.
# rndNumber = np.random.randint(0, maxInt).
# SeedEverything(seed=rndNumber).
# print("Random seed set to:", rndNumber).
# # Set the maximum size for text chunks in PNG images.
# SetMaxTextChunkSize(maxChunkSize=100 * (1024 ** 2)).
# print("Maximum text chunk size set to 100 MB.").
# # Get the maximum number of threads available on the system.
# # Leave one thread free for the OS.
# defaultThreads = multiprocessing.cpu_count - 1.
# print("Setting default threads to:", defaultThreads).
# # Set environment variables for thread control.
# SetEnvironmentVariables(defaultThreads=defaultThreads).
# # Show GPU utilization at the start.
# # ShowGPUUtilization.
# # -------------------------------------------------- #


def GetSystemInfo(asString=True):
  r'''
  Collect a reproducibility snapshot of the host system.

  Gathers Python version, platform, CPU count, total RAM, and the package
  version into one structure, which experiment trackers log alongside results
  so runs can be reproduced and debugged on the machine that produced them.

  The host fields come from the shared ``_CollectHostSnapshot``
  collector, the same single source used by ``GetEnvironmentReport`` in this
  module, so the two helpers can never drift apart.

  Parameters:
    asString (bool, Optional): Return a formatted multi-line string when True,
      the raw dict when False. Default is True.

  Returns:
    str or dict: The system snapshot.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import GetSystemInfo
    print(GetSystemInfo)

  '''

  # Use the module-local shared collector (moved into Initializations in this release).
  # Collect the snapshot with the processor and implementation extras this helper always reported.
  info = _CollectHostSnapshot(includeProcessor=True, includeImplementation=True)
  # Format on request.
  if (asString):
    return "\n".join(f"{key}: {value}" for key, value in info.items())
  return info


def GetEnvVariable(name, default=None, cast=None, required=False):
  r'''
  Read an environment variable with optional casting and required handling.

  Centralizes the environment-variable conventions documented in
  ``.env.example``: values are read once, optionally cast to ``int``, ``float``,
  ``bool`` or ``str`` (with case-insensitive true/false/1/0 parsing), and either
  a default is returned or an error is raised when the variable is unset.

  Parameters:
    name (str): Environment variable name.
    default (Any, Optional): Value returned when the variable is unset and not required. Default is None.
    cast (type or callable, Optional): Type to cast the raw string to; one of int, float, bool, str. Default is None (raw string).
    required (bool, Optional): When True, an unset variable raises instead of returning the default. Default is False.


  Returns:
    Any: The cast value, the default, or the raw string.


  Raises:
    ValueError: If the variable is required but unset, or the cast fails.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import GetEnvVariable
    GetEnvVariable("HMB_VERBOSITY", default=1, cast=int)
    GetEnvVariable("HMB_CACHE_DIR", required=True)

  '''

  # Import the standard os module for environment access.
  import os

  # Read the raw string once.
  raw = os.environ.get(name)
  if (raw is None or raw == ""):
    # A required variable must exist; otherwise fall back to the default.
    if (required):
      raise ValueError(f"Required environment variable is not set: {name}")
    return default
  # No cast requested: return the raw string.
  if (cast is None):
    return raw
  # Boolean casting accepts the usual textual spellings.
  if (cast is bool):
    lowered = raw.strip().lower()
    if (lowered in ("1", "true", "yes", "on")):
      return True
    if (lowered in ("0", "false", "no", "off")):
      return False
    raise ValueError(f"Cannot cast {name}={raw!r} to bool")
  try:
    return cast(raw)
  except (TypeError, ValueError) as error:
    raise ValueError(f"Cannot cast {name}={raw!r} to {cast.__name__}: {error}") from error


def GetGitInfo(repositoryPath="."):
  r'''
  Collect the git revision state of a working tree.

  Reads the currently checked-out branch, the short commit hash, whether
  the tree is dirty, and the latest tag using the git CLI. Recording this
  information alongside experiment outputs makes results reproducible and
  traceable to an exact source state.

  Parameters:
    repositoryPath (str, optional): Path to the repository working tree. Default is the current directory.

  Returns:
    dict: A dictionary with keys "branch", "commit", "dirty", "tag", and "gitVersion".
    Values are None when git is unavailable or the path is not a repository, except
    "dirty" which is then False and "gitVersion" which is an empty string.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import GetGitInfo
    info = GetGitInfo(".")
    sorted(info.keys) == ["branch", "commit", "dirty", "gitVersion", "tag"]
    # True

  '''
  import subprocess
  # Helper that runs one git query and returns stripped output or None.
  def runGit(*args):
    r'''
    Run one git query and return its stripped stdout, or None on failure.

    Examples
    --------
    .. code-block:: python

      from HMB.Initializations import runGit

      # Run one git query and return its stripped stdout, or None on failure.
      runGit(args=1)

    '''
    try:
      result = subprocess.run(
        ["git", *args],
        cwd=str(repositoryPath),
        capture_output=True, text=True, timeout=10,
      )
      return result.stdout.strip() if (result.returncode == 0) else None
    except Exception:
      return None

  # Collect the branch name ("HEAD" when detached).
  branch = runGit("rev-parse", "--abbrev-ref", "HEAD")
  # Collect the short commit hash.
  commit = runGit("rev-parse", "--short", "HEAD")
  # Detect uncommitted changes in the working tree.
  status = runGit("status", "--porcelain")
  dirty = bool(status) if (status is not None) else False
  # Collect the most recent reachable tag, if any.
  tag = runGit("describe", "--tags", "--abbrev=0")
  # Collect the git version string for the report.
  gitVersion = runGit("--version") or ""
  return {
    "branch"    : branch,
    "commit"    : commit,
    "dirty"     : dirty,
    "tag"       : tag,
    "gitVersion": gitVersion,
  }


def _CollectHostSnapshot(includeProcessor=False, includeImplementation=False):
  r'''
  Collect the shared host-system snapshot used by both environment report helpers.

  Gathers the interpreter version, platform, machine tag, CPU count, total RAM
  (via /proc/meminfo, then psutil), and the HMB package version into one
  dictionary, so :func:`GetEnvironmentReport` and the Initializations
  :func:`GetSystemInfo` helper share a single collection path instead of two
  near-identical ones.

  Parameters:
    includeProcessor (bool, Optional): Also collect the platform processor string. Default is False.
    includeImplementation (bool, Optional): Also collect the Python implementation name. Default is False.

  Returns:
    dict: The shared snapshot fields.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import _CollectHostSnapshot

    # Collect the shared host-system snapshot used by both environment report helpers.
    result = _CollectHostSnapshot(includeProcessor=False)
    print(result)

  '''

  # Import the platform helpers lazily so the module import stays cheap.
  import platform
  import os

  # Build the shared snapshot fields.
  snapshot = {
    "pythonVersion": platform.python_version(),
    "platform"     : platform.platform(),
    "machine"      : platform.machine(),
    "cpuCount"     : os.cpu_count(),
    "hmbVersion"   : None,
  }
  # Include the optional processor string on request.
  if (includeProcessor):
    snapshot["processor"] = platform.processor() or "unknown"
  # Include the optional implementation name on request.
  if (includeImplementation):
    snapshot["pythonImplementation"] = platform.python_implementation()
  # Read the package version from the single source of truth when importable.
  try:
    from HMB.version import __version__ as HmbVersion
    snapshot["hmbVersion"] = HmbVersion
  except (ImportError, AttributeError):
    pass
  # Read total RAM via /proc/meminfo when available (Linux), else psutil.
  try:
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
      for line in handle:
        if (line.startswith("MemTotal:")):
          snapshot["totalRAMGB"] = round(int(line.split()[1]) / 1024 / 1024, 2)
          break
  except OSError:
    try:
      import psutil
      snapshot["totalRAMGB"] = round(psutil.virtual_memory().total / 1024 ** 3, 2)
    except ImportError:
      snapshot["totalRAMGB"] = None
  # Return the collected snapshot.
  return snapshot


def GetEnvironmentReport():
  r'''
  Summarize the Python runtime environment for reproducibility logs.

  Combines interpreter metadata (version, executable, platform), CPU core
  count, memory totals, selected key library versions, and the HMB package
  version itself into one plain dictionary. The report is JSON-serializable
  so it can be attached to experiment records or logged at run start.

  The host fields (interpreter, platform, CPU, RAM, package version) come from
  the shared :func:`_CollectHostSnapshot` collector, the same single source
  used by ``HMB.Initializations.GetSystemInfo``.

  Returns:
    dict: Keys include "pythonVersion", "pythonExecutable", "platform",
    "machine", "cpuCount", "totalMemoryGB", "hmbVersion", and a
    "libraries" sub-dictionary with the versions of the libraries that are
    importable in the current interpreter.

  Examples
  --------
  .. code-block:: python

    from HMB.Initializations import GetEnvironmentReport
    report = GetEnvironmentReport
    "pythonVersion" in report and "libraries" in report
    # True

  '''

  import sys
  # Collect the shared host snapshot once.
  snapshot = _CollectHostSnapshot()
  # Probe the libraries whose versions are most often needed in reports.
  probed = ["numpy", "pandas", "scipy", "matplotlib", "cv2", "PIL", "sklearn", "torch", "tensorflow"]
  libraries = {}
  for moduleName in probed:
    try:
      module = __import__(moduleName)
      version = getattr(module, "__version__", None)
      libraries[moduleName] = str(version) if (version is not None) else "present"
    except Exception:
      libraries[moduleName] = "absent"
  # Merge the snapshot with the executable and library probe results.
  return {
    **snapshot,
    "pythonExecutable": sys.executable,
    "libraries"       : libraries,
  }
