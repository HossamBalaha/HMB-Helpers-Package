import time, signal
from threading import Thread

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
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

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


def UpdateMatplotlibSettings(
  fontSize=16,
  dpi=720,
  figSize=None,
  silent=True,
  snsStyle="whitegrid",
):
  r'''
  Update Matplotlib settings for better visualization.
  This function sets various parameters in Matplotlib to improve the appearance of plots.
  It configures figure resolution, font styles, grid settings, and line properties.

  Parameters:
    fontSize (int): The default font size to use for plot elements.
    dpi (int): The dots per inch (DPI) setting for figure resolution.
    figSize (tuple): The default figure size (width, height) in inches. If None, the default Matplotlib size is used.
    silent (bool): If True, suppresses the output of the updated settings. If False, prints the updated settings to
      the console.
    snsStyle (str): The Seaborn style to set for the plots (e.g., "whitegrid", "darkgrid", "ticks", etc.).
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import seaborn as sns
  import matplotlib as mpl
  from cycler import cycler
  import matplotlib.pyplot as plt

  # Preferred serif fonts (preserve original preferences, but we'll fall back to system-available serifs)
  fontSerif = [
    "Times New Roman", "Georgia", "Garamond", "Palatino", "Bookman", "New Century Schoolbook",
    # Common Linux-friendly fallbacks (checked at runtime)
    "DejaVu Serif", "Liberation Serif", "Noto Serif", "FreeSerif",
  ]

  # Set the default Seaborn style for the plots.
  # Ensure grid is enabled and set the requested seaborn style.
  sns.set(style=snsStyle, rc={"axes.grid": True})
  sns.set_context(
    "paper",
    rc={
      "font.size"       : fontSize,
      "axes.titlesize"  : fontSize,
      "axes.labelsize"  : fontSize,
      "xtick.labelsize" : fontSize,
      "ytick.labelsize" : fontSize,
      "legend.fontsize" : fontSize,
      "figure.titlesize": fontSize,
    }
  )

  # Update Matplotlib settings for better visualization.
  params = {
    "figure.dpi"                   : dpi,  # Set figure DPI for better resolution.
    "figure.facecolor"             : "white",  # Set figure background color.
    # Enable automatic layout adjustments to avoid calling `tight_layout` repeatedly.
    # which can trigger "The figure layout has changed to tight" warnings.
    "figure.autolayout"            : True,
    # Disable constrained_layout by default to avoid conflicts with `tight_layout`.
    "figure.constrained_layout.use": False,

    "savefig.dpi"                  : dpi,  # Set savefig DPI for better resolution.
    "savefig.bbox"                 : "tight",  # Save figures with tight bounding box.
    "savefig.pad_inches"           : 0.05,  # Set padding around saved figures.

    "font.family"                  : "serif",  # Use serif font family.
    "font.size"                    : fontSize,  # Set default font size.

    "axes.titlesize"               : fontSize,  # Set title font size.
    "axes.labelsize"               : fontSize,  # Set axis label font size.
    "axes.grid"                    : True,  # Enable grid by default.
    "axes.facecolor"               : "white",  # Set axes background color.

    "xtick.labelsize"              : fontSize,  # Set x-tick label font size.
    "ytick.labelsize"              : fontSize,  # Set y-tick label font size.

    "legend.fontsize"              : fontSize,  # Set legend font size.
    "legend.frameon"               : True,  # Enable legend frame.
    "legend.framealpha"            : 0.9,  # Set legend frame transparency.

    "grid.alpha"                   : 0.2,  # Set grid transparency.
    "grid.linestyle"               : "--",  # Set grid line style.
    "grid.linewidth"               : 0.5,  # Set grid line width.
    "grid.color"                   : "gray",  # Set grid color.
    "grid.which"                   : "both",  # Show grid on both major and minor ticks.
    "grid.axis"                    : "both",  # Show grid on both x and y axes.
    "grid.zorder"                  : 0,  # Set grid z-order to be behind other plot elements.

    "lines.linewidth"              : 1.5,  # Publication-quality default line width.
    "lines.markersize"             : 6,  # Set default marker size.

    "axes.axisbelow"               : True,  # Ensure grid is behind other plot elements.
    "axes.edgecolor"               : "black",  # Set axes edge color.
    "axes.linewidth"               : 1.0,  # Set axes line width.

    "figure.titlesize"             : fontSize,  # Set figure title font size.
    "legend.loc"                   : "best",  # Set legend location to best.
  }

  if (figSize is not None):
    params["figure.figsize"] = figSize  # Set default figure size if provided.

  # Filter out any parameters that are not recognized by Matplotlib to avoid warnings.
  validParams = {key: value for key, value in params.items() if (key in plt.rcParams)}

  # Update Matplotlib rcParams with the defined settings.
  plt.rcParams.update(validParams)

  # Choose which serif fonts to set based on what is actually installed on the system.
  # This avoids warnings like "Generic family 'serif' not found because none of the following families were found: ..."
  try:
    import matplotlib.font_manager as font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    # Keep only preferred serifs that are actually available, preserving order.
    availableSerifs = [f for f in fontSerif if (f in installed)]
    if (availableSerifs):
      try:
        mpl.rcParams["font.serif"] = availableSerifs
      except Exception:
        mpl.rcParams["font.family"] = "serif"
    else:
      # Try a few well-known system serif names explicitly, otherwise fall back to sans-serif to avoid warnings.
      for fallback in ("DejaVu Serif", "Liberation Serif", "Noto Serif", "FreeSerif"):
        if (fallback in installed):
          mpl.rcParams["font.serif"] = [fallback]
          break
      else:
        mpl.rcParams["font.family"] = "sans-serif"
  except Exception:
    # If font inspection fails for any reason, leave Matplotlib defaults in place.
    pass

  # Set a colorblind-friendly palette and apply it to the axes color cycle when possible.
  colorPalette = sns.color_palette("colorblind")
  plt.rcParams["axes.prop_cycle"] = cycler("color", colorPalette)

  # Embed fonts in vector outputs for publication (Type 42 = TrueType).
  try:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
  except Exception:
    pass

  if (not silent):
    print("Matplotlib settings updated for better visualization.")
    for key, value in validParams.items():
      print(f"{key}: {value}")

  # Set the grid to be behind other plot elements.
  plt.rcParams["axes.axisbelow"] = True
  if (not silent):
    print("Grid will be displayed behind other plot elements.")


# -------------------------------------------------- #
def SetMaxTextChunkSize(maxChunkSize=100 * (1024 ** 2)):
  r'''
  Set the maximum size for text chunks in PNG images.
  This is useful for controlling the size of metadata stored in PNG files.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  from PIL import PngImagePlugin

  # Set the maximum size for text chunks in PNG images to 100 MB.
  # This is useful for controlling the size of metadata stored in PNG files.
  # The default value is set to 100 MB (100 * 1024 * 1024 bytes).
  # Adjust this value as needed based on your requirements.
  PngImagePlugin.MAX_TEXT_CHUNK = maxChunkSize


# -------------------------------------------------- #

# -------------------------------------------------- #
def SetEnvironmentVariables(defaultThreads=6):
  r'''
  Set environment variables to control the number of threads used by libraries like OpenBLAS, MKL, and OMP.
  This is useful for optimizing performance and avoiding excessive CPU usage.

  Parameters:
    defaultThreads (int, Optional): Thread cap written to the environment. The historical
    default was a hardcoded 6; pass your own value (e.g. os.cpu_count()) on machines
    where 6 is not appropriate.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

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
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import multiprocessing

  # Get the maximum number of threads available on the system.
  # This is useful for optimizing performance on multi-core CPUs.
  maxThreads = multiprocessing.cpu_count() - 1
  # Set the number of threads for OpenBLAS, MKL, and OMP to the maximum value.
  SetEnvironmentVariables(defaultThreads=maxThreads)


# -------------------------------------------------- #

# -------------------------------------------------- #
def IgnoreWarnings():
  r'''
  Suppress all warnings globally.
  This function uses the `shutup` library to suppress warnings from various libraries.
  

  Returns:
    Any: The computed result (type depends on the inputs).'''

  import warnings, shutup, os

  # Suppress all warnings using the `shutup` library.
  shutup.please()

  # Suppress all warnings globally.
  warnings.filterwarnings("ignore")

  # Patch warnings.warn to ignore 'skip_file_prefixes' kwarg if present.
  _orig_warn = warnings.warn

  def warn(*args, **kwargs):
    r'''
    Execute ``warn``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      the result of `_orig_warn(...)`.
    '''

    kwargs.pop("skip_file_prefixes", None)
    return _orig_warn(*args, **kwargs)

  warnings.warn = warn

  # Disable the TF warnings.
  # This is useful for TensorFlow users to suppress warnings related to TensorFlow.
  # Set the logging level to ERROR to suppress all warnings.
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow warnings.
  os.environ["TF_CPP_MIN_VLOG_LEVEL"] = "3"  # Suppress TensorFlow verbose logging.

  # Suppress all warnings using the `shutup` library.
  shutup.please()


# -------------------------------------------------- #

# -------------------------------------------------- #
def SeedEverything(seed=42, deterministic=True, benchmark=True):
  r'''
  Seed everything for reproducibility.
  This function sets the random seed for various libraries to ensure consistent results across runs.

  Parameters:
    seed (int): The random seed to use for seeding.
    deterministic (bool): If True, sets cuDNN to be deterministic.
    benchmark (bool): If True, enables cuDNN benchmark mode.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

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
    # torch.backends.cudnn.deterministic = False
    # PyTorch uses cuDNN for optimized performance on NVIDIA GPUs.
    # Enabling torch.backends.cudnn.benchmark allows cuDNN to find the optimal algorithms
    # for your specific model and hardware configuration.
    # This allows cuDNN to select the best algorithms for the hardware and input sizes,
    # which can improve performance.
    torch.backends.cudnn.benchmark = benchmark
    # However, setting this to True may lead to non-deterministic results,
    # especially if the input sizes change frequently.
    # If you want to ensure reproducibility, set it to False.
    # torch.backends.cudnn.benchmark = False


def DoRandomSeeding(verbose=False):
  r'''
  Perform random seeding for reproducibility.
  This function sets the random seed for various libraries to ensure consistent results across runs.

  Parameters:
    verbose (bool): If True, prints the random seed used for seeding. This is useful for tracking the seed value in logs or outputs for reproducibility purposes.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import numpy as np

  # Set the random seed for reproducibility.
  maxInt = np.iinfo(np.int32).max
  rndNumber = np.random.randint(0, maxInt)
  SeedEverything(seed=rndNumber)
  if (verbose):
    print(f"Random seed set to: {rndNumber}")


# -------------------------------------------------- #


# -------------------------------------------------- #
def ShowGPUUtilization():
  r'''
  Show GPU utilization using GPUtil. This function displays the current GPU usage statistics.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import GPUtil
  GPUtil.showUtilization(all=False, attrList=None, useOldCode=False)


class ShowGPUUtilizationThread(Thread):
  r'''
  ShowGPUUtilizationThread: building block of the HMB Helpers Package. Subclass of Thread.

  This class implements one self-contained component. Public methods: run, stop.
  '''

  def __init__(self, interval=120):
    super().__init__()
    self.interval = interval
    # Set the thread as a daemon thread.
    # Daemon threads are terminated when the main program exits.
    # This is useful for background tasks that should not block the program from exiting.
    self.daemon = True
    self.isRunning = True

    signal.signal(signal.SIGINT, self.stop)  # Handle Ctrl+C gracefully.
    signal.signal(signal.SIGTERM, self.stop)  # Handle termination signals gracefully.

  def __del__(self):
    self.stop()  # Ensure the thread stops when deleted.

  def run(self):
    r'''
    Execute ``run``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      None. The procedure only produces side effects.
    '''

    while (True):
      ShowGPUUtilization()
      time.sleep(self.interval)
      if (not self.isRunning):
        break

  def stop(self):
    r'''
    Execute ``stop``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      None. The procedure only produces side effects.
    '''

    self.isRunning = False


def PrintGPUSpecs():
  r'''
  Execute ``PrintGPUSpecs``.

  This helper performs one focused task used by the package's pipelines.

  Returns:
    None. The procedure only produces side effects.
  '''

  import GPUtil, torch

  DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print("Using device:", DEVICE)
  print("CUDA version:", torch.version.cuda)  # Current CUDA version.
  # Get current GPU usage.
  print(f"Found {len(GPUtil.getGPUs())} GPU(s) available.")
  for gpu in GPUtil.getGPUs():
    print(f"GPU [{gpu.id}]:")
    print(f"- Name: {gpu.name}")
    print(f"- Usage: {gpu.memoryUsed}MB / {gpu.memoryTotal}MB.")
    print(f"- Utilization: {gpu.load * 100:.2f}%.")
    print(f"- Temperature: {gpu.temperature}°C.")
    print(f"- Free memory: {gpu.memoryFree}MB.")
    print(f"- Total memory: {gpu.memoryTotal}MB.")
    print(f"- GPU Driver Version: {gpu.driver}.")
    print(f"- GPU Serial: {gpu.serial}.")
    print(f"- GPU UUID: {gpu.uuid}.")


def EnsureCUDAAvailable(strict=True, which="pytorch", verbose=False):
  r'''
  Ensure that CUDA is available for GPU computations.
  This function checks if CUDA is available and exits the program if not.

  Parameters:
    strict (bool): If True, the program will exit if CUDA is not available.
    which (str): The library to check for CUDA availability ("pytorch" or "tensorflow").
    verbose (bool): If True, prints additional information about the GPU and CUDA availability.

  Returns:
    bool: True if CUDA is available, False otherwise.
  '''

  import sys

  if (which.lower() in ["pytorch", "torch"]):
    import torch

    try:
      if (not torch.cuda.is_available()):
        if (verbose):
          print("ERROR: CUDA is not available. A GPU is required for training.", flush=True)
        if (strict):
          sys.exit(1)
        else:
          return False
    except Exception:
      if (verbose):
        print("ERROR: PyTorch is not installed or failed to import.", flush=True)
      if (strict):
        sys.exit(1)
      else:
        return False

    if (verbose):
      print("Current device:", torch.cuda.get_device_name(0))
    return True
  elif (which.lower() in ["tensorflow", "tf", "keras"]):
    import tensorflow as tf

    try:
      if (not tf.config.list_physical_devices("GPU")):
        if (verbose):
          print("ERROR: CUDA is not available. A GPU is required for training.", flush=True)
        if (strict):
          sys.exit(1)
        else:
          return False
    except Exception:
      if (verbose):
        print("ERROR: TensorFlow is not installed or failed to import.", flush=True)
      if (strict):
        sys.exit(1)
      else:
        return False

    if (verbose):
      print("Current device:", tf.config.list_physical_devices("GPU"))
    return True
  else:
    if (verbose):
      print(f"ERROR: Unsupported library '{which}'. Supported libraries are 'pytorch' and 'tensorflow'.", flush=True)
    if (strict):
      sys.exit(1)
    else:
      return False


# -------------------------------------------------- #

# -------------------------------------------------- #
def NLTKFindDownload(resource):
  r'''
  Find and download the specified NLTK resource if it is not already available.

  Parameters:
    resource (str): The name of the NLTK resource to find and download (e.g., "punkt", "stopwords", "wordnet").
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import nltk

  mapping = {
    "punkt"                         : "tokenizers/punkt",
    "stopwords"                     : "corpora/stopwords",
    "wordnet"                       : "corpora/wordnet",
    "averaged_perceptron_tagger"    : "taggers/averaged_perceptron_tagger",
    "omw-1.4"                       : "corpora/omw-1.4",
    "punkt_tab"                     : "tokenizers/punkt_tab",
    "words"                         : "corpora/words",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
  }

  if (resource not in mapping):
    print(f"Resource '{resource}' is not recognized. Please check the resource name.")
    return

  try:
    nltk.data.find(mapping[resource])
    print(f"NLTK resource '{resource}' is already available.")
  except LookupError:
    print(f"NLTK resource '{resource}' not found. Downloading...")
    nltk.download(resource)
    print(f"NLTK resource '{resource}' downloaded successfully.")


def DownloadNLTKPackages():
  r'''
  Download necessary NLTK packages for text processing.
  This function ensures that the required NLTK resources are available for natural language processing tasks.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Download necessary NLTK resources for tokenization and POS tagging.
  # This is useful for natural language processing tasks.
  NLTKFindDownload("punkt")  # Tokenizer for splitting text into sentences and words.
  NLTKFindDownload("stopwords")  # List of common stop words in various languages.
  NLTKFindDownload("wordnet")  # WordNet lexical database for English.
  NLTKFindDownload("averaged_perceptron_tagger")  # Part-of-speech tagger.
  NLTKFindDownload("omw-1.4")  # Open Multilingual WordNet.
  NLTKFindDownload("punkt_tab")  # For tokenization.
  NLTKFindDownload("words")  # For tokenization.
  NLTKFindDownload("averaged_perceptron_tagger_eng")  # For POS tagging.
  print("NLTK packages downloaded successfully.")


def IncreaseSysRecursionLimit(limit=10000):
  r'''
  Increase the system recursion limit to allow deeper recursive calls.
  This is useful for algorithms that require deep recursion, such as certain tree or graph algorithms.

  Parameters:
    limit (int): The new recursion limit to set.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import sys

  # Set the maximum recursion depth to a higher value.
  # This allows for deeper recursive calls without hitting the recursion limit.
  sys.setrecursionlimit(int(limit))
  print(f"System recursion limit increased to {limit}.")


# -------------------------------------------------- #


# -------------------------------------------------- #
def LoadEnglishModelSpacy(modelName="en_core_web_sm"):
  r'''
  Load the specified English model for spaCy.
  This function loads the specified spaCy model for natural language processing tasks.

  Parameters:
    modelName (str): The name of the spaCy model to load (e.g., "en_core_web_sm", "en_core_web_md", "en_core_web_lg").
  

  Returns:
    Any: The computed result (type depends on the inputs).'''

  import spacy

  try:
    nlp = spacy.load(modelName)
    print(f"spaCy model '{modelName}' loaded successfully.")
    return nlp
  except OSError:
    print(f"spaCy model '{modelName}' not found. Please download it using 'python -m spacy download {modelName}'.")
    return None


# -------------------------------------------------- #


# -------------------------------------------------- #
def ClearTensorFlowSession():
  r'''
  Clear the TensorFlow session to free up resources.
  This is useful for resetting the state of TensorFlow and releasing GPU memory.
  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  import tensorflow as tf

  # Clear the TensorFlow session to free up resources.
  # This is useful for resetting the state of TensorFlow and releasing GPU memory.
  tf.keras.backend.clear_session()
  print("TensorFlow session cleared.")

# -------------------------------------------------- #

# -------------------------------------------------- #


# To initialize the environment, call the functions:
# IgnoreWarnings()  # Suppress all warnings globally.
# DownloadNLTKPackages()  # Download necessary NLTK packages for text processing.
# SetMaxTextChunkSize(maxChunkSize=100 * (1024 ** 2))  # Set the maximum size for text chunks in PNG images.
# MaximizeThreads()  # Set the maximum number of threads available on the system.
# DoRandomSeeding()  # Set the random seed for reproducibility.
# ShowGPUUtilization()  # Show GPU utilization at the start.

# # -------------------------------------------------- #
# # Suppress all warnings globally.
# IgnoreWarnings()
# print("All warnings should be suppressed.")
# print("Downloading NLTK packages...")
# # Download necessary NLTK packages for text processing.
# DownloadNLTKPackages()
# # Maximum integer value for 32-bit integers.
# maxInt = np.iinfo(np.int32).max
# # Set the random seed for reproducibility.
# rndNumber = np.random.randint(0, maxInt)
# SeedEverything(seed=rndNumber)
# print("Random seed set to:", rndNumber)
# # Set the maximum size for text chunks in PNG images.
# SetMaxTextChunkSize(maxChunkSize=100 * (1024 ** 2))
# print("Maximum text chunk size set to 100 MB.")
# # Get the maximum number of threads available on the system.
# # Leave one thread free for the OS.
# defaultThreads = multiprocessing.cpu_count() - 1
# print("Setting default threads to:", defaultThreads)
# # Set environment variables for thread control.
# SetEnvironmentVariables(defaultThreads=defaultThreads)
# # Show GPU utilization at the start.
# # ShowGPUUtilization()
# # -------------------------------------------------- #


def GetSystemInfo(asString=True):
  r'''
  Collect a reproducibility snapshot of the host system.

  Gathers Python version, platform, CPU count, total RAM, and the package
  version into one structure, which experiment trackers log alongside results
  so runs can be reproduced and debugged on the machine that produced them.

  Parameters:
    asString (bool, Optional): Return a formatted multi-line string when True,
      the raw dict when False. Default is True.

  Returns:
    str or dict: The system snapshot.

  Examples:
    print(GetSystemInfo())
  '''

  # Collect the fields lazily so the module import stays cheap.
  import os as _os
  import platform
  import sys as _sys

  info = {
    "pythonVersion": _sys.version.split()[0],
    "pythonImplementation": platform.python_implementation(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor() or "unknown",
    "cpuCount": _os.cpu_count(),
    "hmbVersion": None,
  }
  # Read the package version when importable.
  try:
    from HMB.version import __version__
    info["hmbVersion"] = __version__
  except Exception:
    pass
  # Total RAM via /proc/meminfo when available (Linux), else psutil.
  try:
    with open("/proc/meminfo", "r") as handle:
      for line in handle:
        if (line.startswith("MemTotal:")):
          info["totalRAMGB"] = round(int(line.split()[1]) / 1024 / 1024, 2)
          break
  except OSError:
    try:
      import psutil
      info["totalRAMGB"] = round(psutil.virtual_memory().total / 1024 ** 3, 2)
    except ImportError:
      info["totalRAMGB"] = None
  # Format on request.
  if (asString):
    return "\n".join(f"{key}: {value}" for key, value in info.items())
  return info


def GetGPUInfo(asString=True):
  r'''
  Collect the visible GPU inventory of the host.

  Reports each framework's visible devices (PyTorch, TensorFlow) plus the
  CUDA version when a GPU stack is present, so experiment logs capture the
  compute environment. Frameworks that are not installed are simply absent
  from the report.

  Parameters:
    asString (bool, Optional): Return a formatted multi-line string when True,
      the raw dict when False. Default is True.

  Returns:
    str or dict: The GPU snapshot ("No GPU detected." as a string when none).

  Examples:
    print(GetGPUInfo())
  '''

  # Collect per-framework inventories.
  info = {"gpus": [], "cudaVersion": None}
  # PyTorch inventory.
  try:
    import torch  # noqa: F811  # Intentional local probe inside GetGPUInfo.
    info['pytorchVersion'] = torch.__version__
    if (torch.cuda.is_available()):
      info["cudaVersion"] = torch.version.cuda
      for index in range(torch.cuda.device_count()):
        info["gpus"].append({"backend": "pytorch", "index": index, "name": torch.cuda.get_device_name(index)})
  except ImportError:
    pass
  # TensorFlow inventory.
  try:
    import tensorflow as tf
    info["tensorflowVersion"] = tf.__version__
    for device in tf.config.list_physical_devices("GPU"):
      info["gpus"].append({"backend": "tensorflow", "name": device.name})
  except ImportError:
    pass
  # Format on request.
  if (asString):
    if (not info["gpus"]):
      return "No GPU detected."
    lines = [f"CUDA version: {info['cudaVersion']}"]
    for gpu in info["gpus"]:
      lines.append(f"[{gpu['backend']}] {gpu.get('name', 'GPU')}")
    return "\n".join(lines)
  return info
