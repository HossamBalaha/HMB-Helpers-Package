r'''
GPU discovery, CUDA availability checks, utilization monitoring, the NVIDIA probe, and the cross-process GPU lease.

'''

import json  # JSON library for the lease owner records.
# Import the required libraries.
import os  # Standard library for file and directory operations.
import signal  # Signal handling for the utilization thread.
import tempfile  # Temporary files for the lock paths.
import time  # Time helpers for the stale-lock detection.
from pathlib import Path  # Path support for lock files.
from threading import Thread  # Thread support for the utilization monitor.


def ShowGPUUtilization():
  r'''
  Show GPU utilization using GPUtil. This function displays the current GPU usage statistics.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import ShowGPUUtilization

    # Show GPU utilization using GPUtil.
    ShowGPUUtilization()

  '''

  import GPUtil
  GPUtil.showUtilization(all=False, attrList=None, useOldCode=False)


class ShowGPUUtilizationThread(Thread):
  r'''
  ShowGPUUtilizationThread: building block of the HMB Helpers Package. Subclass of Thread.

  This class implements one self-contained component. Public methods: run, stop.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import ShowGPUUtilizationThread

    # ShowGPUUtilizationThread: building block of the HMB Helpers Package.
    instance = ShowGPUUtilizationThread(interval=120)

    instance.run()

  '''

  def __init__(self, interval=120):
    r'''
    Initialize the instance.

    Parameters:
      interval (Any, Optional): Value supplied by the caller. Default is 120.

    Examples
    --------
    .. code-block:: python

      from HMB.GPUHelper import ShowGPUUtilizationThread

      # Initialize the show gpu utilization thread instance.
      instance = ShowGPUUtilizationThread()
      print(instance)

    '''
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
    r'''
    Release the resources held by the instance.

    Examples
    --------
    .. code-block:: python

      from HMB.GPUHelper import ShowGPUUtilizationThread

      # Release the resources held by the instance.
      instance = ShowGPUUtilizationThread()
      result = instance.__del__()
      print(result)

    '''
    self.stop()  # Ensure the thread stops when deleted.

  def run(self):
    r'''
    Execute ``run``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      None. The procedure only produces side effects.

    Examples
    --------
    .. code-block:: python

      from HMB.GPUHelper import ShowGPUUtilizationThread

      # Execute ``run``.
      instance = ShowGPUUtilizationThread(interval=120)

      instance.run()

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

    Examples
    --------
    .. code-block:: python

      from HMB.GPUHelper import ShowGPUUtilizationThread

      # Execute ``stop``.
      instance = ShowGPUUtilizationThread(interval=120)

      instance.stop()

    '''

    self.isRunning = False


def PrintGPUSpecs():
  r'''
  Execute ``PrintGPUSpecs``.

  This helper performs one focused task used by the package's pipelines.

  Returns:
    None. The procedure only produces side effects.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import PrintGPUSpecs

    # Execute ``PrintGPUSpecs``.
    PrintGPUSpecs()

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

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import EnsureCUDAAvailable

    # Ensure that CUDA is available for GPU computations.
    result = EnsureCUDAAvailable(strict=True)
    print(result)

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

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import GetGPUInfo
    print(GetGPUInfo)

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


def ClearTensorFlowSession():
  r'''
  Clear the TensorFlow session to free up resources.
  This is useful for resetting the state of TensorFlow and releasing GPU memory.


  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import ClearTensorFlowSession

    # Clear the TensorFlow session to free up resources.
    ClearTensorFlowSession()

  '''

  import tensorflow as tf

  # Clear the TensorFlow session to free up resources.
  # This is useful for resetting the state of TensorFlow and releasing GPU memory.
  tf.keras.backend.clear_session()
  print("TensorFlow session cleared.")


def IsProcessAlive(pid):
  r'''
  Check whether a process identifier is alive in a portable way.

  On Windows the check uses the Win32 API directly (``OpenProcess`` plus
  ``GetExitCodeProcess`` through ``ctypes``): CPython maps ``os.kill(pid, 0)``
  to ``GenerateConsoleCtrlEvent(CTRL_C_EVENT, pid)``, which neither probes
  liveness nor returns a reliable error for dead identifiers. On POSIX the
  classic zero-signal probe is used.

  Parameters:
    pid (int): The process identifier to probe.

  Returns:
    bool: True when the process exists, False otherwise.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import IsProcessAlive

    # Check whether a process identifier is alive in a portable way.
    result = IsProcessAlive(pid=1)
    print(result)

  '''

  # Import the errno codes.
  import errno
  # Resolve the identifier defensively so malformed lock records cannot raise.
  try:
    # Normalize the identifier to a native integer.
    pid = int(pid)
  except (TypeError, ValueError):
    # Report a dead process for an unparsable identifier.
    return False
  # Refuse a non-positive identifier.
  if (pid <= 0):
    # Report a dead process.
    return False
  # Use the Win32 API on Windows where the zero-signal probe is not an existence check.
  if (os.name == "nt"):
    # Probe the process through the kernel32 API.
    return _IsProcessAliveWindows(pid)
  try:
    # Probe the process without sending a signal.
    os.kill(pid, 0)
    # Report a live process.
    return True
  except ProcessLookupError:
    # Report a dead process.
    return False
  except PermissionError:
    # A permission error still proves the process exists.
    return True
  except OSError as osError:
    # Resolve the platform-specific dead-process codes.
    windowsDead = (getattr(osError, "winerror", None) in {87, 1168})
    # Report liveness only when neither the POSIX nor the Windows dead code matched.
    return not ((osError.errno == errno.ESRCH) or windowsDead)


def _IsProcessAliveWindows(pid):
  r'''
  Probe a process identifier on Windows through ``OpenProcess`` and ``GetExitCodeProcess``.

  The Win32 path is required because ``os.kill(pid, 0)`` sends ``CTRL_C_EVENT``
  on Windows instead of testing existence; the ctypes probe opens the process
  with query access and treats the ``STILL_ACTIVE`` exit code as liveness.

  Parameters:
    pid (int): The process identifier to probe.

  Returns:
    bool: True when the process exists and is still running, False otherwise.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import _IsProcessAliveWindows

    # Probe a process identifier on Windows through the Win32 API.
    result = _IsProcessAliveWindows(pid=0)
    print(result)

  '''

  # Import the foreign-function interface lazily so POSIX hosts never load it.
  import ctypes
  # Request query access only; it is granted for processes we may not terminate.
  PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
  # The sentinel exit code the kernel reports for a running process.
  STILL_ACTIVE = 259
  # Access denied proves the identifier exists even when the handle is withheld.
  ERROR_ACCESS_DENIED = 5
  try:
    # Bind the Win32 entry points with last-error capture enabled.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Open a query handle for the identifier.
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if (not handle):
      # Distinguish an existing-but-protected process from a missing identifier.
      return (ctypes.get_last_error() == ERROR_ACCESS_DENIED)
    try:
      # Read the process exit code.
      exitCode = ctypes.c_ulong(0)
      if (not kernel32.GetExitCodeProcess(handle, ctypes.byref(exitCode))):
        # A failed query cannot prove liveness.
        return False
      # The sentinel code means the process is still running.
      return (exitCode.value == STILL_ACTIVE)
    finally:
      # Always release the queried handle.
      kernel32.CloseHandle(handle)
  except (OSError, ValueError, AttributeError):
    # Report a dead process when the Win32 probe itself is unavailable.
    return False
def AcquireGpuLease(taskName, lockPath=None):
  r'''
  Acquire a cross-process exclusive GPU lease through an O_EXCL lock file with a PID-liveness stale detection.

  The lock file stores the owner (pid, token, task, host, timestamp). A stale
  lock whose owner process died — or an anonymous lock older than five minutes —
  is removed automatically so a crashed job never deadlocks the queue.

  Parameters:
    taskName (str): Human-readable name of the task requesting the lease.
    lockPath (str | Path | None): Lock file path; defaults to a temp-directory path overridable through the environment variable "HMB_GPU_LOCK_PATH".

  Returns:
    tuple: (acquired, ownerRecord) where ownerRecord is the owner dictionary of the lease holder.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import AcquireGpuLease

    # Acquire a cross-process exclusive GPU lease through an O_EXCL lock file with a PID-liveness stal...
    result = AcquireGpuLease(taskName="example")
    print(result)

  '''

  # Import the lease helpers.
  import uuid, socket, time
  # Resolve the lock path from the argument or the environment or the temp default.
  lockObject = Path(lockPath) if (lockPath) else Path(
    os.environ.get("HMB_GPU_LOCK_PATH", str(Path(tempfile.gettempdir()) / "hmb-gpu-exclusive.lock")))
  # Return immediately when this process already holds a lease (report the held token so callers can verify ownership).
  if (GPU_LEASE_STATE["token"] is not None):
    # Report the held lease with its token.
    return True, {"pid" : os.getpid(), "token": GPU_LEASE_STATE["token"], "task": taskName,
                  "host": socket.gethostname(), "alreadyHeld": True}
  # Compose the owner record with a fresh token.
  owner = {
    "pid"      : os.getpid(),
    "token"    : uuid.uuid4().hex,
    "task"     : taskName,
    "host"     : socket.gethostname(),
    "createdAt": time.time(),
  }
  # Create the lock parent directory when missing.
  lockObject.parent.mkdir(parents=True, exist_ok=True)
  try:
    # Create the lock file exclusively to claim the lease.
    descriptor = os.open(str(lockObject), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
  except FileExistsError:
    # Read the current owner defensively.
    try:
      # Parse the owner record of the holder.
      current = json.loads(lockObject.read_text(encoding="utf-8"))
    except (OSError, ValueError):
      # Treat an unreadable lock as an anonymous one.
      current = {}
    # Resolve the holder liveness and the lock age.
    pid = int(current.get("pid", -1)) if (current) else -1
    ageSeconds = time.time() - lockObject.stat().st_mtime
    # Remove a stale lock whose owner died or that was left anonymous for over five minutes.
    if ((current and (not IsProcessAlive(pid))) or ((not current) and (ageSeconds > 300))):
      try:
        # Remove the stale lock.
        lockObject.unlink()
      except FileNotFoundError:
        # The lock vanished concurrently.
        pass
      # Report the retry after the stale removal.
      return False, {"staleLockRemoved": True, **current}
    # Report the current holder.
    return False, current
  # Write the owner record into the claimed lock file.
  with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
    # Dump the owner JSON.
    json.dump(owner, handle)
    # Flush to the storage device.
    handle.flush()
    os.fsync(handle.fileno())
  # Register the held token in the module state.
  GPU_LEASE_STATE["token"] = owner["token"]
  # Report the successful acquisition.
  return True, owner


def ReleaseGpuLease(lockPath=None):
  r'''
  Release this process's GPU lease when the token matches (safe to call unconditionally).

  Parameters:
    lockPath (str | Path | None): Lock file path matching the acquisition call.

  Returns:
    bool: True when the lease was released by this process.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import ReleaseGpuLease

    # Release this process's GPU lease when the token matches (safe to call unconditionally).
    result = ReleaseGpuLease(lockPath="path/to/input")
    print(result)

  '''

  # Resolve the lock path from the argument or the environment or the temp default.
  lockObject = Path(lockPath) if (lockPath) else Path(
    os.environ.get("HMB_GPU_LOCK_PATH", str(Path(tempfile.gettempdir()) / "hmb-gpu-exclusive.lock")))
  # Refuse when no lease is held.
  if (GPU_LEASE_STATE["token"] is None):
    # Report the idle state.
    return False
  # Read the current owner defensively.
  try:
    # Parse the owner record of the holder.
    current = json.loads(lockObject.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    # Treat an unreadable lock as absent.
    current = {}
  # Remove the lock only when the stored token belongs to this process.
  released = False
  if (current.get("token") == GPU_LEASE_STATE["token"]):
    try:
      # Remove the lock file.
      lockObject.unlink()
      # Mark the release.
      released = True
    except FileNotFoundError:
      # The lock vanished concurrently.
      pass
  # Clear the held token.
  GPU_LEASE_STATE["token"] = None
  # Report the release outcome.
  return released


def EnsureGpuWindow(requiredMb=0, minMb=0, maxWaitSeconds=0, maxUtilPct=90, reserveMb=512, reclaimableMb=0,
                    pollSeconds=15, taskName="cuda-job", allowCpu=False, lockPath=None):
  r'''
  Wait for a safe CUDA window under the global lease and pick the best device.

  The helper polls until a GPU offers enough effective free memory
  (free + reclaimable) under the utilization cap, sets the CUDA device, and
  returns the device name. Environment overrides: "HMB_GPU_WAIT_S",
  "HMB_GPU_POLL_S", and "HMB_GPU_MAX_UTIL_PCT".

  Parameters:
    requiredMb (int): Memory the task needs on the device. Default: 0.
    minMb (int): Alias of requiredMb used when requiredMb is smaller. Default: 0.
    maxWaitSeconds (float): Maximum seconds to wait; 0 disables waiting. Default: 0.
    maxUtilPct (int): Maximum tolerated utilization percent. Default: 90.
    reserveMb (int): Headroom reserved on the device. Default: 512.
    reclaimableMb (int): Memory credit for models this caller will reuse. Default: 0.
    pollSeconds (float): Poll interval in seconds. Default: 15.
    taskName (str): Name used in the lease record. Default: "cuda-job".
    allowCpu (bool): Return "cpu" instead of raising on timeout or probe failure. Default: False.
    lockPath (str | Path | None): Lock file path forwarded to the lease calls.

  Returns:
    tuple: (deviceName, metadataDict) — for example ("cuda:0", {...}) or ("cpu", {...}).

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import EnsureGpuWindow

    # Wait for a safe CUDA window under the global lease and pick the best device.
    result = EnsureGpuWindow(requiredMb=0)
    print(result)

  '''

  # Import the time helpers.
  import time
  # Resolve the effective required free memory.
  requiredFreeMb = max(int(requiredMb), int(minMb)) + int(reserveMb)
  # Apply the environment overrides of the wait, poll, and utilization cap.
  maxWaitSeconds = float(os.environ.get("HMB_GPU_WAIT_S", maxWaitSeconds))
  pollSeconds = max(1.0, float(os.environ.get("HMB_GPU_POLL_S", pollSeconds)))
  maxUtilPct = int(os.environ.get("HMB_GPU_MAX_UTIL_PCT", maxUtilPct))
  # Resolve the lock path once for both lease calls.
  resolvedLockPath = (Path(lockPath) if (lockPath) else Path(
    os.environ.get("HMB_GPU_LOCK_PATH", str(Path(tempfile.gettempdir()) / "hmb-gpu-exclusive.lock"))))
  # Record the wait start time.
  startTime = time.monotonic()
  # Initialize the last progress-report time.
  lastReport = -60.0
  # Poll until a device is acquired or the wait budget expires.
  while True:
    # Resolve the elapsed wait.
    elapsed = time.monotonic() - startTime
    # Attempt to acquire the global lease.
    acquired, owner = AcquireGpuLease(taskName, resolvedLockPath)
    # Initialize the GPU snapshots of this iteration.
    snapshots = []
    # Probe the GPUs only while holding the lease.
    if (acquired):
      try:
        # Probe the live GPU state.
        snapshots = ProbeNvidiaGpus()
      except (OSError, RuntimeError) as probeError:
        # Release the lease before failing over.
        ReleaseGpuLease(resolvedLockPath)
        # Honor the CPU fallback when allowed.
        if (allowCpu):
          # Return the CPU device with the failure reason.
          return "cpu", {"device": "cpu", "reason": str(probeError)}
        # Raise the probe failure for the caller to handle.
        raise RuntimeError("CUDA probe failed: " + str(probeError))
      # Collect the candidate devices under the memory and utilization constraints.
      candidates = []
      # Iterate the GPU snapshots.
      for snapshot in snapshots:
        # Credit the reclaimable memory of reused models.
        effectiveFree = int(snapshot["FreeMb"]) + int(reclaimableMb)
        # Keep the device when it satisfies the effective free memory and the utilization cap.
        if ((effectiveFree >= requiredFreeMb) and (int(snapshot["UtilizationPct"]) <= maxUtilPct)):
          # Register the candidate with the effective free memory and the negative utilization as sort keys.
          candidates.append((effectiveFree, -int(snapshot["UtilizationPct"]), snapshot))
      # Resolve the best candidate when at least one device qualifies.
      if (candidates):
        # Pick the device with the maximum effective free memory (then the minimum utilization).
        bestSnapshot = max(candidates, key=lambda item: (item[0], item[1]))[2]
        # Resolve the device index.
        deviceIndex = int(bestSnapshot["Index"])
        # Set the CUDA device when torch is importable and CUDA is available.
        try:
          # Import torch lazily.
          import torch
          # Set the device only when CUDA is actually available.
          if (torch.cuda.is_available()):
            # Pin the current device.
            torch.cuda.set_device(deviceIndex)
        except ImportError:
          # Continue without torch (the caller may use the name itself).
          pass
        # Compose the acquisition metadata.
        metadata = {
          "device"        : "cuda:" + str(deviceIndex),
          "task"          : taskName,
          "waitedSeconds" : round(elapsed, 1),
          "requiredFreeMb": requiredFreeMb,
          "reclaimableMb" : int(reclaimableMb),
          "maxUtilPct"    : maxUtilPct,
          "snapshot"      : bestSnapshot,
        }
        # Report the successful acquisition.
        return "cuda:" + str(deviceIndex), metadata
      # Release the lease when no device qualified yet.
      ReleaseGpuLease(resolvedLockPath)
    # Fail over when the wait budget is exhausted.
    if ((maxWaitSeconds <= 0) or (elapsed >= maxWaitSeconds)):
      # Compose the final status.
      status = snapshots if (snapshots) else {"lockOwner": owner}
      # Honor the CPU fallback when allowed.
      if (allowCpu):
        # Return the CPU device with the wait status.
        return "cpu", {"device": "cpu", "waitedSeconds": round(elapsed, 1), "status": status}
      # Raise the timeout for the caller to handle.
      raise TimeoutError("No safe CUDA window for " + taskName + " after " + str(round(elapsed, 1)) + "s; need " + str(
        requiredFreeMb) + " MB effective free and util <= " + str(maxUtilPct) + "%; status=" + str(status))
    # Print a periodic progress report at most once per minute.
    if ((elapsed - lastReport) >= 60):
      # Compose the human-readable state.
      if (acquired and snapshots):
        # Describe every probed device.
        state = "; ".join(
          "gpu" + str(row["Index"]) + " free=" + str(row["FreeMb"]) + "MB util=" + str(row["UtilizationPct"]) + "%" for
          row in snapshots)
      else:
        # Describe the lease holder.
        state = "lease held by " + (str(owner) if (owner) else "another process")
      # Print the waiting report.
      from HMB.LoggingHelper import fprint  # Lazy import keeps the module import surface light.
      fprint("Waiting for " + taskName + ": " + state + "; elapsed=" + str(round(elapsed)) + "s")
      # Record the report time.
      lastReport = elapsed
    # Sleep until the next poll.
    time.sleep(min(pollSeconds, max(1.0, maxWaitSeconds - elapsed)))


def ProbeNvidiaGpus():
  r'''
  Probe live NVIDIA GPU memory and utilization through nvidia-smi without initializing CUDA.

  Returns:
    list[dict]: One record per GPU with ``Index``, ``Name``, ``TotalMb``, ``UsedMb``, ``FreeMb``, and ``UtilizationPct``.

  Raises:
    RuntimeError: When nvidia-smi is unavailable or returns no rows.

  Examples
  --------
  .. code-block:: python

    from HMB.GPUHelper import ProbeNvidiaGpus

    # Probe live NVIDIA GPU memory and utilization through nvidia-smi without initializing CUDA.
    result = ProbeNvidiaGpus()
    print(result)

  '''

  # Import the subprocess interface.
  import subprocess
  # Define the nvidia-smi query command.
  command = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
    "--format=csv,noheader,nounits",
  ]
  # Run the probe with a timeout; a missing binary surfaces as FileNotFoundError, which the.
  # documented RuntimeError contract covers so callers need to catch only one exception type.
  try:
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=15)
  except FileNotFoundError as missingBinary:
    raise RuntimeError("nvidia-smi is not available on this host: " + str(missingBinary))
  # Initialize the GPU records.
  gpuRecords = []
  # Parse every row of the output.
  for line in completed.stdout.splitlines():
    # Skip empty rows.
    if (not line.strip()):
      # Continue to the next row.
      continue
    # Split the comma-separated fields.
    parts = [part.strip() for part in line.split(",")]
    # Skip malformed rows.
    if (len(parts) != 6):
      # Continue to the next row.
      continue
    # Append the parsed GPU record.
    gpuRecords.append({
      "Index"         : int(parts[0]),
      "Name"          : parts[1],
      "TotalMb"       : int(parts[2]),
      "UsedMb"        : int(parts[3]),
      "FreeMb"        : int(parts[4]),
      "UtilizationPct": int(parts[5]),
    })
  # Raise when no rows were parsed.
  if (not gpuRecords):
    # Report the empty probe.
    raise RuntimeError("nvidia-smi returned no GPU rows")
  # Return the GPU records.
  return gpuRecords


# Module-level state of the cross-process GPU lease (token of the currently held lease).
GPU_LEASE_STATE = {"token": None}
