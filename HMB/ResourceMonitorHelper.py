r'''
Helper module of the HMB Helpers Package covering resource monitor helper.

'''

import os
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from HMB.SerializationHelper import DumpJsonFile


class ResourceMonitor:
  r'''
  Background sampler recording wall time, power, energy, and CO2 estimates.

  The sampler integrates instantaneous power readings over time into energy
  and keeps per-phase timing records. All readings land in a CSV log while
  the integrated summary is exported as one JSON profile.

  Examples
  --------
  .. code-block:: python

    from HMB.ResourceMonitorHelper import ResourceMonitor

    # Background sampler recording wall time, power, energy, and CO2 estimates.
    instance = ResourceMonitor(outputDirectory="example")

    result = instance.ProbePsutil()
    print(result)

  '''

  def __init__(
    self,
    outputDirectory: str,
    config: Optional[Dict[str, Any]] = None,
    logger: Any = None,
    label: str = "Run"
  ) -> None:
    r'''
    Initialize the instance.

    Parameters:
      outputDirectory (str): Value supplied by the caller.
      config (Optional, Optional): Value supplied by the caller. Default is None.
      logger (Any, Optional): Value supplied by the caller. Default is None.
      label (str, Optional): Value supplied by the caller. Default is 'Run'.

    Returns:
      None: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Initialize the resource monitor instance.
      instance = ResourceMonitor(outputDirectory="value")
      print(instance)

    '''
    # Import the standard logging interface lazily.
    import logging

    # Resolve the configuration fallback.
    resolvedConfig = config or {}
    # Persist the monitored run label.
    self.label = label
    # Persist the output directory for the CSV log and JSON profile.
    self.outputDirectory = outputDirectory
    # Resolve the shared logger fallback.
    self.logger = logger or logging.getLogger("ViTProject")
    # Resolve the sampling interval in seconds.
    self.samplingIntervalSeconds = float(resolvedConfig.get("SamplingIntervalSeconds", 1.0))
    # Resolve the CPU thermal design power used for CPU energy estimation.
    self.cpuTdpWatts = float(resolvedConfig.get("CpuTdpWatts", 65.0))
    # Resolve the GPU thermal design power used when NVML is unavailable.
    self.gpuTdpWatts = float(resolvedConfig.get("GpuTdpWatts", 300.0))
    # Resolve the carbon intensity used for the CO2 estimate.
    self.co2PerKwhKg = float(resolvedConfig.get("Co2PerKwhKg", 0.4375))
    # Resolve the CSV log file name.
    self.logFileName = str(resolvedConfig.get("LogFileName", "ResourceLog.csv"))
    # Resolve the JSON profile file name.
    self.profileFileName = str(resolvedConfig.get("ProfileFileName", "ResourceProfile.json"))
    # Initialize the sampler thread handle.
    self.thread = None
    # Initialize the stop-request flag consumed by the sampler loop.
    self.stopRequested = threading.Event()
    # Initialize the phase timing bookkeeping state.
    self.phaseStarts = {}
    # Allocate the completed phase timing records.
    self.phaseRecords = {}
    # Initialize the power sample collector columns.
    self.sampleTimestamps = []
    # Initialize the CPU utilization sample collector.
    self.cpuUtilizationSamples = []
    # Initialize the CPU power sample collector.
    self.cpuPowerSamples = []
    # Initialize the GPU power sample collector.
    self.gpuPowerSamples = []
    # Initialize the used-RAM sample collector.
    self.ramUsedGibSamples = []
    # Initialize the accumulated CPU energy in joules.
    self.cpuEnergyJoules = 0.0
    # Initialize the accumulated GPU energy in joules.
    self.gpuEnergyJoules = 0.0
    # Initialize the previous sample timestamp for the integration.
    self.previousSampleTime = None
    # Resolve the psutil availability once.
    self.psutilAvailable = self.ProbePsutil()
    # Resolve the NVML handle and the GPU availability once.
    self.nvmlHandle, self.gpuAvailable = self.ProbeNvml()
    # Resolve the CSV log path inside the output directory.
    self.logPath = os.path.join(self.outputDirectory, self.logFileName)
    # Ensure the output directory exists before any write.
    os.makedirs(self.outputDirectory, exist_ok=True)

  def ProbePsutil(self) -> bool:
    r'''
    Execute ``ProbePsutil``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      constant (bool).

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``ProbePsutil``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.ProbePsutil()
      print(result)

    '''

    # Probe the psutil availability and prime the CPU percent counter.
    try:
      # Import psutil lazily so the module loads without the dependency.
      import psutil

      # Prime the internal CPU-percent delta baseline once.
      psutil.cpu_percent(interval=None)
      # Signal the availability.
      return True
    except ImportError:
      # Warn once that CPU readings are unavailable.
      self.logger.warning("ResourceMonitor: psutil is not installed; CPU utilization and RAM readings are skipped.")
      # Signal the unavailability.
      return False

  def ProbeNvml(self) -> tuple:
    r'''
    Execute ``ProbeNvml``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      a sequence.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``ProbeNvml``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.ProbeNvml()
      print(result)

    '''

    # Probe the NVML handle and the CUDA device availability.
    import torch

    # Resolve whether a CUDA device is visible.
    gpuAvailable = torch.cuda.is_available()
    # Return early when no GPU exists on the host.
    if (not gpuAvailable):
      # Signal that no GPU monitoring applies.
      return None, False
    # Attempt the NVML initialization for measured GPU power readings.
    try:
      # Import the NVML binding lazily.
      import pynvml

      # Initialize the NVML library.
      pynvml.nvmlInit()
      # Resolve the handle of the first visible device.
      handle = pynvml.nvmlDeviceGetHandleByIndex(0)
      # Probe one power reading to verify the interface works.
      pynvml.nvmlDeviceGetPowerUsage(handle)
      # Log the measured GPU power resolution.
      self.logger.info("ResourceMonitor: NVML power readings enabled for GPU 0.")
      # Signal the measured resolution.
      return handle, True
    except Exception:
      # Warn that GPU power falls back to the utilization-based estimate.
      self.logger.warning(
        "ResourceMonitor: NVML unavailable; GPU power is estimated from torch utilization and the configured {} W GPU TDP.".format(
          self.gpuTdpWatts
        )
      )
      # Signal the estimated resolution.
      return None, True

  def ReadGpuPowerWatts(self) -> Optional[float]:
    r'''
    Execute ``ReadGpuPowerWatts``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      one of: None; a computed value.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``ReadGpuPowerWatts``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.ReadGpuPowerWatts()
      print(result)

    '''

    # Read the instantaneous GPU power draw in watts.
    if (not self.gpuAvailable):
      # Return None when no GPU exists on the host.
      return None
    # Use the measured NVML reading whenever the handle resolved.
    if (self.nvmlHandle is not None):
      # Attempt the measured reading with a defensive fallback.
      try:
        # Import the NVML binding lazily.
        import pynvml

        # Read the power draw in milliwatts and convert to watts.
        return float(pynvml.nvmlDeviceGetPowerUsage(self.nvmlHandle)) / 1000.0
      except Exception:
        # Fall through to the estimated reading below.
        pass
    # Estimate the power from the torch utilization probe.
    import torch

    # Resolve the GPU utilization percentage through torch.
    utilization = torch.cuda.utilization(0)
    # Scale the utilization fraction by the configured GPU TDP.
    return (float(utilization) / 100.0) * self.gpuTdpWatts

  def SampleOnce(self) -> None:
    r'''
    Execute ``SampleOnce``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      None. The procedure only produces side effects.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``SampleOnce``.
      instance = ResourceMonitor(outputDirectory="example")

      instance.SampleOnce()

    '''

    # Collect one resource sample and integrate it into the energy totals.
    now = time.time()
    cpuUtilization = None
    ramUsedGib = None
    # Guard the psutil readings behind the availability probe.
    if (self.psutilAvailable):
      # Import psutil lazily.
      import psutil

      # Read the non-blocking CPU utilization percentage.
      cpuUtilization = float(psutil.cpu_percent(interval=None))
      # Read the used RAM in gibibytes.
      ramUsedGib = float(psutil.virtual_memory().used) / (1024 ** 3)
    # Estimate the CPU power from the utilization fraction and the TDP.
    cpuPower = (cpuUtilization / 100.0) * self.cpuTdpWatts if (cpuUtilization is not None) else None
    # Read the instantaneous GPU power draw.
    gpuPower = self.ReadGpuPowerWatts()
    # Append the sample timestamp.
    self.sampleTimestamps.append(now)
    # Append the CPU utilization sample.
    self.cpuUtilizationSamples.append(cpuUtilization)
    # Append the CPU power sample.
    self.cpuPowerSamples.append(cpuPower)
    # Append the GPU power sample.
    self.gpuPowerSamples.append(gpuPower)
    # Append the used RAM sample.
    self.ramUsedGibSamples.append(ramUsedGib)
    # Integrate the power into energy on every sample after the first.
    if (self.previousSampleTime is not None):
      # Resolve the elapsed seconds since the previous sample.
      elapsed = max(now - self.previousSampleTime, 0.0)
      # Integrate the CPU power into the CPU energy accumulator.
      if (cpuPower is not None):
        # Accumulate the trapezoidal CPU energy contribution.
        self.cpuEnergyJoules += cpuPower * elapsed
      # Integrate the GPU power into the GPU energy accumulator.
      if (gpuPower is not None):
        # Accumulate the trapezoidal GPU energy contribution.
        self.gpuEnergyJoules += gpuPower * elapsed
    # Remember this sample timestamp for the next integration.
    self.previousSampleTime = now
    # Append one CSV row with the collected readings.
    with open(self.logPath, "a", encoding="utf-8") as handle:
      # Compose the CSV row from the readings.
      row = ",".join([
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "{:.3f}".format(cpuUtilization) if (cpuUtilization is not None) else "",
        "{:.3f}".format(cpuPower) if (cpuPower is not None) else "",
        "{:.3f}".format(gpuPower) if (gpuPower is not None) else "",
        "{:.3f}".format(ramUsedGib) if (ramUsedGib is not None) else "",
      ])
      # Write the CSV row.
      handle.write(row + "\n")

  def SamplingLoop(self) -> None:
    r'''
    Execute ``SamplingLoop``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      None. The procedure only produces side effects.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``SamplingLoop``.
      instance = ResourceMonitor(outputDirectory="example")

      instance.SamplingLoop()

    '''

    # Run the sampling loop until the stop flag is raised.
    while (not self.stopRequested.is_set()):
      # Collect one resource sample.
      self.SampleOnce()
      # Wait for the interval while remaining responsive to the stop flag.
      self.stopRequested.wait(self.samplingIntervalSeconds)

  def Start(self) -> "ResourceMonitor":
    r'''
    Execute ``Start``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      the value of `self`.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``Start``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.Start()
      print(result)

    '''

    # Start the background sampling thread and the total timer.
    self.startTimestamp = time.time()
    # Anchor the monotonic timer used for duration math (immune to clock adjustments).
    self.monotonicStart = time.perf_counter()
    # Write the CSV header row.
    with open(self.logPath, "w", encoding="utf-8") as handle:
      # Write the column header line.
      handle.write("Timestamp,CpuUtilizationPercent,CpuPowerWatts,GpuPowerWatts,RamUsedGiB\n")
    # Reset the integration state.
    self.previousSampleTime = None
    # Create and start the daemon sampler thread.
    self.thread = threading.Thread(target=self.SamplingLoop, daemon=True)
    # Start the sampler thread.
    self.thread.start()
    # Log the monitor startup with the resolved sensors.
    self.logger.info("ResourceMonitor [{}]: sampling every {:.2f}s (psutil CPU = {}, GPU = {}).".format(
      self.label, self.samplingIntervalSeconds, "on" if (self.psutilAvailable) else "off",
      "on" if (self.gpuAvailable) else "off"
    ))
    # Return the started monitor for chaining.
    return self

  def Stop(self) -> float:
    r'''
    Execute ``Stop``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      one of: a computed value; constant (float).

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``Stop``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.Stop()
      print(result)

    '''

    # Stop the sampling thread and resolve the total monitored duration.
    if (self.thread is None):
      # Return a zero duration for an unstarted monitor.
      return 0.0
    # Raise the stop flag consumed by the sampling loop.
    self.stopRequested.set()
    # Wait for the sampler thread to finish its final sample.
    self.thread.join(timeout=max(self.samplingIntervalSeconds * 3.0, 5.0))
    # Collect one final sample after the loop stopped.
    self.SampleOnce()
    # Resolve the total monitored duration in seconds on the monotonic clock.
    self.totalSeconds = time.perf_counter() - self.monotonicStart
    # Nullify the thread handle so the monitor cannot be stopped twice.
    self.thread = None
    # Return the total monitored duration.
    return self.totalSeconds

  def BeginPhase(self, phaseName: str) -> None:
    r'''
    Execute ``BeginPhase``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      phaseName (object): Required.

    Returns:
      None. The procedure only produces side effects.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``BeginPhase``.
      instance = ResourceMonitor(outputDirectory="example")

      instance.BeginPhase(phaseName="example")

    '''

    # Mark the start of one named execution phase on the monotonic clock.
    self.phaseStarts[phaseName] = time.perf_counter()

  def EndPhase(self, phaseName: str) -> Optional[float]:
    r'''
    Execute ``EndPhase``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      phaseName (object): Required.

    Returns:
      one of: None; the value of `duration`.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``EndPhase``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.EndPhase(phaseName="example")
      print(result)

    '''

    # Mark the end of one named execution phase and store its duration.
    startTimestamp = self.phaseStarts.pop(phaseName, None)
    # Guard against an unmatched phase end.
    if (startTimestamp is None):
      # Signal the unmatched phase end.
      return None
    # Resolve the phase duration in seconds on the monotonic clock.
    duration = time.perf_counter() - startTimestamp
    # Store the duration keyed by the phase name.
    self.phaseRecords[phaseName] = self.phaseRecords.get(phaseName, 0.0) + duration
    # Return the phase duration.
    return duration

  def BuildProfile(self) -> Dict[str, Any]:
    r'''
    Execute ``BuildProfile``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      a dict.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``BuildProfile``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.BuildProfile()
      print(result)

    '''

    # Assemble the integrated resource profile dictionary.
    sampleCount = len(self.sampleTimestamps)
    # Compute the guarded mean CPU utilization.
    meanCpuUtilization = (
      float(sum(value for value in self.cpuUtilizationSamples if (value is not None))) /
      max(len([value for value in self.cpuUtilizationSamples if (value is not None)]), 1)
      if (any(value is not None for value in self.cpuUtilizationSamples)) else None
    )
    # Compute the guarded mean GPU power.
    meanGpuPower = (
      float(sum(value for value in self.gpuPowerSamples if (value is not None))) /
      max(len([value for value in self.gpuPowerSamples if (value is not None)]), 1)
      if (any(value is not None for value in self.gpuPowerSamples)) else None
    )
    # Compute the guarded peak RAM usage.
    peakRamUsedGib = max((value for value in self.ramUsedGibSamples if (value is not None)), default=None)
    # Resolve the total energy in joules.
    totalEnergyJoules = self.cpuEnergyJoules + self.gpuEnergyJoules
    # Resolve the guarded total duration.
    totalSeconds = getattr(self, "totalSeconds", time.perf_counter() - getattr(self, "monotonicStart", time.perf_counter()))
    # Assemble the profile with CamelCase keys.
    return {
      "Label"                  : self.label,
      "TotalSeconds"           : round(totalSeconds, 3),
      "SampleCount"            : sampleCount,
      "SamplingIntervalSeconds": self.samplingIntervalSeconds,
      "MeanCpuUtilization"     : round(meanCpuUtilization, 3) if (meanCpuUtilization is not None) else None,
      "CpuEnergyJoules"        : round(self.cpuEnergyJoules, 3),
      "GpuEnergyJoules"        : round(self.gpuEnergyJoules, 3),
      "TotalEnergyJoules"      : round(totalEnergyJoules, 3),
      "TotalEnergyKwh"         : round(totalEnergyJoules / (1000.0 * 3600.0), 8),
      "Co2EstimateKg"          : round((totalEnergyJoules / (1000.0 * 3600.0)) * self.co2PerKwhKg, 8),
      "MeanGpuPowerWatts"      : round(meanGpuPower, 3) if (meanGpuPower is not None) else None,
      "MeanTotalPowerWatts"    : round(totalEnergyJoules / max(totalSeconds, 1e-9), 3),
      "PeakRamUsedGiB"         : round(peakRamUsedGib, 3) if (peakRamUsedGib is not None) else None,
      "CpuTdpWatts"            : self.cpuTdpWatts,
      "GpuTdpWatts"            : self.gpuTdpWatts,
      "Co2PerKwhKg"            : self.co2PerKwhKg,
      "GpuPowerSource"         : "nvml" if (self.nvmlHandle is not None) else (
        "estimated" if (self.gpuAvailable) else "none"),
      "PhaseSeconds"           : {name: round(seconds, 3) for (name, seconds) in sorted(self.phaseRecords.items())},
    }

  def WriteProfile(self, profilePath: Optional[str] = None) -> str:
    r'''
    Execute ``WriteProfile``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      profilePath (object): Required.

    Returns:
      the value of `resolvedPath`.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``WriteProfile``.
      instance = ResourceMonitor(outputDirectory="example")

      result = instance.WriteProfile(profilePath="path/to/input")
      print(result)

    '''

    # Persist the integrated resource profile as a JSON artifact.
    resolvedPath = profilePath or os.path.join(self.outputDirectory, self.profileFileName)
    # Assemble the integrated profile.
    profile = self.BuildProfile()
    # Persist the profile as an indented JSON artifact.
    DumpJsonFile(resolvedPath, profile)
    # Return the written profile path.
    return resolvedPath

  def LogSummary(self) -> None:
    r'''
    Execute ``LogSummary``.

    This helper performs one focused task used by the package's pipelines.

    Returns:
      None. The procedure only produces side effects.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import ResourceMonitor

      # Execute ``LogSummary``.
      instance = ResourceMonitor(outputDirectory="example")

      instance.LogSummary()

    '''

    # Log a one-line human-readable resource summary.
    profile = self.BuildProfile()
    # Log the total time, energy, and CO2 estimate in one line.
    self.logger.info(
      "ResourceMonitor [{}]: total = {:.1f}s, CPU energy = {:.1f} J, GPU energy = {:.1f} J, mean total power = {:.1f} W, CO2 estimate = {:.4f} kg.".format(
        profile["Label"], profile["TotalSeconds"], profile["CpuEnergyJoules"], profile["GpuEnergyJoules"],
        profile["MeanTotalPowerWatts"], profile["Co2EstimateKg"]
      )
    )


class PhaseTimer:
  r'''
  Context manager recording one named phase inside a ResourceMonitor.

  Examples
  --------
  .. code-block:: python

    from HMB.ResourceMonitorHelper import PhaseTimer

    # Context manager recording one named phase inside a ResourceMonitor.
    instance = PhaseTimer(
      monitor=True,
      phaseName="example",
    )

  '''

  def __init__(self, monitor: ResourceMonitor, phaseName: str) -> None:
    r'''
    Initialize the instance.

    Parameters:
      monitor (ResourceMonitor): Value supplied by the caller.
      phaseName (str): Value supplied by the caller.

    Returns:
      None: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import PhaseTimer

      # Initialize the phase timer instance.
      instance = PhaseTimer(monitor=None, phaseName="value")
      print(instance)

    '''
    # Bind the phase timer to one monitor and phase name.
    self.phaseName = phaseName
    # Persist the bound monitor instance.
    self.monitor = monitor

  def __enter__(self) -> "PhaseTimer":
    r'''
    Enter the runtime context and return this instance.

    Returns:
      PhaseTimer: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import PhaseTimer

      # Enter the runtime context and return this instance.
      instance = PhaseTimer()
      result = instance.__enter__()
      print(result)

    '''
    # Enter the phase context and mark its start.
    if (self.monitor is not None):
      # Begin the named phase.
      self.monitor.BeginPhase(self.phaseName)
    # Return the entered context.
    return self

  def __exit__(self, exceptionType: Any, exceptionValue: Any, traceback: Any) -> None:
    r'''
    Exit the runtime context, releasing the held resources.

    Parameters:
      exceptionType (Any): Value supplied by the caller.
      exceptionValue (Any): Value supplied by the caller.
      traceback (Any): Value supplied by the caller.

    Returns:
      None: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      from HMB.ResourceMonitorHelper import PhaseTimer

      # Exit the runtime context, releasing the held resources.
      instance = PhaseTimer()
      result = instance.__exit__(exceptionType=None, exceptionValue=None, traceback=None)
      print(result)

    '''
    # Exit the phase context and store its duration.
    if (self.monitor is not None):
      # End the named phase.
      self.monitor.EndPhase(self.phaseName)


def CodeCarbonCodeEstimation(func: Callable) -> Any:
  r'''
  Estimate the carbon emissions of a function call using CodeCarbon.
  Reference: https://docs.codecarbon.io/latest/

  You can also use:
    - codecarbon detect (to detect the hardware).
    - codecarbon monitor --no-api -- python your_script.py (To track any script without changing the code).

  Parameters:
    func (Callable): The function to estimate emissions for. This should be a callable that can be executed without arguments.


  Returns:
    float or None: The estimated carbon emissions in kg CO2 equivalent, or None if estimation fails.

  Examples
  --------
  .. code-block:: python

    from HMB.ResourceMonitorHelper import CodeCarbonCodeEstimation

    # Estimate the carbon emissions of a function call using CodeCarbon.
    result = CodeCarbonCodeEstimation(func=lambda x: x)
    print(result)

  '''

  try:
    from codecarbon import EmissionsTracker
    tracker = EmissionsTracker()
    tracker.start()
    func()
    emissions = tracker.stop()
    print(f"Estimated carbon emissions: {emissions} kg CO2eq")
    return emissions
  except ImportError:
    print("CodeCarbon is not installed. Please install it to use this feature.")
    return None
  except Exception as e:
    print(f"An error occurred during carbon estimation: {e}")
    return None


if __name__ == "__main__":
  # Example usage of the ResourceMonitor and PhaseTimer.
  # This code will create an output directory named "resource_logs" and log resource usage for a simulated workload.
  # Inside that folder, it will create a CSV log and a JSON profile of the resource usage.
  monitor = ResourceMonitor(outputDirectory="resource_logs").Start()
  with PhaseTimer(monitor, "ExamplePhase"):
    # Simulate some workload.
    time.sleep(5)
  monitor.Stop()
  monitor.WriteProfile()
  monitor.LogSummary()
