r'''
Helper module of the HMB Helpers Package covering timing helper.

'''

# Import the console output used by the timing and retry reports.
# Import the type hints used by the timing helpers.
from typing import Any, Callable, Optional  # Type hints for annotations.

from HMB.LoggingHelper import fprint  # Shared console printer of the package.


def RetryCall(func: Callable, attempts: int = 3, delay: float = 1.0, backoff: float = 2.0,
              exceptions: Any = (Exception,), *args, **kwargs) -> Any:
  r'''
  Call ``func`` retrying on the given exception types with exponential backoff.

  Parameters:
    func (callable): Function to call.
    attempts (int, Optional): Maximum number of attempts (must be >= 1). Default is 3.
    delay (float, Optional): Seconds to wait before the second attempt. Default is 1.0.
    backoff (float, Optional): Multiplier applied to the delay after each failed attempt. Default is 2.0.
    exceptions (tuple, Optional): Exception types that trigger a retry. Default is (Exception,).
    *args: Positional arguments forwarded to ``func``.
    **kwargs: Keyword arguments forwarded to ``func``.


  Returns:
    object: Whatever ``func`` returns on its first successful attempt.


  Raises:
    ValueError: If ``attempts`` is below one.
    Exception: The last exception raised by ``func`` after all attempts are exhausted.

  Examples
  --------
  .. code-block:: python

    from HMB.TimingHelper import RetryCall

    # Call ``func`` retrying on the given exception types with exponential backoff.
    result = RetryCall(func=lambda x: x)
    print(result)

  '''

  # Import the time module locally for the inter-attempt sleep.
  import time

  # Validate the attempt count up front.
  if (attempts < 1):
    raise ValueError("attempts must be at least 1.")
  # Track the current wait so the backoff can grow between attempts.
  currentDelay = delay
  # Try up to `attempts` times, remembering the last failure.
  lastException: Optional[BaseException] = None
  for attempt in range(attempts):
    try:
      # Invoke the wrapped function with the forwarded arguments.
      return func(*args, **kwargs)
    except exceptions as e:
      # Remember the failure for a potential re-raise.
      lastException = e
      # Only sleep when another attempt remains.
      if (attempt < attempts - 1):
        time.sleep(currentDelay)
        currentDelay *= backoff
  # All attempts failed: re-raise the last observed exception (the loop guarantees one).
  assert lastException is not None
  raise lastException


def GetTimestamp(timeFormat: str = "%Y%m%d_%H%M%S", utc: bool = False) -> Any:
  r'''
  Return the current time as a formatted timestamp string.

  Parameters:
    timeFormat (str, Optional): :mod:`time`/``strftime`` format string. Default is "%Y%m%d_%H%M%S".
    utc (bool, Optional): When True use UTC instead of local time. Default is False.


  Returns:
    str: The formatted timestamp.

  Examples
  --------
  .. code-block:: python

    from HMB.TimingHelper import GetTimestamp

    print(GetTimestamp())  # 20260101_120000

  '''

  # Import the datetime helpers locally to keep the module import surface stable.
  from datetime import datetime, timezone

  # Pick the UTC "now" or the local "now" as requested.
  now = datetime.now(timezone.utc) if (utc) else datetime.now()
  # Format the chosen instant with the caller's format string.
  return now.strftime(timeFormat)


class TimerContext(object):
  r'''
  Context manager that measures wall-clock duration of its ``with`` block.

  The timer starts on entry and stops on exit; the elapsed seconds are stored
  on the ``elapsed`` attribute and the measurement is also returned as the
  ``with`` target.

  Parameters:
    label (str, Optional): Optional label used in the string representation. Default is "block".
    printOnExit (bool, Optional): Whether to print the elapsed time when the block exits. Default is False.

  Attributes:
    label (str): Label describing the measured block.
    elapsed (float): Seconds elapsed between entry and exit (0.0 while running).

  Examples
  --------
  .. code-block:: python

    from HMB.TimingHelper import TimerContext

    with TimerContext("training") as timer:
      pass
    print(timer.elapsed >= 0.0)  # True

  '''

  def __init__(self, label="block", printOnExit=False):
    r'''
    Initialize the timer context.

    Parameters:
      label (str, Optional): Label describing the measured block. Default is "block".
      printOnExit (bool, Optional): Whether to print the elapsed time on exit. Default is False.

    Examples
    --------
    .. code-block:: python

      from HMB.TimingHelper import TimerContext

      # Initialize the timer context.
      instance = TimerContext(label="block")

    '''

    # Store user-facing options.
    self.label = label
    self.printOnExit = printOnExit
    # Initialize timing state.
    self.elapsed = 0.0
    self._start = None

  def __enter__(self):
    r'''
    Enter the timing block and start the clock.


    Returns:
      TimerContext: This timer instance (exposes ``elapsed`` after exit).

    Examples
    --------
    .. code-block:: python

      from HMB.TimingHelper import TimerContext

      # Enter the timing block and start the clock.
      instance = TimerContext(label="block")

      result = instance.__enter__()
      print(result)

    '''

    import time as _time

    # Record the monotonic start time in nanoseconds (integer clock avoids float accumulation loss).
    self._start = _time.perf_counter_ns()
    return self

  def __exit__(self, excType, excValue, traceback):
    r'''
    Exit the timing block, stop the clock, and optionally print the result.

    Parameters:
      excType (type): Exception class if one was raised inside the block, else None.
      excValue (BaseException): Exception instance if raised, else None.
      traceback (traceback): Traceback if raised, else None.


    Returns:
      bool: False so exceptions inside the block propagate unchanged.

    Examples
    --------
    .. code-block:: python

      from HMB.TimingHelper import TimerContext

      # Exit the timing block, stop the clock, and optionally print the result.
      instance = TimerContext(label="block")

      result = instance.__exit__(
      excType=None,
      excValue=None,
      traceback=None,
      )
      print(result)

    '''

    import time as _time

    # Compute the elapsed duration from the nanosecond monotonic clock.
    self.elapsed = (_time.perf_counter_ns() - self._start) / 1e9
    # Optionally report the measurement.
    if (self.printOnExit):
      fprint(f"[{self.label}] elapsed: {self.elapsed:.4f}s")
    # Never swallow exceptions from the measured block.
    return False

  def __repr__(self):
    r'''
    Return a human-readable representation of the timer state.


    Returns:
      str: Description with the label and current elapsed value.

    Examples
    --------
    .. code-block:: python

      from HMB.TimingHelper import TimerContext

      # Return a human-readable representation of the timer state.
      instance = TimerContext(label="block")

      result = instance.__repr__()
      print(result)

    '''

    # Show label and current elapsed seconds.
    return f"TimerContext(label={self.label!r}, elapsed={self.elapsed:.4f}s)"


def Retry(attempts=3, backoff=0.5, exceptions=(Exception,)):
  r'''
  Decorator: retry a callable with exponential backoff.

  Parameters:
    attempts (int, optional): Total attempts (including the first).
    Default is 3.
    backoff (float, optional): Base delay in seconds; the delay of attempt n is backoff * 2^(n-1). Default is 0.5.
    exceptions (tuple, optional): Exception types that trigger a retry. Default is (Exception,).


  Returns:
    callable: The wrapped function. It raises the last exception when all
    attempts are exhausted, and returns the callable's result otherwise.

  Examples
  --------
  .. code-block:: python

    from HMB.TimingHelper import Retry

    calls = {"n": 0}

    @Retry(attempts=3, backoff=0.01)
    def Flaky():
      calls["n"] += 1
      if (calls["n"] < 3):
        raise IOError("boom")
      return "ok"

    print(Flaky())  # ok

  '''
  import time
  from functools import wraps

  def decorator(func):
    r'''
    Run the decorator step.

    Parameters:
      func (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Run the decorator step (called inside its enclosing scope).
      result = decorator(func=None)
      print(result)

    '''
    @wraps(func)
    def wrapper(*args, **kwargs):
      r'''
      Run the wrapper step.

      Parameters:
        *args (Any): Additional values forwarded by the caller.
        **kwargs (Any): Additional values forwarded by the caller.

      Examples
      --------
      .. code-block:: python

        # Run the wrapper step (called inside its enclosing scope).
        result = wrapper(*args=None, **kwargs=None)
        print(result)

      '''
      lastError = None
      for attempt in range(1, attempts + 1):
        try:
          return func(*args, **kwargs)
        except exceptions as e:
          lastError = e
          if (attempt == attempts):
            break
          time.sleep(backoff * (2 ** (attempt - 1)))
      raise lastError

    return wrapper

  return decorator


def TimeIt(label=None):
  r'''
  Decorator and context manager that logs elapsed time via fprint.

  Parameters:
    label (str, optional): Label for the log line. Defaults to the wrapped
    function's name (decorator) or ``"block"`` (context manager).


  Returns:
    callable: As a decorator it returns the wrapped function unchanged in
    behavior; as a context manager it yields a timer object with ``.elapsed``.

  Examples
  --------
  .. code-block:: python

    import time
    from HMB.TimingHelper import TimeIt

    with TimeIt("demo") as t:
      time.sleep(0.01)
    print(t.elapsed > 0)  # True

    @TimeIt("double")
    def Twice(x):
      return x * 2

    print(Twice(21))  # 42

  '''
  import time
  from functools import wraps

  class _Timer:
    r'''
    Represent the timer component.

    Examples
    --------
    .. code-block:: python

      from HMB.TimingHelper import _Timer

      # Construct the timer component.
      instance = _Timer()
      print(instance)

    '''
    def __init__(self, name):
      r'''
      Initialize the instance.

      Parameters:
        name (Any): Value supplied by the caller.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Timer

        # Initialize the timer instance.
        instance = _Timer(name="value")
        print(instance)

      '''
      self.name = name
      self.elapsed = None

    def __enter__(self):
      r'''
      Enter the runtime context and return this instance.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Timer

        # Enter the runtime context and return this instance.
        instance = _Timer()
        result = instance.__enter__()
        print(result)

      '''
      self._start = time.perf_counter()
      return self

    def __exit__(self, excType, excVal, excTb):
      r'''
      Exit the runtime context, releasing the held resources.

      Parameters:
        excType (Any): Value supplied by the caller.
        excVal (Any): Value supplied by the caller.
        excTb (Any): Value supplied by the caller.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Timer

        # Exit the runtime context, releasing the held resources.
        instance = _Timer()
        result = instance.__exit__(excType=None, excVal=None, excTb=None)
        print(result)

      '''
      self.elapsed = time.perf_counter() - self._start
      fprint(f"[TimeIt] {self.name}: {self.elapsed:.4f}s")
      return False

  class _Factory:
    r'''
    Represent the factory component.

    Examples
    --------
    .. code-block:: python

      from HMB.TimingHelper import _Factory

      # Construct the factory component.
      instance = _Factory()
      print(instance)

    '''
    # Returned by TimeIt(...): works as a context manager directly and as a.
    # decorator factory when called with a function.
    def __init__(self, name):
      r'''
      Initialize the instance.

      Parameters:
        name (Any): Value supplied by the caller.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Factory

        # Initialize the factory instance.
        instance = _Factory(name="value")
        print(instance)

      '''
      self.name = name

    def __enter__(self):
      r'''
      Enter the runtime context and return this instance.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Factory

        # Enter the runtime context and return this instance.
        instance = _Factory()
        result = instance.__enter__()
        print(result)

      '''
      self._timer = _Timer(self.name)
      return self._timer.__enter__()

    def __exit__(self, excType, excVal, excTb):
      r'''
      Exit the runtime context, releasing the held resources.

      Parameters:
        excType (Any): Value supplied by the caller.
        excVal (Any): Value supplied by the caller.
        excTb (Any): Value supplied by the caller.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Factory

        # Exit the runtime context, releasing the held resources.
        instance = _Factory()
        result = instance.__exit__(excType=None, excVal=None, excTb=None)
        print(result)

      '''
      return self._timer.__exit__(excType, excVal, excTb)

    def __call__(self, target):
      r'''
      Call the instance with the given arguments.

      Parameters:
        target (Any): Value supplied by the caller.

      Examples
      --------
      .. code-block:: python

        from HMB.TimingHelper import _Factory

        # Call the instance with the given arguments.
        instance = _Factory()
        result = instance.__call__(target=None)
        print(result)

      '''
      # Decorator path: @TimeIt("label") over a function.
      name = self.name

      @wraps(target)
      def wrapper(*fArgs, **fKwargs):
        r'''
        Run the wrapper step.

        Parameters:
          *fArgs (Any): Additional values forwarded by the caller.
          **fKwargs (Any): Additional values forwarded by the caller.

        Examples
        --------
        .. code-block:: python

          # Run the wrapper step (called inside its enclosing scope).
          result = wrapper(*fArgs=None, **fKwargs=None)
          print(result)

        '''
        with _Timer(name):
          return target(*fArgs, **fKwargs)

      return wrapper

  return _Factory(label or "block")


def FormatTimeDelta(seconds, precision=2):
  r'''
  Format a duration into a compact human-readable string.

  Renders seconds as a combination of days, hours, minutes, and seconds,
  keeping only the units that carry a non-zero value (plus the smallest
  unit when the whole duration is below it). Long experiment runs can be
  logged with this instead of raw float seconds.

  Parameters:
    seconds (float or int): Duration in seconds. Negative values are treated as zero.
    precision (int, optional): Decimal places for the seconds component. Default is 2.

  Returns:
    str: The formatted duration, e.g. "1h 2m 5.5s" or "1m 30.0s".

  Examples
  --------
  .. code-block:: python

    from HMB.TimingHelper import FormatTimeDelta
    FormatTimeDelta(3725.5)
    # '0d 01:02:05.50'
    FormatTimeDelta(90)
    # '1m 30.00s'
    FormatTimeDelta(45.123)
    # '45.12s'
    FormatTimeDelta(90000)
    # '1d 01:00:00.00'

  '''
  # Clamp negative durations to zero.
  seconds = max(float(seconds), 0.0)
  # Split into the whole-second part and the fractional remainder.
  wholeSeconds = int(seconds)
  fraction = seconds - wholeSeconds
  # Decompose the whole seconds into days, hours, minutes, and seconds.
  days, remainder = divmod(wholeSeconds, 86400)
  hours, remainder = divmod(remainder, 3600)
  minutes, secs = divmod(remainder, 60)
  # Attach the fractional remainder to the seconds component.
  secsWithFraction = secs + fraction
  # Build the "Xd hh:mm:ss" clock form when the duration reaches an hour.
  if (days or hours):
    return (f"{days}d {hours:02d}:{minutes:02d}:{secsWithFraction:0{precision + 3}.{precision}f}"
            .replace("d 00:", "d "))
  # Build the short "Xm Y.YYs" form for sub-hour durations.
  if (minutes):
    return f"{minutes}m {secsWithFraction:.{precision}f}s"
  # Plain seconds for very short durations.
  return f"{seconds:.{precision}f}s"
