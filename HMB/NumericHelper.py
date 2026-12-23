r'''
Helper module of the HMB Helpers Package covering numeric helper.

'''

# Import NumPy for the array-backed numeric operations.
import numpy  # NumPy library for numerical operations.
# Import the type hints used by the numeric helpers.
from typing import Any, Optional  # Type hints for annotations.


def SafeTrapz(y: Any, x: Any = None) -> Any:
  r'''
  Robust trapezoidal integration wrapper.

  Tries to use numpy.trapezoid first (NumPy >= 2.0 renamed trapz to trapezoid),
  then numpy.trapz (NumPy < 2.0), and finally a pure-Python implementation that
  computes the trapezoidal rule over the provided samples, so the same call
  works on every NumPy generation.

  Parameters:
    y (Sequence): y values (list/tuple/ndarray)
    x (Sequence|None): x coordinates. If None, samples are assumed to be equally spaced at integer positions 0..len(y)-1.


  Returns:
    float: Approximated integral value (area).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.NumericHelper import SafeTrapz

    # Robust trapezoidal integration wrapper.
    result = SafeTrapz(y=np.zeros((4, 4)))
    print(result)

  '''

  try:
    import numpy as np
    # Prefer numpy.trapezoid (NumPy >= 2.0) when available.
    if (hasattr(np, "trapezoid")):
      return float(np.trapezoid(y, x=x))
    # Fall back to numpy.trapz (NumPy < 2.0) when available.
    if (hasattr(np, "trapz")):
      return float(np.trapz(y, x=x))
  except (TypeError, ValueError, AttributeError):
    pass

  # Fallback pure-Python trapezoidal integration.
  try:
    ylist = list(y)
    if (x is None):
      xlist = list(range(len(ylist)))
    else:
      xlist = list(x)
    if (len(ylist) != len(xlist)):
      # Shapes mismatch - cannot integrate.
      raise ValueError("y and x must have the same length for trapezoidal integration.")
    area = 0.0
    for i in range(len(ylist) - 1):
      yi = float(ylist[i])
      yi1 = float(ylist[i + 1])
      xi = float(xlist[i])
      xi1 = float(xlist[i + 1])
      area += 0.5 * (yi + yi1) * (xi1 - xi)
    return area
  except Exception:
    # As a last resort, return 0.0.
    return 0.0


def Clamp(value: float, minValue: float, maxValue: float) -> Any:
  r'''
  Clamp a numeric value into the inclusive range [minValue, maxValue].

  Parameters:
    value (int or float): Value to clamp.
    minValue (int or float): Lower bound of the range.
    maxValue (int or float): Upper bound of the range.


  Returns:
    int or float: The clamped value (same numeric type family as the input).


  Raises:
    ValueError: If ``minValue`` is greater than ``maxValue``.

  Examples
  --------
  .. code-block:: python

    from HMB.NumericHelper import Clamp

    print(Clamp(15, 0, 10))  # 10
    print(Clamp(-3, 0, 10))  # 0

  '''

  # Reject inverted ranges instead of silently swapping the bounds.
  if (minValue > maxValue):
    raise ValueError("minValue must not exceed maxValue.")
  # Apply min/max in the right order to pin the value into the range.
  return max(minValue, min(maxValue, value))


def Rescale(value: float, inMin: int, inMax: int, outMin: float = 0.0, outMax: float = 1.0, clamp: bool = True) -> Any:
  r'''
  Linearly rescale a value from one range to another.

  Parameters:
    value (float): Input value expressed in the [inMin, inMax] range.
    inMin (float): Lower bound of the input range.
    inMax (float): Upper bound of the input range.
    outMin (float, Optional): Lower bound of the output range. Default is 0.0.
    outMax (float, Optional): Upper bound of the output range. Default is 1.0.
    clamp (bool, Optional): When True (default) clamp the result into [outMin, outMax].


  Returns:
    float: The rescaled value.


  Raises:
    ValueError: If the input range is degenerate (inMin == inMax).

  Examples
  --------
  .. code-block:: python

    from HMB.NumericHelper import Rescale

    print(Rescale(5, 0, 10, 0, 100))  # 50.0

  '''

  # A degenerate input range cannot define a linear mapping.
  if (inMin == inMax):
    raise ValueError("inMin and inMax must differ.")
  # Compute the normalized position of the value inside the input range.
  normalized = (value - inMin) / (inMax - inMin)
  # Map the normalized position onto the output range.
  result = outMin + normalized * (outMax - outMin)
  # Optionally clamp the result so it stays inside the output range.
  if (clamp):
    result = Clamp(result, min(outMin, outMax), max(outMin, outMax))
  # Return the rescaled value.
  return result


def NormalizeList(values: float, minValue: Optional[float] = None, maxValue: Optional[float] = None) -> Any:
  r'''
  Normalize a sequence of numbers to the [0, 1] range using its own or provided extremes.

  Parameters:
    values (sequence): Numbers to normalize.
    minValue (float, Optional): Explicit lower extreme; when None the sequence minimum is used.
    maxValue (float, Optional): Explicit upper extreme; when None the sequence maximum is used.


  Returns:
    numpy.ndarray: Array of normalized values with the same length as the input.


  Raises:
    ValueError: If the effective range is degenerate (all values equal).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.NumericHelper import NormalizeList

    print(NormalizeList([0, 5, 10]))  # [0.  0.5 1. ]

  '''

  # Convert the input to a float array once.
  arr = numpy.asarray(values, dtype=float)
  # Fall back to the sequence's own extremes when none were provided.
  if (minValue is None):
    minValue = arr.min()
  if (maxValue is None):
    maxValue = arr.max()
  # Reject a degenerate range (would divide by zero).
  if (minValue == maxValue):
    raise ValueError("Cannot normalize a degenerate range (min == max).")
  # Apply the linear min-max normalization.
  return (arr - minValue) / (maxValue - minValue)


def SafeDivide(numerator: Any, denominator: int, default: float = 0.0, epsilon: float = 1e-12) -> Any:
  r'''
  Divide two values, returning a default instead of raising (or producing inf) on zero denominators.

  Parameters:
    numerator (float or array-like): Numerator value(s).
    denominator (float or array-like): Denominator value(s).
    default (float, Optional): Value returned where the denominator is (near) zero. Default is 0.0.
    epsilon (float, Optional): Absolute threshold under which a denominator is treated as zero. Default is 1e-12.


  Returns:
    float or numpy.ndarray: Element-wise safe division result.

  Examples
  --------
  .. code-block:: python

    from HMB.NumericHelper import SafeDivide
    SafeDivide(1, 0)          # -> 0.0
    SafeDivide([1, 2], [2, 0])  # -> [0.5, 0.0]

  '''

  # Convert inputs once so scalars and arrays share one code path.
  num = numpy.asarray(numerator, dtype=float)
  den = numpy.asarray(denominator, dtype=float)
  # Identify denominators that are effectively zero.
  zeroMask = numpy.abs(den) < epsilon
  # Protect the division, then substitute the default where masked.
  with numpy.errstate(divide="ignore", invalid="ignore"):
    safeDen = numpy.where(zeroMask, 1.0, den)
    result = num / safeDen
  result = numpy.where(zeroMask, default, result)
  # Collapse 0-d arrays back to Python floats for scalar inputs.
  if (result.ndim == 0):
    return float(result)
  # Return arrays unchanged.
  return result


def IsClose(value: float, target: Any, tolerance: float = 1e-9) -> Any:
  r'''
  Check whether a value is within an absolute tolerance of a target.

  Parameters:
    value (float or array-like): Value(s) to test.
    target (float or array-like): Reference value(s).
    tolerance (float, Optional): Maximum absolute difference accepted. Default is 1e-9.


  Returns:
    bool or numpy.ndarray: True where ``abs(value - target) <= tolerance``.

  Examples
  --------
  .. code-block:: python

    from HMB.NumericHelper import IsClose
    IsClose(0.1 + 0.2, 0.3)  # -> True

  '''

  # Delegate to numpy for scalar and array inputs alike.
  result = numpy.abs(numpy.asarray(value, dtype=float) - numpy.asarray(target, dtype=float)) <= tolerance
  # Collapse 0-d results to plain booleans.
  if (isinstance(result, numpy.ndarray) and result.ndim == 0):
    return bool(result)
  # Return arrays or native bools unchanged.
  return result


def RoundToSignificantFigures(value: float, figures: int = 3) -> Any:
  r'''
  Round a value to a fixed number of significant figures.

  Parameters:
    value (float or array-like): Value(s) to round.
    figures (int, Optional): Number of significant figures to keep (at least 1). Default is 3.


  Returns:
    float or numpy.ndarray: Rounded value(s); zero is returned unchanged.

  Examples
  --------
  .. code-block:: python

    from HMB.NumericHelper import RoundToSignificantFigures
    RoundToSignificantFigures(0.000123456, 3)  # -> 0.000123

  '''

  # Require at least one significant figure.
  figures = max(1, int(figures))
  arr = numpy.asarray(value, dtype=float)
  # Compute the order of magnitude per element (zero maps to magnitude 1).
  magnitude = numpy.floor(numpy.log10(numpy.abs(numpy.where(arr == 0, 1.0, arr))))
  # Decimal places to keep = figures - 1 - order of magnitude.
  decimals = (figures - 1) - magnitude
  # numpy.round supports negative decimals for magnitudes >= figures.
  result = numpy.round(arr, decimals.astype(int))
  # Collapse 0-d arrays back to Python floats.
  if (result.ndim == 0):
    return float(result)
  # Return arrays unchanged.
  return result


def MovingAverage(values: float, window: int = 3, mode: str = "same") -> Any:
  r'''
  Compute the moving (rolling) average of a 1-D sequence.

  Parameters:
    values (sequence): Input sequence of numbers.
    window (int, Optional): Window size (at least 1, clipped to the length). Default is 3.
    mode (str, Optional): "same" returns the input length (edge-padded), "valid" returns only full windows. Default is "same".


  Returns:
    numpy.ndarray: Smoothed sequence.

  Examples
  --------
  .. code-block:: python

    from HMB.NumericHelper import MovingAverage
    MovingAverage([1, 2, 3, 4, 5], window=2, mode="valid")  # -> [1.5, 2.5, 3.5, 4.5]

  '''

  # Validate the window size once.
  window = int(window)
  if (window < 1):
    raise ValueError("Window size must be at least 1.")
  # Convert the input once.
  arr = numpy.asarray(values, dtype=float)
  # A window of one (or larger than the data) degenerates to the mean-padded original.
  window = min(window, arr.size)
  if (window <= 1 or arr.size == 0):
    return arr.copy()
  # Build a uniform kernel and convolve.
  kernel = numpy.ones(window) / window
  if (mode == "valid"):
    return numpy.convolve(arr, kernel, mode="valid")
  # "same": pad edges by reflecting so output length matches input.
  pad = window // 2
  padded = numpy.pad(arr, pad, mode="edge")
  smoothed = numpy.convolve(padded, kernel, mode="same")
  # Align the convolution result with the input length.
  start = (smoothed.size - arr.size) // 2
  return smoothed[start:start + arr.size]
