r'''
Helper module of the HMB Helpers Package covering plots helper.

'''

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas
import pandas as pd
import random
from matplotlib.patches import Patch
from pathlib import Path
from typing import Any, Optional, Tuple

COLORS = [
  "orange", "tab:blue", "tab:green", "tab:red", "tab:purple", "tab:brown",
  "tab:pink", "tab:gray", "tab:olive", "tab:cyan", "gold", "lime", "teal",
  "navy", "maroon", "coral", "darkgreen", "darkblue", "darkred", "darkorange"
]


def ShuffleColors(seed=None):
  r'''
  Return a shuffled copy of the module color palette (deterministic with a seed).

  The palette order was previously shuffled once at import time, which made the
  module's import order affect every later plot. Shuffling now happens per call
  and never mutates the module-level COLORS list.

  Parameters:
    seed (int, Optional): Seed for a deterministic shuffle. Default is None.

  Returns:
    list: A new shuffled list of color names.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import ShuffleColors

    # Return a shuffled copy of the module color palette (deterministic with a seed).
    result = ShuffleColors(seed=42)
    print(result)

  '''

  colors = list(COLORS)
  if (seed is None):
    random.shuffle(colors)
  else:
    random.Random(seed).shuffle(colors)
  return colors


def GetRandomCMAPalette(fromAll=False):
  r'''
  Get a random color palette from Matplotlib.

  Parameters:
    fromAll (bool): If True, select from all available colormaps. If False, select from a curated subset of visually distinct colormaps. Default is False.

  Returns:
    str: Name of the randomly selected colormap.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import GetRandomCMAPalette

    # Get a random color palette from Matplotlib.
    result = GetRandomCMAPalette(fromAll=False)
    print(result)

  '''

  # Get a list of all available colormap names in Matplotlib.
  if (fromAll):
    cmapNames = plt.colormaps()
  else:
    # Curated list of visually distinct colormaps for better aesthetics in plots.
    cmapNames = [
      "tab10", "Set1", "Set2", "Set3", "Pastel1", "Pastel2",
      "Dark2", "Accent", "Paired", "viridis", "plasma", "inferno",
      "magma", "cividis", "tab20", "tab20b", "tab20c"
    ]
  # Randomly select one colormap name from the list.
  randomCmap = random.choice(cmapNames)
  # Return the name of the randomly selected colormap.
  return randomCmap


def GetCmapColors(cmap, noColors, darkColorsOnly=True, darknessThreshold=0.7):
  r'''
  Utility to get a list of unique colors from a matplotlib colormap.

  Parameters:
    cmap (str or Colormap): Name of the colormap or a Colormap object.
    noColors (int): Number of distinct colors to generate.
    darkColorsOnly (bool, optional): Whether to filter out light colors. Default is True.
    darknessThreshold (float, optional): Brightness threshold to classify colors as dark. Default is 0.7.

  Returns:
    list: List of unique RGBA color tuples.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import GetCmapColors

    # Utility to get a list of unique colors from a matplotlib colormap.
    result = GetCmapColors(
      cmap="auto",
      noColors=1,
    )
    print(result)

  '''

  # Filter out light colors based on perceived brightness (YIQ formula).
  def IsDark(color):
    r'''
    Execute ``IsDark``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      color (object): Required.

    Returns:
      a bool.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import IsDark

      # Execute ``IsDark``.
      result = IsDark(color=None)
      print(result)

    '''

    r, g, b = color[:3]
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    return brightness < darknessThreshold

  # Get the colormap object.
  if (isinstance(cmap, str)):
    cmapObj = plt.get_cmap(cmap)
  else:
    cmapObj = cmap

  # To maximize uniqueness, sample evenly spaced points in the colormap.
  allColors = [cmapObj(i / max(noColors, 1)) for i in range(noColors)]

  if (darkColorsOnly):
    # Filter to keep only dark colors.
    darkColors = [c for c in allColors if IsDark(c)]

    # If not enough dark colors, try to fill with more from the colormap.
    if (len(darkColors) < noColors):
      # Try to get more dark colors by oversampling.
      extraColors = [cmapObj(i / 1000.0) for i in range(1000)]
      extraDark = [c for c in extraColors if (IsDark(c) and c not in darkColors)]
      darkColors.extend(extraDark)

      # Remove duplicates while preserving order.
      seen = set()
      uniqueDark = []
      for c in darkColors:
        if (c not in seen):
          uniqueDark.append(c)
          seen.add(c)
      darkColors = uniqueDark

    # If still not enough, repeat or fallback.
    if (len(darkColors) >= noColors):
      return darkColors[:noColors]
    elif (len(darkColors) > 0):
      repeats = (noColors // len(darkColors)) + 1
      extended = (darkColors * repeats)[:noColors]
      return extended
    else:
      return allColors
  else:
    # Remove duplicates if any (shouldn't be, but for safety).
    seen = set()
    uniqueColors = []
    for c in allColors:
      if (c not in seen):
        uniqueColors.append(c)
        seen.add(c)
    if (len(uniqueColors) >= noColors):
      return uniqueColors[:noColors]
    else:
      repeats = (noColors // len(uniqueColors)) + 1
      extended = (uniqueColors * repeats)[:noColors]
      return extended


def Hex2RGB(hexColor: Any, isRGBA: bool = False) -> Any:
  r'''
  Convert a hexadecimal color string to an RGB or RGBA tuple.

  Parameters:
    hexColor (str): Hexadecimal color string (e.g., "#RRGGBB" or "RRGGBB").
    isRGBA (bool): If True, return an RGBA tuple; otherwise, return an RGB tuple. Default is False.


  Returns:
    tuple: A tuple representing the RGB or RGBA color.

  .. code-block:: python

    from HMB.PlotsHelper import Hex2RGB

    print(Hex2RGB("#FF5733"))  # (255, 87, 51).
    print(Hex2RGB("#FF5733", isRGBA=True))  # (255, 87, 51, 255).

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import Hex2RGB

    # Convert a hexadecimal color string to an RGB or RGBA tuple.
    result = Hex2RGB(hexColor=None)
    print(result)

  '''

  hexColor = hexColor.lstrip("#")
  if (len(hexColor) in (3, 4)):
    hexColor = ''.join([c * 2 for c in hexColor])
  if (len(hexColor) == 8):
    r = int(hexColor[0:2], 16)
    g = int(hexColor[2:4], 16)
    b = int(hexColor[4:6], 16)
    a = int(hexColor[6:8], 16)
    return (r, g, b, a) if isRGBA else (r, g, b)
  elif (len(hexColor) == 6):
    r = int(hexColor[0:2], 16)
    g = int(hexColor[2:4], 16)
    b = int(hexColor[4:6], 16)
    return (r, g, b, 255) if isRGBA else (r, g, b)
  else:
    raise ValueError("Invalid hex color length. Expected 3, 4, 6, or 8 characters.")


# Define a function to plot a heatmap from 2D data with flexible options.
def PlotHeatmap(
  data: np.ndarray,
  rowLabels: list[str],
  colLabels: list[str],
  title: str = "Heatmap",
  xlabel: str = "Column",
  ylabel: str = "Row",
  cmap: Any = "viridis",
  vmin: Optional[float] = None,
  vmax: Optional[float] = None,
  valueFormat: str = "{:.2f}",
  annotate: bool = True,
  fontSize: int = 7,
  figSize: Optional[tuple[float, float]] = None,
  colorbarLabel: Optional[str] = None,
  save: bool = False,
  savePath: Optional[Path | str] = None,
  fileName: Optional[str] = None,
  dpi: int = 300,
  display: bool = True,
  colorbar: bool = True,
  returnFig: bool = False,
) -> Optional[plt.Figure]:
  r'''
  Plot a labeled heatmap from a 2D numeric array with flexible display and saving options.

  Parameters:
    data (numpy.ndarray): 2D numeric array to visualize (shape: [n_rows, n_cols]).
    rowLabels (list): Labels for the heatmap rows (y-axis). Length must match data.shape[0].
    colLabels (list): Labels for the heatmap columns (x-axis). Length must match data.shape[1].
    title (str): Plot title. Default is "Heatmap".
    xlabel (str): Label for x-axis. Default is "Column".
    ylabel (str): Label for y-axis. Default is "Row".
    cmap (matplotlib.colors.Colormap or str): Colormap to use for the heatmap. Default is "viridis".
    vmin (float or None): Minimum data value mapped to the colormap. Default is None.
    vmax (float or None): Maximum data value mapped to the colormap. Default is None.
    valueFormat (str): Format string used to annotate cell values (default: "{:.2f}").
    annotate (bool): Whether to annotate each cell with its numeric value. Default is True.
    fontSize (int): Font size used for annotations and axis labels. Default is 7.
    figSize (tuple): Figure size in inches. If None a size is inferred from label lengths.
    colorbarLabel (str or None): Label for the colorbar if shown.
    save (bool): Whether to save the plot. Default is False.
    savePath (str or pathlib.Path or None): Path to save the figure. If provided and `save` is False
      the function will still save to this path (legacy behavior).
    fileName (str or None): Alternative filename to save the figure when `save` is True.
    dpi (int): DPI for saving the figure. Default is 300.
    display (bool): Whether to display the plot using plt.show. Default is True.
    colorbar (bool): Whether to show a colorbar. Default is True.
    returnFig (bool): Whether to return the matplotlib Figure object. Default is False.

  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - When saving, a PNG sibling file is written alongside the requested format where possible.
    - The function tolerates NaN/Inf in the data: those cells are not annotated.
    - Backwards compatibility: if `savePath` is provided without `save`, the function
      will still save to `savePath` (behavior maintained from prior versions).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import PlotHeatmap

    data = np.random.rand(4, 6)
    PlotHeatmap(
      data,
      rowLabels=[f"R{i}" for i in range(4)],
      colLabels=[f"C{j}" for j in range(6)],
      title="Example Heatmap",
      annotate=True,
      display=True,
    )

  '''

  # Compute default figure size when not provided.
  if (figSize is None):
    # Set figure width and height based on label counts.
    figSize = (
      max(6.0, float(len(colLabels)) * 0.6),
      max(4.0, float(len(rowLabels)) * 0.4)
    )

  # Create a new matplotlib Figure and Axes for the heatmap.
  fig, ax = plt.subplots(figsize=figSize)

  # Display the data array as an image on the Axes with the provided colormap.
  im = ax.imshow(data, aspect="auto", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)

  # Set y-axis tick positions based on number of rows.
  ax.set_yticks(np.arange(len(rowLabels)))

  # Set y-axis tick labels from the provided rowLabels.
  ax.set_yticklabels(rowLabels)

  # Set x-axis tick positions based on number of columns.
  ax.set_xticks(np.arange(len(colLabels)))

  # Set x-axis tick labels from the provided colLabels and rotate for readability.
  ax.set_xticklabels(colLabels, rotation=45, ha="right")

  # Set the x-axis label text.
  ax.set_xlabel(xlabel)

  # Set the y-axis label text.
  ax.set_ylabel(ylabel)

  # Set the title if provided.
  if (title and len(title) > 0):
    # Assign the title text to the Axes.
    ax.set_title(title)

  # Optionally add a colorbar to the Figure.
  cbar = None
  if (colorbar):
    # Create a colorbar for the image using the Figure and Axes.
    cbar = fig.colorbar(im, ax=ax)
    # Set the colorbar label if provided.
    if (colorbarLabel is not None):
      # Assign the label text to the colorbar.
      cbar.set_label(colorbarLabel)

  # Optionally annotate each cell with its numeric value.
  if (annotate):
    # Compute the maximum of the data for thresholding text color.
    try:
      dataMax = np.nanmax(data)
    except Exception:
      # If computing the maximum fails, set dataMax to None.
      dataMax = None
    # Compute a threshold to decide text color for contrast.
    thresh = (dataMax / 2.0) if (dataMax is not None and dataMax != 0) else None

    # Iterate over rows to annotate cell values.
    for i in range(data.shape[0]):
      # Iterate over columns for each row.
      for j in range(data.shape[1]):
        # Read the cell value from the data array.
        val = data[i, j]
        # Skip annotation for NaN or infinite values.
        if (not (np.isnan(val) or np.isinf(val))):
          # Default text color for annotations.
          color = "white"
          # If threshold is available, choose text color for contrast.
          if (thresh is not None):
            try:
              # Use white text when value is above threshold, otherwise black.
              color = "white" if val > thresh else "black"
            except Exception:
              # Fallback to white in case of any error.
              color = "white"

          # Draw the annotation text at the center of the cell.
          ax.text(
            j, i,
            valueFormat.format(val),
            ha="center", va="center",
            color=color,
            fontsize=fontSize
          )

  # Tighten the layout of the Figure to avoid clipping labels.
  fig.tight_layout()

  # Optionally save the Figure to disk when requested.
  if (save):
    # Initialize the target path variable.
    targetPath: Optional[Path] = None
    # Prefer explicit savePath if provided.
    if (savePath is not None):
      # Convert savePath to a Path object.
      targetPath = Path(savePath)
    elif (fileName is not None):
      # Convert fileName to a Path object.
      targetPath = Path(fileName)

    # If a target path was determined, create directories and save.
    if (targetPath is not None):
      # Ensure parent directories exist.
      targetPath.parent.mkdir(parents=True, exist_ok=True)
      # Determine file extension for additional PNG save.
      ext = targetPath.suffix.lower().lstrip(".")
      try:
        # Attempt to save the Figure to the requested path.
        fig.savefig(str(targetPath), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        # Print an error message if saving fails.
        print(f"Error saving heatmap: {e}")
      # Also write a PNG sibling file when the primary extension is not PNG.
      if (ext != "png"):
        try:
          # Save a PNG sibling file.
          fig.savefig(str(targetPath.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
        except Exception:
          # Ignore PNG save errors silently.
          pass

  # Backwards compatibility: save when savePath provided even if save is False.
  if (savePath is not None) and (not save) and (fileName is None):
    try:
      # Convert the legacy savePath to a Path object.
      pathObj = Path(savePath)
      # Ensure parent directories exist.
      pathObj.parent.mkdir(parents=True, exist_ok=True)
      # Save the Figure to the legacy path.
      fig.savefig(str(pathObj), dpi=dpi, bbox_inches="tight")
      # Inform the user where the heatmap was saved.
      print(f"Heatmap saved to: {pathObj}")
    except Exception:
      # Ignore save errors in legacy path behavior.
      pass

  # Optionally display the Figure using matplotlib's show.
  if (display):
    # Show the Figure on screen.
    plt.show()

  # Close the Figure to release resources.
  plt.close(fig)

  # Optionally return the created Figure object.
  if (returnFig):
    # Return the Figure instance to the caller.
    return fig

  # Return None when not returning the Figure.
  return None


# Define a function to plot a bar chart from values and labels.
def PlotBarChart(
  values: list[float],
  labels: list[str],
  title: str = "",
  ylabel: str = "",
  save: bool = False,
  savePath: Optional[Path | str] = None,
  fileName: Optional[str] = None,
  color: Any = "tab:blue",
  colors: Optional[list[str]] = None,
  alpha: float = 0.85,
  dpi: int = 300,
  display: bool = True,
  annotate: bool = False,
  annotateFormat: str = "{:.4f}",
  annotateFontSize: Optional[int] = None,
  fontSize: int = 10,
  figSize: Optional[tuple[float, float]] = None,
  rotation: float = 45,
  returnFig: bool = False,
) -> Optional[plt.Figure]:
  r'''
  Create a bar chart from values and labels with options to annotate, save, display and return the Figure.

  Parameters:
    values (list): Numeric heights for each bar.
    labels (list): Labels for each bar (x-axis). Must have the same length as `values`.
    title (str): Plot title. Default is empty.
    ylabel (str): Label for the y-axis.
    save (bool): Whether to save the plot. Default is False.
    savePath (str or pathlib.Path or None): Path to save the figure. Kept for backward compatibility;
      when provided and `save` is False the function will still save to this path.
    fileName (str or None): Alternative filename to save the figure when `save` is True.
    color (str or color spec): Single color for all bars (default: "tab:blue").
    colors (list or None): Per-bar color list. When provided it overrides `color`.
    alpha (float): Alpha (opacity) applied to bars. Default is 0.85.
    dpi (int): DPI for saving the figure. Default is 300.
    display (bool): Whether to display the plot using plt.show. Default is True.
    annotate (bool): Whether to annotate each bar with its numeric value. Default is False.
    annotateFormat (str): Format string used for bar annotations (default: "{:.2f}").
    annotateFontSize (int or None): Font size for annotations. If None a size is derived from `fontSize`.
    fontSize (int): Base font size for axis labels and ticks. Default is 10.
    figSize (tuple or None): Figure size in inches. When None a width is inferred from number of bars.
    rotation (float): Rotation applied to x tick labels (degrees). Default is 45.
    returnFig (bool): Whether to return the matplotlib Figure object. Default is False.

  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - When saving, a PNG sibling file is written alongside other formats where possible.
    - Backwards compatibility: if `savePath` is provided without `save`, the function
      will still save to `savePath` (preserving legacy behavior).

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotBarChart
    PlotBarChart([1.2, 3.4, 2.1], ["A", "B", "C"], title="Counts", annotate=True)

  '''

  # Validate that values and labels lengths match.
  if (len(values) != len(labels)):
    # Raise when lengths mismatch.
    raise ValueError("Length of 'values' must match 'labels'.")

  # Return early when there are no labels to plot.
  if (len(labels) == 0):
    # Nothing to plot; return None to indicate no figure created.
    return None

  # Infer a default figure size when not provided.
  if (figSize is None):
    # Compute width based on number of labels.
    figWidth = max(6.0, float(len(labels)) * 0.5)
    # Set figSize tuple.
    figSize = (figWidth, 4.0)

  # Create a new Figure and Axes for the bar chart.
  fig, ax = plt.subplots(figsize=figSize)

  # Add dashed grid lines along the y-axis for readability.
  ax.yaxis.grid(True, linestyle="--", which="major", color="grey", alpha=0.6)
  # Keep the dashed grid lines behind the bars.
  ax.set_axisbelow(True)

  # Decide bar colors: prefer per-bar list when provided.
  if (colors is not None):
    # Use the provided per-bar colors.
    barColors = colors
  else:
    # Use a single color specification for all bars.
    barColors = color

  # Draw the bars on the Axes.
  bars = ax.bar(range(len(labels)), values, color=barColors, alpha=alpha)

  # Keep the bar edges sharp.
  ax.bar(range(len(labels)), values, color=barColors, alpha=alpha, edgecolor="black", linewidth=0.7)

  # Set x tick positions for each label.
  ax.set_xticks(range(len(labels)))

  # Set x tick labels with rotation and font size.
  ax.set_xticklabels(labels, rotation=rotation, ha="center", fontsize=fontSize)

  # Set the y-axis label text.
  ax.set_ylabel(ylabel, fontsize=fontSize)

  # Set the title when provided.
  if (title and len(title) > 0):
    # Assign the title text to the Axes.
    ax.set_title(title, fontsize=fontSize)

  # Tighten layout to avoid clipping.
  fig.tight_layout()

  # Optionally annotate each bar with its value placed in the middle and rotated 45 degrees.
  if (annotate):
    # Derive a sensible annotation font size when not explicitly provided.
    if (annotateFontSize is None):
      # Compute annotation font size relative to base font size.
      annotateFontSize = max(8, int(fontSize * 0.9))

    # Iterate over bars to place annotation texts at the bar center with rotation.
    for idx, bar in enumerate(bars):
      # Safely format the annotation label.
      try:
        label = annotateFormat.format(values[idx])
      except Exception:
        label = str(values[idx])

      # Get bar height for vertical placement (works for positive and negative bars).
      barHeight = float(bar.get_height())

      # Compute bar bottom/top and center (handles both positive and negative values).
      barBottom = float(bar.get_y())
      barTop = barBottom + float(bar.get_height())
      barCenter = barBottom + (barHeight / 2.0)

      # Determine axis span to decide whether there's room inside the bar for the label.
      yMin, yMax = ax.get_ylim()
      ySpan = max(1e-6, (yMax - yMin))

      # If the bar height is large enough relative to the axis span, put the label inside (vertically centered).
      # Otherwise place it slightly above the bar top and expand y-limits if needed.
      minRatioForInside = 0.08
      if (abs(barHeight) >= (ySpan * minRatioForInside)):
        yPos = barCenter
        va = "center"
        clipOn = True
      else:
        offset = ySpan * 0.02
        # For positive bars place above top, for negative bars place below bottom.
        if (barHeight >= 0):
          yPos = barTop + offset
          va = "bottom"
          # Expand y-axis top if label would be out of bounds.
          if (yPos > yMax):
            ax.set_ylim(yMin, yPos + ySpan * 0.05)
        else:
          # Negative bar: put label below the bar.
          yPos = barTop - offset
          va = "top"
          if yPos < yMin:
            ax.set_ylim(yPos - ySpan * 0.05, yMax)
        clipOn = False

      # Determine x position centered on the bar.
      xPos = bar.get_x() + bar.get_width() / 2.0

      # Place the annotation. Use different vertical alignment and clipping depending on placement.
      ax.text(
        xPos, yPos, label,
        ha="center",
        va=va,
        fontsize=annotateFontSize,
        rotation=45,
        color="black",
        clip_on=clipOn,
        zorder=10,
      )

  # Optionally save the bar chart to disk when requested.
  if (save):
    # Initialize target path variable.
    targetPath: Optional[Path] = None
    # Prefer explicit savePath when provided.
    if (savePath is not None):
      # Convert savePath to a Path object.
      targetPath = Path(savePath)
    elif (fileName is not None):
      # Convert fileName to a Path object.
      targetPath = Path(fileName)

    # If a target path was determined, persist the figure.
    if (targetPath is not None):
      # Create parent directories if required.
      targetPath.parent.mkdir(parents=True, exist_ok=True)
      try:
        # Save the Figure to the requested path.
        fig.savefig(str(targetPath), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        # Print an error message if saving fails.
        print(f"Error saving bar chart: {e}")
      # Also save a PNG copy when the primary extension is not PNG.
      if (targetPath.suffix.lower().lstrip(".") != "png"):
        try:
          # Save a PNG sibling file.
          fig.savefig(str(targetPath.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
        except Exception:
          # Ignore errors when saving the PNG copy.
          pass

  # Legacy behavior: if savePath provided but save is False, still save for compatibility.
  if ((savePath is not None) and (not save) and (fileName is None)):
    try:
      # Convert the legacy savePath to a Path object.
      pathObj = Path(savePath)
      # Ensure parent directories exist.
      pathObj.parent.mkdir(parents=True, exist_ok=True)
      # Save the Figure to the legacy path.
      fig.savefig(str(pathObj), dpi=dpi, bbox_inches="tight")
      # Inform the user where the bar chart was saved.
      print(f"Bar chart saved to: {pathObj}")
    except Exception:
      # Ignore legacy save errors.
      pass

  # Optionally display the Figure on screen.
  if (display):
    # Show the Figure using matplotlib.
    plt.show()

  # Close the Figure to release memory.
  plt.close(fig)

  # Optionally return the Figure instance to the caller.
  if (returnFig):
    # Return the Figure object.
    return fig

  # Return None when not returning the Figure.
  return None


# Additional generic plot helpers.
def PlotHorizontalBarChart(
  values: list[float],
  labels: list[str],
  title: str = "",
  xlabel: str = "",
  save: bool = False,
  savePath: Optional[Path | str] = None,
  fileName: Optional[str] = None,
  color: Any = "tab:blue",
  colors: Optional[list[str]] = None,
  alpha: float = 0.85,
  dpi: int = 300,
  display: bool = True,
  annotate: bool = False,
  annotateFormat: str = "{:.4f}",
  annotateFontSize: Optional[int] = None,
  fontSize: int = 10,
  figSize: Optional[tuple[float, float]] = None,
  returnFig: bool = False,
) -> Optional[plt.Figure]:
  r'''
  Create a horizontal bar chart (bars extend along the x-axis) with labeled y-axis.

  This helper creates a horizontal bar chart suitable for categorical counts or scores.
  It mirrors the options and backwards-compatible saving behavior of `PlotBarChart`.

  Parameters:
    values (list[float]): Numeric lengths for each horizontal bar.
    labels (list[str]): Labels for each bar shown on the y-axis. Length must match `values`.
    title (str): Plot title. Default is empty.
    xlabel (str): Label for the x-axis. Default is empty.
    save (bool): Whether to save the plot to disk. Default is False.
    savePath (str|Path|None): Backwards-compatible path to save the figure. When provided and
      `save` is False the function still saves to this location (legacy behavior).
    fileName (str|None): Alternative file path used when `save` is True.
    color (Any): Single color specification for all bars (default "tab:blue").
    colors (list[str]|None): Per-bar color list that overrides `color` when provided.
    alpha (float): Opacity applied to bars. Default is 0.85.
    dpi (int): DPI for saved figures. Default is 300.
    display (bool): Whether to call `plt.show` after drawing. Default is True.
    annotate (bool): Whether to annotate each bar with its numeric value. Default is False.
    annotateFormat (str): Format string used for annotations. Default is "{:.2f}".
    annotateFontSize (int|None): Font size for bar annotations. If None a sensible size is derived.
    fontSize (int): Base font size used for axis labels and ticks. Default is 10.
    figSize (tuple|None): Figure size in inches. If None a default is inferred from number of labels.
    returnFig (bool): Whether to return the created matplotlib Figure object. Default is False.

  Returns:
    matplotlib.figure.Figure or None: The created Figure when `returnFig` is True, otherwise None.

  Notes:
    - When saving, a PNG sibling file is written alongside other formats when possible.
    - Backwards compatibility: if `savePath` is provided without `save`, the function will still save
      to `savePath` (preserving legacy behavior used elsewhere in this module).

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotHorizontalBarChart
    PlotHorizontalBarChart([10, 5, 7], ["A","B","C"], title="Counts", save=True, fileName="counts.pdf")

  '''

  # Validate that the provided lists have matching length.
  if (len(values) != len(labels)):
    # Raise an informative exception when lengths mismatch.
    raise ValueError("Length of 'values' must match 'labels'.")

  # Return early when there are no labels to plot.
  if (len(labels) == 0):
    # Nothing to plot; return None to indicate no figure created.
    return None

  # Compute a default figure size when not provided.
  if (figSize is None):
    # Compute height based on number of labels for readability.
    figHeight = max(4.0, float(len(labels)) * 0.35)
    # Set the computed figure size tuple.
    figSize = (8.0, figHeight)

  # Create a matplotlib Figure and Axes for drawing.
  fig, ax = plt.subplots(figsize=figSize)

  # Decide bar colors preferring per-bar list when provided.
  barColors = (colors if (colors is not None) else color)

  # Build y positions for the horizontal bars.
  yPositions = range(len(labels))

  # Draw the horizontal bars on the Axes.
  ax.barh(yPositions, values, color=barColors, alpha=alpha)

  # Set y tick positions to align with bars.
  ax.set_yticks(yPositions)

  # Set y tick labels using provided labels.
  ax.set_yticklabels(labels, fontsize=fontSize)

  # Set the x-axis label text.
  ax.set_xlabel(xlabel, fontsize=fontSize)

  # Optionally set the plot title when provided.
  if (title and len(title) > 0):
    # Assign the title text to the Axes.
    ax.set_title(title, fontsize=fontSize)

  # Tighten layout to avoid clipping labels.
  fig.tight_layout()

  # Optionally annotate each bar with its numeric value.
  if (annotate):
    # Compute a sensible annotation font size when not provided.
    if (annotateFontSize is None):
      # Derive annotation font size from base font size.
      annotateFontSize = max(8, int(fontSize * 0.9))
    # Iterate over bars to place annotation texts.
    for i, v in enumerate(values):
      # Format the annotation text safely.
      try:
        label = annotateFormat.format(v)
      except Exception:
        label = str(v)
      # Place the annotation text adjacent to the bar value.
      ax.text(
        v, i, f" {label}", va="center", fontsize=annotateFontSize
      )

  # Optionally save the figure to disk when requested.
  if (save):
    # Initialize target path variable.
    targetPath: Optional[Path] = None
    # Prefer explicit savePath when provided.
    if (savePath is not None):
      # Convert savePath to a Path object.
      targetPath = Path(savePath)
    elif (fileName is not None):
      # Convert fileName to a Path object.
      targetPath = Path(fileName)

    # If a target path was determined, persist the figure.
    if (targetPath is not None):
      # Create parent directories if required.
      targetPath.parent.mkdir(parents=True, exist_ok=True)
      try:
        # Save the Figure to the requested path.
        fig.savefig(str(targetPath), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        # Print an error message if saving fails.
        print(f"Error saving horizontal bar chart: {e}")
      # Also save a PNG copy when the primary extension is not PNG.
      if (targetPath.suffix.lower().lstrip(".") != "png"):
        try:
          # Save a PNG sibling file.
          fig.savefig(str(targetPath.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
        except Exception:
          # Ignore errors when saving the PNG copy.
          pass

  # Legacy behavior: if savePath provided but save flag is False still persist for compatibility.
  if ((savePath is not None) and (not save) and (fileName is None)):
    try:
      # Convert the legacy savePath to a Path object.
      pathObj = Path(savePath)
      # Ensure parent directories exist.
      pathObj.parent.mkdir(parents=True, exist_ok=True)
      # Save the Figure to the legacy path.
      fig.savefig(str(pathObj), dpi=dpi, bbox_inches="tight")
      # Inform the user where the horizontal bar chart was saved.
      print(f"Horizontal bar chart saved to: {pathObj}")
    except Exception:
      # Ignore legacy save errors silently.
      pass

  # Optionally display the Figure on screen.
  if (display):
    # Show the Figure using matplotlib.
    plt.show()

  # Close the Figure to release memory.
  plt.close(fig)

  # Optionally return the Figure instance to the caller.
  if (returnFig):
    # Return the Figure object.
    return fig

  # Default return when nothing to return.
  return None


def PlotPieChart(
  values: list[float],
  labels: list[str],
  title: str = "",
  save: bool = False,
  savePath: Optional[Path | str] = None,
  fileName: Optional[str] = None,
  autopct: Optional[str] = "%1.1f%%",
  explode: Optional[list[float]] = None,
  colors: Optional[list[str]] = None,
  dpi: int = 300,
  display: bool = True,
  fontSize: int = 10,
  figSize: Optional[tuple[float, float]] = None,
  returnFig: bool = False,
) -> Optional[plt.Figure]:
  r'''
  Create a pie chart from categorical values and labels.

  This helper draws a pie chart and a right-side legend for readability. The chart
  accepts options for percentage annotations, slice explosion and custom colors.

  Parameters:
    values (list[float]): Numeric values for pie slices. Length must match `labels`.
    labels (list[str]): Labels for each slice.
    title (str): Plot title. Default is empty.
    save (bool): Whether to save the plot to disk. Default is False.
    savePath (str|Path|None): Backwards-compatible save path used when provided.
    fileName (str|None): Alternative file path used when `save` is True.
    autopct (str|None): Format string for slice percentage annotation (e.g. "%1.1f%%").
    explode (list[float]|None): Per-slice offset fractions for emphasizing slices.
    colors (list[str]|None): Per-slice colors.
    dpi (int): DPI for saved figures. Default is 300.
    display (bool): Whether to display the figure with `plt.show`. Default is True.
    fontSize (int): Font size used in the legend and title. Default is 10.
    figSize (tuple|None): Figure size in inches. Default is a square figure.
    returnFig (bool): Whether to return the created matplotlib Figure object. Default is False.

  Returns:
    matplotlib.figure.Figure or None: The created Figure when `returnFig` is True, otherwise None.

  Notes:
    - The function places labels in a legend to the right to keep the pie area uncluttered.
    - Backwards-compatible saving behavior is preserved (see `savePath` semantics).

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotPieChart
    PlotPieChart([30, 70], ["CatA", "CatB"], title="Distribution", save=True, fileName="dist.png")

  '''

  # Validate that the lengths of values and labels match.
  if (len(values) != len(labels)):
    # Raise an informative exception for mismatched lengths.
    raise ValueError("Length of 'values' must match 'labels'.")

  # Return early when there are no labels to plot.
  if (len(labels) == 0):
    # Nothing to plot; return None.
    return None

  # Determine a default figure size when not provided.
  if (figSize is None):
    # Use a square figure for pie charts.
    figSize = (6.0, 6.0)

  # Create a new Figure and Axes for the pie chart.
  fig, ax = plt.subplots(figsize=figSize)

  # Draw the pie chart wedges without labels (legend will show names).
  wedges_texts = ax.pie(
    values,
    labels=None,
    autopct=autopct,
    explode=explode,
    colors=colors,
    startangle=90,
  )

  # Ensure the pie is rendered as a circle.
  ax.axis("equal")

  # Add a legend with labels placed to the right for readability.
  ax.legend(wedges_texts[0], labels, title=None, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=fontSize)

  # Optionally set the title when provided.
  if (title and len(title) > 0):
    # Assign the title text to the Axes.
    ax.set_title(title, fontsize=fontSize)

  # Tighten layout to avoid clipping the legend.
  fig.tight_layout()

  # Persist the figure to disk when requested via save flag.
  if (save):
    # Initialize the target path variable.
    targetPath: Optional[Path] = None
    # Prefer explicit savePath when provided.
    if (savePath is not None):
      # Convert savePath to a Path object.
      targetPath = Path(savePath)
    elif (fileName is not None):
      # Convert fileName to a Path object.
      targetPath = Path(fileName)
    # Save the figure when a target path was determined.
    if (targetPath is not None):
      # Ensure parent directories exist.
      targetPath.parent.mkdir(parents=True, exist_ok=True)
      # Attempt to save the Figure to the requested path.
      try:
        fig.savefig(str(targetPath), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        # Print an error message when saving fails.
        print(f"Error saving pie chart: {e}")
      # Also write a PNG sibling file when the primary extension is not PNG.
      if (targetPath.suffix.lower().lstrip(".") != "png"):
        try:
          fig.savefig(str(targetPath.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
        except Exception:
          # Ignore PNG save errors silently.
          pass

  # Legacy behavior: save when savePath provided even if save flag is False.
  if ((savePath is not None) and (not save) and (fileName is None)):
    # Attempt to save to the legacy path for compatibility.
    try:
      pathObj = Path(savePath)
      pathObj.parent.mkdir(parents=True, exist_ok=True)
      fig.savefig(str(pathObj), dpi=dpi, bbox_inches="tight")
      print(f"Pie chart saved to: {pathObj}")
    except Exception:
      # Ignore legacy save errors silently.
      pass

  # Display the figure interactively when requested.
  if (display):
    # Show the matplotlib figure.
    plt.show()

  # Close the figure to release memory.
  plt.close(fig)

  # Optionally return the Figure when requested.
  if (returnFig):
    # Return the Figure instance to the caller.
    return fig

  # Default return when no figure is returned.
  return None


def PlotLineChart(
  x: Optional[list[float]],
  y: list[float],
  title: str = "",
  xlabel: str = "",
  ylabel: str = "",
  save: bool = False,
  savePath: Optional[Path | str] = None,
  fileName: Optional[str] = None,
  dpi: int = 300,
  display: bool = True,
  annotate: bool = False,
  annotateFormat: str = "{:.2f}",
  fontSize: int = 10,
  figSize: Optional[tuple[float, float]] = None,
  returnFig: bool = False,
) -> Optional[plt.Figure]:
  r'''
  Plot a simple line chart connecting (x, y) points.

  This helper supports optional annotation of points and standard saving/display
  options consistent with other plot helpers in this module.

  Parameters:
    x (list[float]|None): X coordinates for points. When None the indices of `y` are used.
    y (list[float]): Y coordinates for points.
    title (str): Plot title. Default is empty.
    xlabel (str): X-axis label. Default is empty.
    ylabel (str): Y-axis label. Default is empty.
    save (bool): Whether to save the plot to disk. Default is False.
    savePath (str|Path|None): Backwards-compatible save path used when provided.
    fileName (str|None): Alternative file path used when `save` is True.
    dpi (int): DPI for saved figures. Default is 300.
    display (bool): Whether to display the figure with `plt.show`. Default is True.
    annotate (bool): Whether to annotate each point with its value. Default is False.
    annotateFormat (str): Format string used for annotations. Default is "{:.2f}".
    fontSize (int): Font size used for labels and annotations. Default is 10.
    figSize (tuple|None): Figure size in inches.
    returnFig (bool): Whether to return the created matplotlib Figure object. Default is False.

  Returns:
    matplotlib.figure.Figure or None: The created Figure when `returnFig` is True, otherwise None.

  Notes:
    - When `x` is None the function uses sequential integer indices for the x-axis.
    - Backwards-compatible saving behavior is preserved.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotLineChart
    PlotLineChart(None, [1, 3, 2, 5], title="Signal", annotate=True)

  '''

  # Use index sequence for x when None is provided.
  if (x is None):
    # Create a range index matching the length of y.
    x = list(range(len(y)))

  # Validate that x and y lengths match.
  if (len(x) != len(y)):
    # Raise when the provided x and y lengths differ.
    raise ValueError("Length of \"x\" must match \"y\".")

  # Return early when there is no data to plot.
  if (len(y) == 0):
    # Nothing to plot; return None.
    return None

  # Determine default figure size when not given.
  if (figSize is None):
    # Use a standard wide figure for line plots.
    figSize = (8.0, 4.0)

  # Create the Figure and Axis for plotting.
  fig, ax = plt.subplots(figsize=figSize)

  # Plot the line with markers.
  ax.plot(x, y, marker="o")

  # Set x-axis label text.
  ax.set_xlabel(xlabel, fontsize=fontSize)

  # Set y-axis label text.
  ax.set_ylabel(ylabel, fontsize=fontSize)

  # Optionally set the title when provided.
  if (title and len(title) > 0):
    # Assign the title text to the Axes.
    ax.set_title(title, fontsize=fontSize)

  # Tighten layout to avoid clipping.
  fig.tight_layout()

  # Optionally annotate individual points with their values.
  if (annotate):
    # Iterate through points and add annotations.
    for xi, yi in zip(x, y):
      # Format the annotation text safely.
      try:
        txt = annotateFormat.format(yi)
      except Exception:
        txt = str(yi)
      # Place the annotation slightly above the point.
      ax.annotate(
        txt, (xi, yi), textcoords="offset points", xytext=(0, 5), ha="center",
        fontsize=max(8, int(fontSize * 0.9))
      )

  # Persist the figure to disk when requested.
  if (save):
    # Determine the target path object for saving.
    targetPath: Optional[Path] = None
    # Prefer explicit savePath when provided.
    if (savePath is not None):
      # Convert savePath to a Path object.
      targetPath = Path(savePath)
    elif (fileName is not None):
      # Convert fileName to a Path object.
      targetPath = Path(fileName)
    # Save the figure when a target path exists.
    if (targetPath is not None):
      # Ensure parent directories exist for the target path.
      targetPath.parent.mkdir(parents=True, exist_ok=True)
      # Attempt to write the figure to the requested path.
      try:
        fig.savefig(str(targetPath), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        # Print a helpful message on save failure.
        print(f"Error saving line chart: {e}")
      # Also attempt a PNG sibling when primary extension is not PNG.
      if (targetPath.suffix.lower().lstrip(".") != "png"):
        try:
          fig.savefig(str(targetPath.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
        except Exception:
          # Ignore PNG sibling save errors silently.
          pass

  # Legacy behavior: save when savePath provided even when save flag is False.
  if ((savePath is not None) and (not save) and (fileName is None)):
    # Attempt to persist to legacy savePath for compatibility.
    try:
      pathObj = Path(savePath)
      pathObj.parent.mkdir(parents=True, exist_ok=True)
      fig.savefig(str(pathObj), dpi=dpi, bbox_inches="tight")
      print(f"Line chart saved to: {pathObj}")
    except Exception:
      # Ignore legacy save errors silently.
      pass

  # Display the figure when requested.
  if (display):
    # Show the matplotlib figure.
    plt.show()

  # Close the figure to release memory.
  plt.close(fig)

  # Optionally return the created Figure object.
  if (returnFig):
    # Return the Figure instance.
    return fig

  # Default return when nothing to return.
  return None


def PlotHistogram(
  data: list[float],
  bins: int = 20,
  title: str = "",
  xlabel: str = "",
  ylabel: str = "Frequency",
  save: bool = False,
  savePath: Optional[Path | str] = None,
  fileName: Optional[str] = None,
  dpi: int = 300,
  display: bool = True,
  fontSize: int = 10,
  figSize: Optional[tuple[float, float]] = None,
  returnFig: bool = False,
) -> Optional[plt.Figure]:
  r'''
  Plot a histogram for 1D numeric data.

  This helper draws a histogram with configurable bin count and axis labels. It
  follows the same saving and display semantics used elsewhere in this module.

  Parameters:
    data (list[float]): 1D numeric sequence to bin and plot.
    bins (int): Number of histogram bins. Default is 20.
    title (str): Plot title. Default is empty.
    xlabel (str): X-axis label. Default is empty.
    ylabel (str): Y-axis label. Default is "Frequency".
    save (bool): Whether to save the plot to disk. Default is False.
    savePath (str|Path|None): Backwards-compatible save path used when provided.
    fileName (str|None): Alternative file path used when `save` is True.
    dpi (int): DPI for saved figures. Default is 300.
    display (bool): Whether to display the figure with `plt.show`. Default is True.
    fontSize (int): Font size used for axis labels. Default is 10.
    figSize (tuple|None): Figure size in inches. Default is a standard wide figure.
    returnFig (bool): Whether to return the created matplotlib Figure object. Default is False.

  Returns:
    matplotlib.figure.Figure or None: The created Figure when `returnFig` is True, otherwise None.

  Notes:
    - Backwards-compatible saving behavior is preserved.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotHistogram
    PlotHistogram([0.1,0.2,0.2,0.3], bins=10, title="Values")

  '''

  # Return early when data is None or empty.
  if (data is None or len(data) == 0):
    # Nothing to plot; return None.
    return None

  # Compute a default figure size when not provided.
  if (figSize is None):
    # Use a standard wide figure for histograms.
    figSize = (8.0, 4.0)

  # Create Figure and Axis for the histogram.
  fig, ax = plt.subplots(figsize=figSize)

  # Draw the histogram bars on the Axis.
  ax.hist(data, bins=bins, color="tab:blue", alpha=0.85)

  # Set x-axis label text.
  ax.set_xlabel(xlabel, fontsize=fontSize)

  # Set y-axis label text.
  ax.set_ylabel(ylabel, fontsize=fontSize)

  # Optionally set the title when provided.
  if (title and len(title) > 0):
    # Assign the title text to the Axes.
    ax.set_title(title, fontsize=fontSize)

  # Tighten layout to avoid clipping.
  fig.tight_layout()

  # Persist the figure when requested.
  if (save):
    # Determine the target path object for saving.
    targetPath: Optional[Path] = None
    # Prefer explicit savePath when provided.
    if (savePath is not None):
      # Convert savePath to a Path object.
      targetPath = Path(savePath)
    elif (fileName is not None):
      # Convert fileName to a Path object.
      targetPath = Path(fileName)
    # Save the figure when a target path exists.
    if (targetPath is not None):
      # Ensure parent directories exist for the target path.
      targetPath.parent.mkdir(parents=True, exist_ok=True)
      # Attempt to write the figure to the requested path.
      try:
        fig.savefig(str(targetPath), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        # Print a helpful message on save failure.
        print(f"Error saving histogram: {e}")
      # Also attempt a PNG sibling when primary extension is not PNG.
      if (targetPath.suffix.lower().lstrip(".") != "png"):
        try:
          fig.savefig(str(targetPath.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
        except Exception:
          # Ignore PNG sibling save errors silently.
          pass

  # Legacy behavior: save when savePath provided even if save flag is False.
  if ((savePath is not None) and (not save) and (fileName is None)):
    # Attempt to persist to legacy savePath for compatibility.
    try:
      pathObj = Path(savePath)
      pathObj.parent.mkdir(parents=True, exist_ok=True)
      fig.savefig(str(pathObj), dpi=dpi, bbox_inches="tight")
      print(f"Histogram saved to: {pathObj}")
    except Exception:
      # Ignore legacy save errors silently.
      pass

  # Display the figure when requested.
  if (display):
    # Show the matplotlib figure.
    plt.show()

  # Close the figure to release memory.
  plt.close(fig)

  # Optionally return the created Figure object.
  if (returnFig):
    # Return the Figure instance.
    return fig

  # Default return when nothing to return.
  return None


def GenerateGenericBubblePlot(
  data: pd.DataFrame,
  xColumn: str,
  yColumn: str,
  sizeColumn: str,
  colorColumn: str,
  outputPath: Optional[Path | str],
  figureSize: Tuple[int, int] = (12, 12),
  dpiValue: int = 300,
  title: str = "Bubble Plot",
  xlabel: str = "X Axis",
  ylabel: str = "Y Axis",
  performanceZones: bool = True,
  concentrationPeak: bool = True,
) -> bool:
  r'''
  Generate a generic bubble plot from structured data.

  Parameters:
    data (pd.DataFrame): Input data with required columns.
    xColumn (str): Column name for x-axis values.
    yColumn (str): Column name for y-axis categories (will be indexed).
    sizeColumn (str): Column name for bubble size (numeric).
    colorColumn (str): Column name for categorical coloring.
    outputPath (str|Path|None): Path to save the output plot (PNG and PDF).
    figureSize (tuple): Figure dimensions (width, height).
    dpiValue (int): DPI for saved figures.
    title (str): Plot title.
    xlabel (str): X-axis label.
    ylabel (str): Y-axis label.
    performanceZones (bool): Whether to shade low/medium/high performance zones.
    concentrationPeak (bool): Whether to highlight the densest region in x-values.

  Returns:
    bool: True if plot was saved successfully, False otherwise.

  Examples
  --------
  .. code-block:: python

    import pandas as pd
    from HMB.PlotsHelper import GenerateGenericBubblePlot

    # Generate a generic bubble plot from structured data.
    result = GenerateGenericBubblePlot(
      data=pd.DataFrame({"colA": [1, 2], "colB": [3.0, 4.0]}),
      xColumn="example",
      yColumn="example",
      sizeColumn="example",
      colorColumn="example",
      outputPath="path/to/input",
    )
    print(result)

  '''

  # Validate required columns.
  required = {xColumn, yColumn, sizeColumn, colorColumn}
  if not required.issubset(data.columns):
    missing = required - set(data.columns)
    print(f"ERROR: Missing columns in data: {missing}")
    return False

  # Prepare categorical y-axis.
  uniqueY = sorted(data[yColumn].unique())
  yIndexMap = {label: idx for idx, label in enumerate(uniqueY)}
  data["_y_index"] = data[yColumn].map(yIndexMap)

  # Prepare colors.
  uniqueColors = sorted(data[colorColumn].unique())
  colors = plt.cm.tab20(np.linspace(0, 1, len(uniqueColors)))
  colorMap = dict(zip(uniqueColors, colors))

  # Create plot.
  fig, ax = plt.subplots(figsize=figureSize)

  # Plot bubbles.
  for _, row in data.iterrows():
    x = float(row[xColumn])
    y = row["_y_index"]
    s = float(row[sizeColumn])
    c = colorMap[row[colorColumn]]
    ax.scatter(x, y, s=s, c=[c], alpha=0.7, edgecolors="black", linewidth=2)

  # Horizontal dividers between y-categories.
  for i in range(1, len(uniqueY)):
    ax.axhline(y=i - 0.5, color="gray", linestyle="-", linewidth=0.8, alpha=0.4)

  # Performance zones (shaded vertical bands).
  if performanceZones:
    xMin, xMax = data[xColumn].min(), data[xColumn].max()
    xRange = xMax - xMin
    lowThresh = xMin + xRange * 0.33
    highThresh = xMin + xRange * 0.66
    ax.axvspan(xMin, lowThresh, alpha=0.03, color="red", label="Low Performance Zone")
    ax.axvspan(lowThresh, highThresh, alpha=0.03, color="yellow", label="Medium Performance Zone")
    ax.axvspan(highThresh, xMax, alpha=0.03, color="green", label="High Performance Zone")

  # Concentration peak (densest bin).
  if (concentrationPeak):
    xVals = data[xColumn].values
    bins = np.linspace(xVals.min(), xVals.max(), 4)
    counts, _ = np.histogram(xVals, bins=bins)
    peak_idx = np.argmax(counts)
    ax.axvspan(
      bins[peak_idx], bins[peak_idx + 1],
      alpha=0.15, facecolor="gold", edgecolor="orange", linestyle="--",
      label="Concentration Peak"
    )

  # Axes formatting.
  ax.set_yticks(range(len(uniqueY)))
  ax.set_yticklabels(uniqueY, fontsize=12, fontweight="bold")
  ax.set_xlabel(xlabel, fontsize=14, fontweight="bold")
  ax.set_ylabel(ylabel, fontsize=14, fontweight="bold")
  ax.set_title(title, fontsize=16, fontweight="bold")
  ax.grid(True, alpha=0.3, linestyle="--", axis="x")

  # Legend.
  legendElements = [
    Patch(facecolor=colorMap[cat], edgecolor="black", label=cat)
    for cat in uniqueColors
  ]
  if performanceZones:
    legendElements.extend([
      Patch(facecolor="red", alpha=0.2, edgecolor="none", label="Low Performance Zone"),
      Patch(facecolor="yellow", alpha=0.2, edgecolor="none", label="Medium Performance Zone"),
      Patch(facecolor="green", alpha=0.2, edgecolor="none", label="High Performance Zone"),
    ])
  if concentrationPeak:
    legendElements.append(
      Patch(facecolor="gold", alpha=0.5, edgecolor="orange", linestyle="--", label="Concentration Peak")
    )

  ax.legend(
    handles=legendElements,
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    fontsize=10,
    title="Legend",
    title_fontsize=12,
    frameon=True,
    fancybox=True
  )

  plt.tight_layout()

  # Save outputs.
  outputPath = Path(outputPath)
  outputPath.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(outputPath, dpi=dpiValue, bbox_inches="tight")
  fig.savefig(outputPath.with_suffix(".pdf"), dpi=dpiValue, bbox_inches="tight")
  plt.close(fig)

  print(f"\nBubble plot saved to: {outputPath}")
  return True


def PlotApproachesComplexityComparison(
  approaches,
  flopsValues,
  paramsValues,
  outDir,
  baseFlops=None,
  baseParams=None,
  dpi=300,
  deviceName="CUDA",
):
  r'''
  Plot a complexity comparison chart for different approaches.
  This function creates a dual-axis line chart comparing FLOPs and Parameters for various approaches. It
  annotates each point with values and percentage deltas from a base approach when provided. The plot is
  saved to the specified output directory with a filename that includes the device type for clarity.

  Parameters:
    approaches (list[str]): List of approach names to compare.
    flopsValues (list[float]): Corresponding FLOPs values (in GigaFLOPs) for each approach.
    paramsValues (list[float]): Corresponding Parameters values (in Millions) for each approach.
    outDir (str|Path): Directory where the plot will be saved.
    baseFlops (float|None): Optional base FLOPs value for calculating percentage deltas. If None, deltas are not calculated.
    baseParams (float|None): Optional base Parameters value for calculating percentage deltas. If None, deltas are not calculated.
    dpi (int): DPI for the saved plot image.
    deviceName (str): Human-readable name for the device type to include in the title (default is "CUDA").


  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotApproachesComplexityComparison

    # Plot a complexity comparison chart for different approaches.
    PlotApproachesComplexityComparison(
      approaches=[1, 2, 3],
      flopsValues=[1, 2, 3],
      paramsValues=[1, 2, 3],
      outDir="output",
    )

  '''

  import os
  import numpy as np
  import matplotlib.pyplot as plt

  # Create x-axis indices for plotting based on the number of approaches.
  x = np.arange(len(approaches))
  # Create the figure and the primary axis object.
  fig, ax1 = plt.subplots(figsize=(12, 6))
  # Define the color for the FLOPs plot.
  color1 = "tab:blue"
  # Set the label for the x-axis.
  ax1.set_xlabel("Approach")
  # Set the label for the left y-axis with the specified color.
  ax1.set_ylabel("FLOPs (G)", color=color1)
  # Plot the FLOPs values on the left axis with lines and markers.
  ax1.plot(x, flopsValues, color=color1, marker="o", linestyle="-", label="FLOPs (G)")
  # Scatter the FLOPs values on the left axis for emphasis.
  ax1.scatter(x, flopsValues, color=color1)
  # Configure the tick parameters for the left y-axis to match the color.
  ax1.tick_params(axis="y", labelcolor=color1)
  # Set the x-axis ticks to the generated indices.
  ax1.set_xticks(x)
  # Set the x-axis tick labels to the approach names with rotation.
  ax1.set_xticklabels(approaches, rotation=45, ha="right")
  # Create a twin axis sharing the x-axis for the parameters plot.
  ax2 = ax1.twinx()
  # Define the color for the Parameters plot.
  color2 = "tab:red"
  # Set the label for the right y-axis with the specified color.
  ax2.set_ylabel("Parameters (M)", color=color2)
  # Plot the Parameters values on the right axis with lines and markers.
  ax2.plot(x, paramsValues, color=color2, marker="s", linestyle="--", label="Params (M)")
  # Scatter the Parameters values on the right axis for emphasis.
  ax2.scatter(x, paramsValues, color=color2)
  # Configure the tick parameters for the right y-axis to match the color.
  ax2.tick_params(axis="y", labelcolor=color2)
  # Iterate through the range of values to annotate each point.
  for i in range(len(flopsValues)):
    # Check if the FLOPs value is not NaN before annotating.
    if (not np.isnan(flopsValues[i])):
      # Check if a base FLOPs value is provided and non-zero for delta calculation.
      if (baseFlops is not None and baseFlops != 0):
        # Calculate the percentage delta from the base FLOPs.
        delta = (flopsValues[i] - baseFlops) / baseFlops * 100.0
        # Determine the sign string for the delta annotation.
        sign = "+" if (delta >= 0) else ""
        # Format the annotation string with value and delta percentage.
        ann = f"{flopsValues[i]:.2f}\n({sign}{delta:.1f}%)"
        # Otherwise use only the FLOPs value for the annotation.
      else:
        # Format the annotation string with only the value.
        ann = f"{flopsValues[i]:.2f}"
      # Annotate the FLOPs point above the marker on the first axis.
      ax1.annotate(ann, (x[i], flopsValues[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    # Check if the Parameters value is not NaN before annotating.
    if (not np.isnan(paramsValues[i])):
      # Check if a base Parameters value is provided and non-zero for delta calculation.
      if (baseParams is not None and baseParams != 0):
        # Calculate the percentage delta from the base Parameters.
        delta2 = (paramsValues[i] - baseParams) / baseParams * 100.0
        # Determine the sign string for the delta annotation.
        sign2 = "+" if (delta2 >= 0) else ""
        # Format the annotation string with value and delta percentage.
        ann2 = f"{paramsValues[i]:.1f}\n({sign2}{delta2:.1f}%)"
        # Otherwise use only the Parameters value for the annotation.
      else:
        # Format the annotation string with only the value.
        ann2 = f"{paramsValues[i]:.1f}"
      # Annotate the Parameters point below the marker on the second axis.
      ax2.annotate(
        ann2, (x[i], paramsValues[i]),
        textcoords="offset points",
        xytext=(0, -18),
        ha="center",
        fontsize=8,
        color=color2
      )

  # Format the title string with generic device details.
  titleDevice = f"Complexity Comparison - Device: {deviceName}"
  # Set the title of the plot using the generated device string.
  plt.title(titleDevice)
  # Adjust the layout of the figure to prevent label overlap.
  fig.tight_layout()
  # Create the output directory if it does not already exist.
  os.makedirs(outDir, exist_ok=True)
  # Save the figure as a PDF file in the output directory.
  plt.savefig(os.path.join(outDir, "ComplexityComparison.pdf"), dpi=dpi)
  # Save the figure as a PNG file in the output directory.
  plt.savefig(os.path.join(outDir, "ComplexityComparison.png"), dpi=dpi)
  # Close the figure to free up memory.
  plt.close()


def PlotClassDistribution(
  labelsArray,  # Array-like of class labels to plot the distribution for.
  outPath: Path,  # Path to save the resulting plot.
  title: str = None,  # Optional title for the plot.
  maxVertical: int = 15,  # Threshold for switching between vertical and horizontal bar layouts.
  exportPng: bool = True,  # Whether to also export a PNG alongside the PDF.
  colormap: str = "viridis",  # Matplotlib colormap name to use for bars/line.
  fontSize: str = "small",  # Font size for tick labels and annotations.
  orientation: str = "auto",  # "auto", "vertical", or "horizontal" to override layout.
  dpi: int = 300,  # Dots-per-inch for raster outputs (PNG) and fallback for PDF.
  figureSize: tuple = None,  # Optional figure size override as (width, height).
  paretoThreshold: float = 80.0,  # Percent threshold to mark on cumulative curve (e.g., 80.0).
  save: bool = True,  # Whether to save the generated figure to outPath. Default True for backward compatibility.
  display: bool = False,  # Whether to display the figure using plt.show(). Default False to avoid blocking scripts.
):
  r'''
  Plot the distribution of class labels as a bar chart with cumulative percentage overlay.

  This function computes the frequency of each unique class label, sorts them in descending order,
  and visualizes the distribution as a bar chart. It also overlays a line plot showing the cumulative percentage
  of samples covered by the classes. A marker and annotation indicate where the cumulative percentage crosses a
  specified Pareto threshold (e.g., 80%), highlighting the number of classes that contribute to that coverage.
  The plot can be oriented vertically or horizontally based on the number of classes or an explicit override.
  The resulting figure is saved to the specified path in PDF format, with an optional PNG export for raster use cases.

  Parameters:
    labelsArray (array-like): Sequence of class labels to analyze and plot.
    outPath (Path): Path to save the resulting plot (PDF and optionally PNG).
    title (str, optional): Title for the plot. Default is None (no title).
    maxVertical (int, optional): Maximum number of classes to use vertical bars before switching to horizontal. Default is 15.
    exportPng (bool, optional): Whether to also export a PNG version of the plot. Default is True.
    colormap (str, optional): Matplotlib colormap name to use for the bars and line. Default is "viridis".
    fontSize (str or int, optional): Font size for tick labels and annotations. Default is "small".
    orientation (str, optional): "auto", "vertical", or "horizontal" to control bar orientation. Default is "auto".
    dpi (int, optional): Dots-per-inch for raster outputs (PNG) and fallback for PDF. Default is 300.
    figureSize (tuple, optional): Optional figure size override as (width, height) in inches. Default is None (automatic sizing).
    paretoThreshold (float, optional): Percent threshold to mark on cumulative curve (e.g., 80.0). Default is 80.0.
    save (bool, optional): Whether to save the generated figure to outPath. Default is True for backward compatibility.
    display (bool, optional): Whether to display the figure using plt.show. Default is False to avoid blocking scripts.


  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotClassDistribution

    # Plot the distribution of class labels as a bar chart with cumulative percentage overlay.
    PlotClassDistribution(
      labelsArray=[1, 2, 3],
      outPath="path/to/input",
    )

  '''

  # Convert the provided labels into a NumPy array.
  labelsArray = np.array(labelsArray)

  # Compute unique class names and their corresponding counts.
  classNames, classCounts = np.unique(labelsArray, return_counts=True)

  # Sort classes by descending count to highlight the largest classes first.
  order = np.argsort(-classCounts)
  classNames = classNames[order]
  classCounts = classCounts[order]

  # Compute the total number of samples for percentage calculations.
  totalSamples = int(classCounts.sum())

  # Compute the percentage of each class relative to the total.
  percentages = (classCounts / totalSamples) * 100.0

  # Determine final orientation based on the override and threshold.
  finalOrientation = orientation
  if (orientation == "auto"):
    finalOrientation = ("vertical" if (len(classNames) <= maxVertical) else "horizontal")

  # Prepare a colormap and derive colors for each class using a continuous sampling.
  # so colors do not repeat even for many classes.
  cmap = plt.get_cmap(colormap)
  colors = cmap(np.linspace(0, 1, len(classNames)))

  # Prepare readable label strings and perform word-wrapping for very long names.
  rawLabels = [str(c) for c in classNames]
  maxLabelLen = max((len(s) for s in rawLabels), default=0)
  # Choose wrap width based on the longest label; wrap when labels exceed 20 characters.
  wrapWidth = (20 if (maxLabelLen > 20) else None)
  if (wrapWidth):
    import textwrap
    displayLabels = ["\n".join(textwrap.wrap(s, width=wrapWidth)) for s in rawLabels]
  else:
    displayLabels = rawLabels

  # Determine the effective figure size early so it can be applied when the figure is created.
  if (figureSize is not None):
    effectiveFigSize = figureSize
  else:
    effectiveFigSize = (10, 6) if (finalOrientation == "vertical") else (10, max(6, len(classNames) * 0.3))

  # Create plots for vertical orientation.
  if (finalOrientation == "vertical"):
    # Create the main figure and axis for the vertical bar chart.
    fig, ax = plt.subplots(figsize=effectiveFigSize)
    # Create x positions for the bars.
    xPos = np.arange(len(classNames))
    # Draw the vertical bars for class counts.
    bars = ax.bar(xPos, classCounts, color=colors, edgecolor="black", linewidth=0.3)
    # Configure the x-axis tick locations and labels.
    ax.set_xticks(xPos)
    ax.set_xticklabels(displayLabels, rotation=45, ha="right", fontsize=fontSize)
    # Label the y-axis with counts.
    ax.set_ylabel("Count")
    # Annotate each bar with the absolute count and percentage.
    for i, bar in enumerate(bars):
      # Get the height of the bar to position the annotation.
      height = classCounts[i]
      # Build the label text showing count and percent with one decimal place.
      labelText = f"{height}\n({percentages[i]:.1f}%)"
      # Place the annotation above the bar.
      ax.annotate(
        labelText, xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=fontSize
      )
    # Add a secondary y-axis to show cumulative percentage plotted against the same x-axis positions.
    ax2 = ax.twinx()
    # Compute cumulative percentages for the overlay.
    cumulative = np.cumsum(percentages)
    # Plot the cumulative percentage line with markers on the secondary axis.
    ax2.plot(xPos, cumulative, color="black", marker="o", linestyle="--", linewidth=1)
    # Mark and annotate the Pareto threshold crossing (e.g., 80%).
    try:
      # Find the first index where cumulative percentage meets or exceeds the threshold.
      crossing = np.where(cumulative >= paretoThreshold)[0]
      if (len(crossing) > 0):
        idx = int(crossing[0])
        # Draw a marker at the crossing point on the cumulative curve.
        ax2.scatter([xPos[idx]], [cumulative[idx]], color="red", zorder=5)
        # Annotate the crossing point with number of classes and class name.
        annText = f"{paretoThreshold:.0f}% at {idx + 1} classes:\n{rawLabels[idx]} ({cumulative[idx]:.1f}%)"
        ax2.annotate(annText, xy=(xPos[idx], cumulative[idx]), xytext=(10, -30),
                     textcoords="offset points", fontsize="x-small", color="red",
                     arrowprops=dict(arrowstyle="->", color="red", lw=0.5))
    except Exception:
      # Ignore Pareto annotation failures to keep plotting robust.
      pass
    # Label the secondary axis and limit it to 0-100%.
    ax2.set_ylabel("Cumulative %")
    ax2.set_ylim(0, 100)
    # Add grid lines for readability on the primary axis.
    ax.grid(axis="y", linestyle=":", alpha=0.3)
    # If a title was provided, use it and append the total sample count.
    if (title):
      ax.set_title(f"{title} (Total: {totalSamples})")

    # Create plots for horizontal orientation.
  else:
    # Create the main figure and axis for the horizontal bar chart.
    fig, ax = plt.subplots(figsize=effectiveFigSize)
    # Create y positions for the horizontal bars.
    yPos = np.arange(len(classNames))
    # Draw the horizontal bars for class counts.
    bars = ax.barh(yPos, classCounts, color=colors, edgecolor="black", linewidth=0.3)
    # Configure the y-axis tick locations and labels.
    ax.set_yticks(yPos)
    ax.set_yticklabels(displayLabels, fontsize=fontSize)
    # Label the x-axis with counts for horizontal layout.
    ax.set_xlabel("Count")
    # Annotate each horizontal bar with the absolute count and percentage placed at the bar end.
    for i, bar in enumerate(bars):
      # Get the width of the bar to position the annotation.
      width = classCounts[i]
      # Build the label text showing count and percent with one decimal place.
      labelText = f"{width} ({percentages[i]:.1f}%)"
      # Place the annotation at the end of the bar.
      ax.annotate(
        labelText, xy=(width, bar.get_y() + bar.get_height() / 2),
        xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=fontSize
      )
    # Add a secondary x-axis to show cumulative percentage plotted against the same y positions.
    ax2 = ax.twiny()
    # Compute cumulative percentages for the overlay.
    cumulative = np.cumsum(percentages)
    # Plot the cumulative percentage line with markers on the secondary axis.
    ax2.plot(cumulative, yPos, color="black", marker="o", linestyle="--", linewidth=1)
    # Mark and annotate the Pareto threshold crossing (e.g., 80%) for horizontal layout.
    try:
      # Find the first index where cumulative percentage meets or exceeds the threshold.
      crossing = np.where(cumulative >= paretoThreshold)[0]
      if (len(crossing) > 0):
        idx = int(crossing[0])
        # Draw a marker at the crossing point on the cumulative curve.
        ax2.scatter([cumulative[idx]], [yPos[idx]], color="red", zorder=5)
        # Annotate the crossing point with number of classes and class name.
        clsOrClasses = "class" if (idx == 0) else "classes"
        annText = f"{paretoThreshold:.0f}% at {idx + 1} {clsOrClasses}: {rawLabels[idx]} ({cumulative[idx]:.1f}%)"
        ax2.annotate(
          annText, xy=(cumulative[idx], yPos[idx]), xytext=(5, 5),
          textcoords="offset points", fontsize="x-small", color="red",
          arrowprops=dict(arrowstyle="->", color="red", lw=0.5)
        )
    except Exception:
      # Ignore Pareto annotation failures to keep plotting robust.
      pass
    # Label the secondary axis and limit it to 0-100%.
    ax2.set_xlabel("Cumulative %")
    ax2.set_xlim(0, 100)
    # Invert y-axis so the largest class appears at the top.
    ax.invert_yaxis()

  # Tighten layout so labels and annotations do not overlap.
  plt.tight_layout()
  # Adjust subplot margins automatically when labels are long to avoid clipping.
  try:
    if (wrapWidth):
      # Increase bottom margin for vertical orientation when long x-tick labels exist.
      if (finalOrientation == "vertical"):
        plt.subplots_adjust(bottom=0.30)
      else:
        # Increase left margin for horizontal orientation when long y-tick labels exist.
        plt.subplots_adjust(left=0.40)
  except Exception:
    # Ignore subplot adjustment failures and proceed to save.
    pass
  # Optionally save the figure to disk.
  if (save):
    # Ensure the output directory exists before saving.
    outPath.parent.mkdir(parents=True, exist_ok=True)
    # Save the figure as a PDF to the specified path using the requested dpi.
    try:
      fig.savefig(str(outPath), format="pdf", dpi=dpi, bbox_inches="tight")
    except Exception:
      # Attempt to save without specifying dpi for vector formats if the above fails.
      fig.savefig(str(outPath), format="pdf")

    # Optionally export a PNG alongside the PDF using the specified dpi.
    if (exportPng):
      pngPath = outPath.with_suffix(".png")
      fig.savefig(str(pngPath), format="png", dpi=dpi, bbox_inches="tight")

  # Optionally display the figure to the user.
  if (display):
    try:
      plt.show()
    except Exception:
      # Non-interactive environments may not support plt.show; ignore.
      pass

  # Close the figure to free memory.
  plt.close(fig)


def SaveMatplotlibFigure(
  path,
  fig=None,
  dpi=720,
  show=False,
  exportPdf=True,
  exportPng=True,
  otherExtensions=None,
):
  r'''
  Save a matplotlib figure to disk in both PDF and PNG formats with tight layout.

  This helper function attempts to save the provided figure (or the current figure if none is provided) to disk
  using a base path. It saves in PDF format for vector quality and PNG format for raster use cases, applying tight
  layout to ensure all elements are visible. The function also ensures that the target directory exists before saving.
  Optionally, it can display the figure after saving.

  Parameters:
    path (str|Path): The base file path to save the figure. The function will derive PDF and PNG paths from this base.
    fig (matplotlib.figure.Figure, optional): The figure to save. If None, the current active figure will be
      used. Default is None.
    dpi (int, optional): Dots-per-inch for the saved figures. Default is 720 for high-quality output.
    show (bool, optional): Whether to display the figure after saving. Default is False.
    exportPdf (bool, optional): Whether to save the figure in PDF format. Default is True.
    exportPng (bool, optional): Whether to save the figure in PNG format. Default is True.
    otherExtensions (list[str], optional): Additional file extensions to save (e.g., ["svg", "eps"]). Default is None.

  Notes:
    - The function will attempt to save in PDF format first, and if that fails (e.g., due to issues with the
        figure content), it will still attempt to save a PNG version.
    - The target directory will be created if it does not exist, ensuring that the save operation does not
        fail due to missing directories.
    - Tight layout is applied to the figure before saving to prevent clipping of labels and other elements,
        but it will avoid calling `tight_layout` if the figure was created with `constrained_layout` to prevent
        layout warnings.


  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import SaveMatplotlibFigure

    # Save a matplotlib figure to disk in both PDF and PNG formats with tight layout.
    SaveMatplotlibFigure(path="path/to/input")

  '''

  import os

  if (fig is None):
    fig = plt.gcf()
  # Ensure directory exists.
  d = os.path.dirname(path)
  if (d and (not os.path.exists(d))):
    os.makedirs(d, exist_ok=True)

  # Check if the path already has an extension; if not, default to .pdf for the main save.
  # If it has an extension, use it as the primary save format and derive the PDF path from it.
  # If it has not an extension, this means the user likely intended to specify a base path without extension,
  # so we will save both PDF and PNG using that base.
  pathObj = Path(path)
  if (pathObj.suffix == ""):
    # No extension provided; derive PDF and PNG paths from the base.
    pdfPath = pathObj.with_suffix(".pdf")
    pngPath = pathObj.with_suffix(".png")
  elif (pathObj.suffix.lower() == ".pdf"):
    # PDF extension provided; use it as the primary save path and derive PNG from it.
    pdfPath = pathObj
    pngPath = pathObj.with_suffix(".png")
  elif (pathObj.suffix.lower() == ".png"):
    # PNG extension provided; use it as the primary save path and derive PDF from it.
    pngPath = pathObj
    pdfPath = pathObj.with_suffix(".pdf")
  else:
    # Other extension provided; use it as the primary save path and derive PDF and PNG from it.
    pdfPath = pathObj.with_suffix(".pdf")
    pngPath = pathObj.with_suffix(".png")

  # If the figure was created with constrained_layout=True, calling tight_layout.
  # will change the layout and emit a UserWarning. Avoid calling tight_layout.
  # in that case to prevent repeated "layout has changed to tight" warnings.
  constrained = False
  try:
    constrained = bool(getattr(fig, "get_constrained_layout", lambda: False)())
  except Exception:
    constrained = getattr(fig, "constrained_layout", False)

  # Apply tight_layout while suppressing known UserWarnings about incompatible axes.
  # (for example 3D axes, inset axes, or certain colorbar setups). Use a warnings.
  # filter around the call so the save path is not noisy for users.
  if (not constrained):
    import warnings
    try:
      with warnings.catch_warnings():
        warnings.filterwarnings(
          "ignore",
          message="This figure includes Axes that are not compatible with tight_layout",
        )
        fig.tight_layout()
    except Exception:
      # If tight_layout fails for any reason, continue and attempt saving the figure.
      # without tight adjustments to avoid aborting the save routine.
      pass

  if (exportPdf):
    try:
      fig.savefig(str(pdfPath), format="pdf", dpi=dpi, bbox_inches="tight")
    except Exception:
      # Fallback to png only.
      pass

  if (exportPng):
    fig.savefig(str(pngPath), format="png", dpi=dpi, bbox_inches="tight")

  if (otherExtensions):
    for ext in otherExtensions:
      try:
        fig.savefig(str(pathObj.with_suffix(f".{ext}")), format=ext, dpi=dpi, bbox_inches="tight")
      except Exception:
        # Ignore failures for additional formats to ensure primary saves succeed.
        pass

  if (show):
    plt.show()
  plt.close(fig)


def GenerateDistributionCountFigure(
  countDictionary,
  classList,
  outputDirectory,
  splitList=None,
  dpi=720,
  fileName="Figure",
  xLabel="Dataset Split",
  yLabel="Number of Images",
  title="Class Distribution Counts",
):
  r'''
  Generate a bar chart figure showing the distribution of class counts across different dataset splits.

  Parameters:
    countDictionary (dict): A dictionary mapping keys of the form "SplitClass" to integer counts, e.g., {"TrainCat": 100, "TestDog": 50}.
    classList (list): A list of class names to include in the plot, e.g., ["Cat", "Dog", "Bird"].
    outputDirectory (str|Path): The directory where the output figure files will be saved.
    splitList (list, optional): A list of dataset split names to include in the plot, e.g., ["Train", "Test", "Val"]. If None, defaults to ["Train", "Test", "Val"].
    dpi (int, optional): Dots-per-inch for the saved figure. Default is 720 for high-quality output.
    fileName (str, optional): Base name for the output figure files (without extension). Default is "Figure".
    xLabel (str, optional): Label for the x-axis. Default is "Dataset Split".
    yLabel (str, optional): Label for the y-axis. Default is "Number of Images".
    title (str, optional): Title for the figure. Default is "Class Distribution Counts".

  Notes:
    - The function will create a grouped bar chart where each group corresponds to a dataset split,
      and each bar within a group corresponds to a class. The height of each bar represents the count of images for that class in that split.
    - The function saves the figure in both PDF and PNG formats in the specified output directory.


  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import GenerateDistributionCountFigure

    # Generate a bar chart figure showing the distribution of class counts across different dataset sp...
    GenerateDistributionCountFigure(
      countDictionary={"key": "value"},
      classList=[1, 2, 3],
      outputDirectory="example",
    )

  '''

  # Update the matplotlib settings for publication quality.
  UpdateMatplotlibSettings()
  # Set the default split list if not provided.
  if (splitList is None):
    # Define the default split list.
    splitList = ["Train", "Test", "Val"]
  # Calculate the number of splits.
  numSplits = len(splitList)
  # Calculate the number of classes.
  numClasses = len(classList)
  # Initialize the figure and axis with a specific size.
  figure, axis = plt.subplots(figsize=(8, 6))
  # Define the width of each bar dynamically based on the number of classes.
  barWidth = 0.8 / numClasses if (numClasses > 0) else 0.8
  # Define the x locations for the groups.
  xLocations = np.arange(numSplits)
  # Generate a list of distinct colors for the classes.
  colorMap = plt.get_cmap("tab10") if (numClasses <= 10) else plt.get_cmap("tab20")
  # Extract the colors from the color map.
  colors = [colorMap(i) for i in range(numClasses)]
  # Iterate over each class to create grouped bars.
  for clsIndex, cls in enumerate(classList):
    # Calculate the x-axis offset for the current class.
    offset = (clsIndex - numClasses / 2 + 0.5) * barWidth
    # Extract the counts for the current class across all splits.
    currentCounts = [countDictionary.get(f"{split.capitalize()}{cls}", 0) for split in splitList]
    # Create the bars for the current class.
    barContainer = axis.bar(
      xLocations + offset,
      currentCounts,
      barWidth,
      label=cls,
      color=colors[clsIndex],
      alpha=0.9,
      edgecolor="black",
      linewidth=0.5
    )
    # Iterate over each bar in the container to annotate it.
    for bar in barContainer:
      # Get the height of the current bar.
      height = bar.get_height()
      # Annotate the bar with its value.
      axis.annotate(
        f"{int(height)}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10
      )
  # Set the x-axis ticks.
  axis.set_xticks(xLocations)
  # Set the x-axis tick labels.
  axis.set_xticklabels(splitList)
  # Set the x-axis label.
  axis.set_xlabel(xLabel)
  # Set the y-axis label.
  axis.set_ylabel(yLabel)
  # Set the title of the plot.
  axis.set_title(title)
  # Add a legend to the plot.
  axis.legend(frameon=False)
  # Remove the top spine of the plot.
  axis.spines["top"].set_visible(False)
  # Remove the right spine of the plot.
  axis.spines["right"].set_visible(False)
  # Enable the y-axis grid for better readability.
  axis.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
  # Set the grid to be below the bars.
  axis.set_axisbelow(True)
  # Adjust the layout to prevent clipping.
  plt.tight_layout()
  # Construct the output path for the PDF figure.
  figurePath = os.path.join(outputDirectory, f"{fileName}.pdf")
  # Save the figure as a high-resolution PDF.
  plt.savefig(figurePath, format="pdf", dpi=dpi, bbox_inches="tight")
  # Construct the output path for the PNG figure.
  pngPath = os.path.join(outputDirectory, f"{fileName}.png")
  # Save the figure as a high-resolution PNG.
  plt.savefig(pngPath, format="png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close()


class EfficiencyPlotter:
  r'''
  Class for generating comprehensive visualization plots from model efficiency
  profiling results. Creates multiple plots including Pareto fronts, memory
  breakdowns, latency comparisons, and throughput analysis.

  Parameters:
    resultsDataFrame (pandas.DataFrame):  DataFrame containing profiling results
      with columns: ModelName, Accuracy, AverageLatencyMs, PeakMemoryMb,
      TrainingMemoryMb, TotalGFLOPs, InferenceSamplesPerSec, ParameterCount,
      MemoryProfile.
    outputDirectory (str):  Directory path where plots will be saved.
    dpi (int):  The resolution of the saved plots in dots per inch.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import EfficiencyPlotter

    # Class for generating comprehensive visualization plots from model efficiency profiling results.
    instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
    )

    instance.PlotParetoFrontMultiMetric()

  '''

  def __init__(
    self,
    resultsDataFrame,
    outputDirectory,
    dpi=720,
    metricName="Accuracy",
  ):
    r'''
    Initialize the instance.

    Parameters:
      resultsDataFrame (Any): Value supplied by the caller.
      outputDirectory (Any): Value supplied by the caller.
      dpi (Any, Optional): Value supplied by the caller. Default is 720.
      metricName (Any, Optional): Value supplied by the caller. Default is 'Accuracy'.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Initialize the efficiency plotter instance.
      instance = EfficiencyPlotter(resultsDataFrame=None, outputDirectory="path/to/input")
      print(instance)

    '''
    # Store the results DataFrame for plotting.
    self.resultsDataFrame = resultsDataFrame
    # Convert output directory to Path object.
    self.outputPath = Path(outputDirectory)
    # Store the desired DPI for saved plots.
    self.dpi = dpi
    # Store the name of the headline metric column used for coloring and ranking (any metric works, for example "Weighted F1").
    self.metricName = str(metricName)
    # Resolve the effective metric column: the requested one, else "Accuracy", else the first numeric column.
    if (self.metricName in self.resultsDataFrame.columns):
      # Use the requested metric column directly.
      self.metricColumn = self.metricName
    elif ("Accuracy" in self.resultsDataFrame.columns):
      # Fall back to the legacy Accuracy column when the requested metric is absent.
      self.metricColumn = "Accuracy"
    else:
      # Resolve the first numeric column as the last resort.
      numericColumns = [
        col for col in self.resultsDataFrame.columns
        if (pandas.api.types.is_numeric_dtype(self.resultsDataFrame[col]))
      ]
      # Fall back to the first numeric column or the requested name (the validation below reports it).
      self.metricColumn = (numericColumns[0] if (numericColumns) else self.metricName)
    # Create the output directory if it does not exist.
    self.outputPath.mkdir(parents=True, exist_ok=True)
    # Set the plotting style for consistency.
    plt.style.use("seaborn-v0_8-whitegrid")

    # Validate that the required columns exist in the DataFrame.
    requiredColumns = [
      "ModelName", self.metricColumn, "AverageLatencyMs", "PeakMemoryMb",
      "TrainingMemoryMb", "TotalGFLOPs", "InferenceSamplesPerSec",
      "ParameterCount", "MemoryProfile"
    ]
    missingColumns = [
      col for col in requiredColumns
      if (col not in self.resultsDataFrame.columns)
    ]
    if (missingColumns):
      raise ValueError(f"Missing required columns in resultsDataFrame: {missingColumns}")

  def PlotParetoFrontMultiMetric(self):
    r'''
    Create an enhanced Pareto front visualization showing multiple metrics
    when test accuracy is the same across models. Uses latency vs memory
    and adds additional information like GFLOPs and throughput.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create an enhanced Pareto front visualization showing multiple metrics when test accuracy is the...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotParetoFrontMultiMetric()

    '''

    # Create a figure with subplots for multiple Pareto views.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Extract data for plotting.
    models = self.resultsDataFrame["ModelName"]
    latency = self.resultsDataFrame["AverageLatencyMs"]
    # Read the headline metric through the resolved metric column so any metric name works.
    accuracy = self.resultsDataFrame[self.metricColumn]
    memory = self.resultsDataFrame["PeakMemoryMb"]
    gflops = self.resultsDataFrame["TotalGFLOPs"]
    throughput = self.resultsDataFrame["InferenceSamplesPerSec"]

    # Plot 1: Latency vs Memory (primary trade-off).
    ax1 = axes[0, 0]
    ax1.scatter(
      latency, memory, c=accuracy, cmap="viridis",
      s=200, alpha=0.7, edgecolors="black", linewidth=1.5
    )
    # Add model labels.
    for i, model in enumerate(models):
      ax1.annotate(model, (latency.iloc[i], memory.iloc[i]),
                   xytext=(5, 5), textcoords="offset points",
                   fontsize=10, fontweight="bold")
      # Add value labels.
      ax1.text(
        latency.iloc[i], memory.iloc[i] * 1.02,
        f"{latency.iloc[i]:.2f}ms\n{memory.iloc[i]:.0f}MB",
        ha="center", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7)
      )
    ax1.set_xlabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Peak Memory (MB)", fontsize=11, fontweight="bold")
    ax1.set_title("Pareto Front: Latency vs Memory", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.7)

    # Plot 2: GFLOPs vs Latency.
    ax2 = axes[0, 1]
    ax2.scatter(
      latency, gflops, c=memory, cmap="plasma",
      s=200, alpha=0.7, edgecolors="black", linewidth=1.5
    )
    # Add model labels.
    for i, model in enumerate(models):
      ax2.annotate(
        model, (latency.iloc[i], gflops.iloc[i]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=10, fontweight="bold"
      )
      # Add value labels.
      ax2.text(
        latency.iloc[i], gflops.iloc[i] * 1.02,
        f"{gflops.iloc[i]:.2f} GFLOPs",
        ha="center", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7)
      )
    ax2.set_xlabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Total GFLOPs", fontsize=11, fontweight="bold")
    ax2.set_title("Compute Complexity vs Latency", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.7)

    # Plot 3: Throughput vs Memory.
    ax3 = axes[1, 0]
    ax3.scatter(
      throughput, memory, c=latency, cmap="coolwarm",
      s=200, alpha=0.7, edgecolors="black", linewidth=1.5
    )
    # Add model labels.
    for i, model in enumerate(models):
      ax3.annotate(
        model, (throughput.iloc[i], memory.iloc[i]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=10, fontweight="bold"
      )
      # Add value labels.
      ax3.text(
        throughput.iloc[i], memory.iloc[i] * 1.02,
        f"{throughput.iloc[i]:.0f} img/s",
        ha="center", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7)
      )
    ax3.set_xlabel("Throughput (images/sec)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Peak Memory (MB)", fontsize=11, fontweight="bold")
    ax3.set_title("Throughput vs Memory Efficiency", fontsize=12, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.7)

    # Plot 4: Radar chart for multi-metric comparison.
    ax4 = axes[1, 1]
    ax4.remove()
    ax4 = fig.add_subplot(2, 2, 4, projection="polar")
    # Define metrics for radar chart (normalized).
    categories = ["Latency\n(lower)", "Memory\n(lower)", "GFLOPs\n(lower)", "Throughput\n(higher)"]
    numVars = len(categories)
    angles = [n / float(numVars) * 2 * np.pi for n in range(numVars)]
    angles += angles[:1]
    # Normalize metrics (0-1 scale, lower is better except throughput).
    latencyNorm = latency / latency.max()
    memoryNorm = memory / memory.max()
    gflopsNorm = gflops / gflops.max()
    throughputNorm = 1 - (throughput / throughput.max())  # Invert for radar.
    # Plot each model.
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, model in enumerate(models):
      values = [
        latencyNorm.iloc[i], memoryNorm.iloc[i],
        gflopsNorm.iloc[i], throughputNorm.iloc[i]
      ]
      values += values[:1]
      ax4.plot(
        angles, values, linewidth=2, linestyle="solid",
        label=model, color=colors[i % len(colors)]
      )
      ax4.fill(angles, values, alpha=0.25, color=colors[i % len(colors)])
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(categories, fontsize=9)
    ax4.set_ylim(0, 1)
    ax4.set_title("Multi-Metric Comparison", fontsize=12, fontweight="bold",
                  pad=20)
    ax4.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0), fontsize=9)
    ax4.grid(True)

    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "ParetoFront.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "ParetoFront.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("Enhanced Pareto front saved to " + str(self.outputPath / "ParetoFront"))

  # Plot parameter count comparison.
  def PlotParameterCount(self):
    r'''
    Create a bar chart comparing the total parameter count across models
    with values displayed above each bar.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a bar chart comparing the total parameter count across models with values displayed above...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotParameterCount()

    '''

    # Create a new figure for parameter count visualization.
    plt.figure(figsize=(10, 6))
    # Extract model names and parameter counts.
    models = self.resultsDataFrame["ModelName"]
    params = self.resultsDataFrame["ParameterCount"]
    # Create bar chart with colors.
    bars = plt.bar(
      models, params, color=["#1f77b4", "#ff7f0e", "#2ca02c"],
      edgecolor="black", linewidth=1.5, alpha=0.8
    )
    # Add values above bars.
    for bar, param in zip(bars, params):
      height = bar.get_height()
      # Format parameter count for readability.
      if (param >= 1e6):
        labelText = f"{param / 1e6:.2f}M"
      elif (param >= 1e3):
        labelText = f"{param / 1e3:.1f}K"
      else:
        labelText = f"{param}"
      plt.text(
        bar.get_x() + bar.get_width() / 2., height,
        labelText, ha="center", va="bottom", fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set labels and title.
    plt.xlabel("Model", fontsize=11, fontweight="bold")
    plt.ylabel("Number of Parameters", fontsize=11, fontweight="bold")
    plt.title("Model Parameter Count Comparison", fontsize=13, fontweight="bold")
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "ParameterCount.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "ParameterCount.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("Parameter count plot saved to " + str(self.outputPath / "ParameterCount"))

  # Plot latency comparison across models.
  def PlatencyComparison(self):
    r'''
    Create a bar chart comparing inference latency across models with
    values displayed above each bar.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a bar chart comparing inference latency across models with values displayed above each ba...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlatencyComparison()

    '''

    # Create a new figure for latency comparison.
    plt.figure(figsize=(10, 6))
    # Extract model names and latency values.
    models = self.resultsDataFrame["ModelName"]
    latency = self.resultsDataFrame["AverageLatencyMs"]
    # Create horizontal bar chart.
    bars = plt.barh(
      models, latency, color=["#1f77b4", "#ff7f0e", "#2ca02c"],
      edgecolor="black", linewidth=1.5, alpha=0.8
    )
    # Add values above bars.
    for bar, lat in zip(bars, latency):
      width = bar.get_width()
      labelText = f"{lat:.3f} ms"
      plt.text(
        width, bar.get_y() + bar.get_height() / 2.,
        labelText, ha="left", va="center", fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set labels and title.
    plt.xlabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    plt.ylabel("Model", fontsize=11, fontweight="bold")
    plt.title("Model Inference Latency Comparison", fontsize=13, fontweight="bold")
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, axis="x", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "LatencyComparison.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "LatencyComparison.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("Latency comparison plot saved to " + str(self.outputPath / "LatencyComparison"))

  # Plot stacked memory breakdown comparison.
  def PlotMemoryBreakdownStacked(self):
    r'''
    Create a stacked bar chart showing memory breakdown by component
    (parameters, activations, optimizer state, gradients) for each model.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a stacked bar chart showing memory breakdown by component (parameters, activations, optim...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotMemoryBreakdownStacked()

    '''

    # Create a new figure for memory breakdown.
    fig, ax = plt.subplots(figsize=(12, 7))
    # Extract model names.
    models = self.resultsDataFrame["ModelName"]
    # Define memory components to plot.
    memoryComponents = [
      "ParameterMemory", "ActivationMemory",
      "OptimizerStateMemory", "GradientMemory"
    ]
    # Define colors for each component.
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    # Initialize bottom array for stacking.
    bottom = np.zeros(len(models))
    # Create stacked bars.
    barsList = []
    for i, component in enumerate(memoryComponents):
      # Extract component values from memory profiles.
      values = []
      for _, row in self.resultsDataFrame.iterrows():
        memoryProfile = row["MemoryProfile"]
        value = memoryProfile["MemoryBreakdownMB"].get(component, 0)
        values.append(value)
      # Create stacked bar for this component.
      bars = ax.bar(
        models, values, bottom=bottom, label=component,
        color=colors[i], edgecolor="black", linewidth=1, alpha=0.8
      )
      barsList.append(bars)
      # Add value labels on bars.
      for j, (bar, value) in enumerate(zip(bars, values)):
        if (value > 0):
          height = bottom[j] + value / 2
          labelText = f"{value:.0f}"
          ax.text(bar.get_x() + bar.get_width() / 2., height,
                  labelText, ha="center", va="center", fontsize=9,
                  fontweight="bold", color="white")
      # Update bottom for next component.
      bottom += np.array(values)
    # Set labels and title.
    ax.set_xlabel("Model", fontsize=11, fontweight="bold")
    ax.set_ylabel("Memory (MB)", fontsize=11, fontweight="bold")
    ax.set_title("Memory Breakdown by Component", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "MemoryBreakdownStacked.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "MemoryBreakdownStacked.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("Stacked memory breakdown saved to " + str(self.outputPath / "MemoryBreakdownStacked"))

  # Plot GFLOPs comparison.
  def PlotGFLOPsComparison(self):
    r'''
    Create a bar chart comparing computational complexity (GFLOPs) across
    models with values displayed above each bar.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a bar chart comparing computational complexity (GFLOPs) across models with values display...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotGFLOPsComparison()

    '''

    # Create a new figure for GFLOPs comparison.
    plt.figure(figsize=(10, 6))
    # Extract model names and GFLOPs.
    models = self.resultsDataFrame["ModelName"]
    gflops = self.resultsDataFrame["TotalGFLOPs"]
    # Create bar chart.
    bars = plt.bar(models, gflops, color=["#1f77b4", "#ff7f0e", "#2ca02c"],
                   edgecolor="black", linewidth=1.5, alpha=0.8)
    # Add values above bars.
    for bar, gflop in zip(bars, gflops):
      height = bar.get_height()
      labelText = f"{gflop:.2f} GFLOPs"
      plt.text(
        bar.get_x() + bar.get_width() / 2., height,
        labelText, ha="center", va="bottom", fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set labels and title.
    plt.xlabel("Model", fontsize=11, fontweight="bold")
    plt.ylabel("Computational Complexity (GFLOPs)", fontsize=11, fontweight="bold")
    plt.title("Model GFLOPs Comparison", fontsize=13, fontweight="bold")
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "GFLOPsComparison.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "GFLOPsComparison.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("GFLOPs comparison saved to " + str(self.outputPath / "GFLOPsComparison"))

  # Plot throughput comparison.
  def PlotThroughputComparison(self):
    r'''
    Create a bar chart comparing inference throughput (images/sec) across
    models with values displayed above each bar.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a bar chart comparing inference throughput (images/sec) across models with values display...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotThroughputComparison()

    '''

    # Create a new figure for throughput comparison.
    plt.figure(figsize=(10, 6))
    # Extract model names and throughput values.
    models = self.resultsDataFrame["ModelName"]
    throughput = self.resultsDataFrame["InferenceSamplesPerSec"]
    # Create bar chart.
    bars = plt.bar(
      models, throughput, color=["#1f77b4", "#ff7f0e", "#2ca02c"],
      edgecolor="black", linewidth=1.5, alpha=0.8
    )
    # Add values above bars.
    for bar, tp in zip(bars, throughput):
      height = bar.get_height()
      if (tp is not None and not np.isnan(tp)):
        labelText = f"{tp:.1f} img/s"
      else:
        labelText = "N/A"
      plt.text(
        bar.get_x() + bar.get_width() / 2., height,
        labelText, ha="center", va="bottom", fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set labels and title.
    plt.xlabel("Model", fontsize=11, fontweight="bold")
    plt.ylabel("Throughput (images/sec)", fontsize=11, fontweight="bold")
    plt.title("Model Inference Throughput Comparison", fontsize=13, fontweight="bold")
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "ThroughputComparison.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "ThroughputComparison.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("Throughput comparison saved to " + str(self.outputPath / "ThroughputComparison"))

  # Plot memory efficiency (parameters per MB).
  def PlotMemoryEfficiency(self):
    r'''
    Create a bar chart showing memory efficiency metric: how many parameters
    per MB of memory each model requires.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a bar chart showing memory efficiency metric: how many parameters per MB of memory each m...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotMemoryEfficiency()

    '''

    # Create a new figure for memory efficiency.
    plt.figure(figsize=(10, 6))
    # Extract model names and calculate efficiency.
    models = self.resultsDataFrame["ModelName"]
    params = self.resultsDataFrame["ParameterCount"]
    memory = self.resultsDataFrame["PeakMemoryMb"]
    # Calculate efficiency: parameters per MB.
    efficiency = params / memory
    # Create bar chart.
    bars = plt.bar(
      models, efficiency, color=["#1f77b4", "#ff7f0e", "#2ca02c"],
      edgecolor="black", linewidth=1.5, alpha=0.8
    )
    # Add values above bars.
    for bar, eff in zip(bars, efficiency):
      height = bar.get_height()
      labelText = f"{eff / 1e6:.2f}M params/MB"
      plt.text(
        bar.get_x() + bar.get_width() / 2., height,
        labelText, ha="center", va="bottom", fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set labels and title.
    plt.xlabel("Model", fontsize=11, fontweight="bold")
    plt.ylabel("Parameters per MB", fontsize=11, fontweight="bold")
    plt.title("Memory Efficiency Comparison", fontsize=13, fontweight="bold")
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(self.outputPath / "MemoryEfficiency.png", dpi=self.dpi, bbox_inches="tight")
    plt.savefig(self.outputPath / "MemoryEfficiency.pdf", dpi=self.dpi, bbox_inches="tight")
    plt.close()
    # Print completion message.
    print("Memory efficiency plot saved to " + str(self.outputPath / "MemoryEfficiency"))

  def PlotTrainingVsInferenceMemory(self):
    r'''
    Create a grouped bar chart comparing training and inference memory
    consumption across models with values displayed above each bar.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a grouped bar chart comparing training and inference memory consumption across models wit...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotTrainingVsInferenceMemory()

    '''

    # Create a new figure for memory comparison.
    plt.figure(figsize=(10, 6))
    # Extract model names.
    models = self.resultsDataFrame["ModelName"]
    # Extract training and inference memory values.
    trainingMemory = self.resultsDataFrame["TrainingMemoryMb"]
    inferenceMemory = self.resultsDataFrame["PeakMemoryMb"]
    # Set the bar width for grouped bars.
    barWidth = 0.35
    # Set the positions for the bars.
    positions = np.arange(len(models))
    # Create bars for training memory.
    bars1 = plt.bar(
      positions, trainingMemory, barWidth, label="Training Memory",
      color="#1f77b4", edgecolor="black", linewidth=1.5, alpha=0.8
    )
    # Create bars for inference memory.
    bars2 = plt.bar(
      [p + barWidth for p in positions], inferenceMemory, barWidth,
      label="Inference Memory", color="#ff7f0e", edgecolor="black",
      linewidth=1.5, alpha=0.8
    )
    # Add values above training memory bars.
    for bar, mem in zip(bars1, trainingMemory):
      height = bar.get_height()
      labelText = f"{mem:.0f} MB"
      plt.text(
        bar.get_x() + bar.get_width() / 2., height,
        labelText, ha="center", va="bottom", fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Add values above inference memory bars.
    for bar, mem in zip(bars2, inferenceMemory):
      height = bar.get_height()
      labelText = f"{mem:.0f} MB"
      plt.text(
        bar.get_x() + bar.get_width() / 2., height,
        labelText, ha="center", va="bottom", fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set the x-axis tick positions and labels.
    plt.xticks(
      [p + barWidth / 2 for p in positions], models, fontsize=10
    )
    # Set the y-axis label.
    plt.ylabel("Memory Consumption (MB)", fontsize=11, fontweight="bold")
    # Set the plot title.
    plt.title("Training vs. Inference Memory Comparison", fontsize=13, fontweight="bold")
    # Add a legend to the plot.
    plt.legend(fontsize=10)
    # Add a grid to the y-axis.
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(
      self.outputPath / "TrainingVsInferenceMemory.png",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.savefig(
      self.outputPath / "TrainingVsInferenceMemory.pdf",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.close()
    # Print completion message.
    print("Training vs inference memory plot saved to " + str(self.outputPath / "TrainingVsInferenceMemory"))

  def PlotMetricsCorrelationHeatmap(self):
    r'''
    Create a correlation heatmap showing the relationships between
    numerical efficiency metrics across the evaluated models.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a correlation heatmap showing the relationships between numerical efficiency metrics acro...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotMetricsCorrelationHeatmap()

    '''

    # Import seaborn for the heatmap visualization.
    import seaborn as sns
    # Define the numerical columns to include in the correlation.
    numericalColumns = [
      "ParameterCount", "AverageLatencyMs", "PeakMemoryMb",
      "TotalGFLOPs", "InferenceSamplesPerSec"
    ]
    # Extract the numerical data from the DataFrame.
    correlationData = self.resultsDataFrame[numericalColumns]
    # Compute the correlation matrix.
    correlationMatrix = correlationData.corr()
    # Create a new figure for the heatmap.
    plt.figure(figsize=(10, 8))
    # Generate the heatmap using seaborn.
    sns.heatmap(
      correlationMatrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1,
      center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
      fmt=".2f", annot_kws={"size": 10, "weight": "bold"}
    )
    # Set the plot title.
    plt.title("Correlation Matrix of Efficiency Metrics", fontsize=13, fontweight="bold")
    # Adjust the y-axis tick labels to be horizontal.
    plt.yticks(rotation=0, fontsize=10)
    # Adjust the x-axis tick labels.
    plt.xticks(fontsize=10)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(
      self.outputPath / "MetricsCorrelationHeatmap.png",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.savefig(
      self.outputPath / "MetricsCorrelationHeatmap.pdf",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.close()
    # Print completion message.
    print("Metrics correlation heatmap saved to " + str(self.outputPath / "MetricsCorrelationHeatmap"))

  def PlotTopLayersFlops(self):
    r'''
    Create a horizontal bar chart showing the top layers consuming the most
    FLOPs across all evaluated models to identify computational bottlenecks.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a horizontal bar chart showing the top layers consuming the most FLOPs across all evaluat...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotTopLayersFlops()

    '''

    # Initialize a list to store layer FLOPs data.
    layerFlopsData = []
    # Iterate through each model in the results DataFrame.
    for _, row in self.resultsDataFrame.iterrows():
      # Extract the model name.
      modelName = row["ModelName"]
      # Extract the FLOPs estimate from the memory profile.
      flopsEstimate = row["MemoryProfile"]["FLOPsEstimate"]
      # Extract the per-layer FLOPs list.
      perLayerFlops = flopsEstimate.get("PerLayerFLOPs", [])
      # Iterate through each layer entry.
      for layerEntry in perLayerFlops:
        # Create a dictionary with model name, layer name, and FLOPs.
        layerFlopsData.append({
          "ModelName" : modelName,
          "LayerName" : layerEntry.get("ModuleName", "Unknown"),
          "LayerFLOPs": layerEntry.get("EstimatedFLOPs", 0)
        })
    # Convert the layer FLOPs data to a pandas DataFrame.
    layerFlopsDataFrame = pandas.DataFrame(layerFlopsData)
    # Check if the DataFrame is empty.
    if (layerFlopsDataFrame.empty):
      # Print a warning message.
      print("No layer-wise FLOPs data available to plot.")
      # Return early from the function.
      return
    # Group by layer name and sum the FLOPs, then sort and get the top 10.
    topLayers = (
      layerFlopsDataFrame.groupby("LayerName")["LayerFLOPs"]
      .sum().sort_values(ascending=True).tail(10)
    )
    # Create a new figure for the top layers FLOPs plot.
    plt.figure(figsize=(10, 8))
    # Create a horizontal bar chart.
    bars = plt.barh(
      topLayers.index, topLayers.values,
      color="#2ca02c", edgecolor="black", linewidth=1.5, alpha=0.8
    )
    # Add values to the right of the bars.
    for bar, flops in zip(bars, topLayers.values):
      width = bar.get_width()
      labelText = f"{width / 1e9:.2f} GFLOPs"
      plt.text(
        width, bar.get_y() + bar.get_height() / 2.,
        labelText, ha="left", va="center", fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )
    # Set the x-axis label.
    plt.xlabel("Total FLOPs", fontsize=11, fontweight="bold")
    # Set the y-axis label.
    plt.ylabel("Layer Name", fontsize=11, fontweight="bold")
    # Set the plot title.
    plt.title("Top 10 Computationally Intensive Layers", fontsize=13, fontweight="bold")
    # Add a grid to the x-axis.
    plt.grid(True, axis="x", linestyle="--", alpha=0.7)
    # Adjust layout and save.
    plt.tight_layout()
    plt.savefig(
      self.outputPath / "TopLayersFlops.png",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.savefig(
      self.outputPath / "TopLayersFlops.pdf",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.close()
    # Print completion message.
    print("Top layers FLOPs plot saved to " + str(self.outputPath / "TopLayersFlops"))

  def PlotEfficiencySummaryDashboard(self):
    r'''
    Create a comprehensive 2x2 dashboard summarizing key efficiency
    trade-offs in a single publication-ready figure.

    Examples
    --------
    .. code-block:: python

      from HMB.PlotsHelper import EfficiencyPlotter

      # Create a comprehensive 2x2 dashboard summarizing key efficiency trade-offs in a single publicati...
      instance = EfficiencyPlotter(
      resultsDataFrame=None,
      outputDirectory=None,
      )

      instance.PlotEfficiencySummaryDashboard()

    '''

    # Create a figure with a 2x2 grid of subplots.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # Extract data for plotting.
    models = self.resultsDataFrame["ModelName"]
    latency = self.resultsDataFrame["AverageLatencyMs"]
    memory = self.resultsDataFrame["PeakMemoryMb"]
    trainingMemory = self.resultsDataFrame["TrainingMemoryMb"]
    gflops = self.resultsDataFrame["TotalGFLOPs"]
    throughput = self.resultsDataFrame["InferenceSamplesPerSec"]
    params = self.resultsDataFrame["ParameterCount"]
    # Define colors for the models.
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    # Plot 1: Parameters vs. Latency.
    ax1 = axes[0, 0]
    ax1.scatter(
      params, latency, c=colors[:len(models)], s=150,
      edgecolors="black", linewidth=1.5, zorder=5
    )
    for i, model in enumerate(models):
      ax1.annotate(
        model, (params.iloc[i], latency.iloc[i]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=10, fontweight="bold"
      )
    ax1.set_xlabel("Parameter Count", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    ax1.set_title("Parameters vs. Latency", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.7)

    # Plot 2: Memory vs. Throughput.
    ax2 = axes[0, 1]
    ax2.scatter(
      memory, throughput, c=colors[:len(models)], s=150,
      edgecolors="black", linewidth=1.5, zorder=5
    )
    for i, model in enumerate(models):
      ax2.annotate(
        model, (memory.iloc[i], throughput.iloc[i]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=10, fontweight="bold"
      )
    ax2.set_xlabel("Peak Memory (MB)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Throughput (img/s)", fontsize=11, fontweight="bold")
    ax2.set_title("Memory vs. Throughput", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.7)

    # Plot 3: Training vs. Inference Memory.
    ax3 = axes[1, 0]
    barWidth = 0.35
    positions = np.arange(len(models))
    ax3.bar(
      positions, trainingMemory, barWidth, label="Training",
      color="#1f77b4", edgecolor="black", alpha=0.8
    )
    ax3.bar(
      [p + barWidth for p in positions], memory, barWidth,
      label="Inference", color="#ff7f0e", edgecolor="black", alpha=0.8
    )
    ax3.set_xticks([p + barWidth / 2 for p in positions])
    ax3.set_xticklabels(models, fontsize=10)
    ax3.set_ylabel("Memory (MB)", fontsize=11, fontweight="bold")
    ax3.set_title("Training vs. Inference Memory", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.7)

    # Plot 4: GFLOPs vs. Throughput.
    ax4 = axes[1, 1]
    ax4.scatter(
      gflops, throughput, c=colors[:len(models)], s=150,
      edgecolors="black", linewidth=1.5, zorder=5
    )
    for i, model in enumerate(models):
      ax4.annotate(
        model, (gflops.iloc[i], throughput.iloc[i]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=10, fontweight="bold"
      )
    ax4.set_xlabel("Total GFLOPs", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Throughput (img/s)", fontsize=11, fontweight="bold")
    ax4.set_title("Compute vs. Throughput", fontsize=12, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.7)

    # Adjust the overall layout.
    plt.tight_layout()
    # Save the dashboard figure.
    plt.savefig(
      self.outputPath / "EfficiencySummaryDashboard.png",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.savefig(
      self.outputPath / "EfficiencySummaryDashboard.pdf",
      dpi=self.dpi, bbox_inches="tight"
    )
    plt.close()
    # Print completion message.
    print("Efficiency summary dashboard saved to " + str(self.outputPath / "EfficiencySummaryDashboard"))


def PlotScatterPlot(
  x,
  y,
  outputDirectory,
  fileName="ScatterPlot",
  xLabel="X",
  yLabel="Y",
  title="Scatter Plot",
  dpi=720,
  pointSize=24,
  pointColor="#377eb8",
  alpha=0.8,
  showGrid=True,
):
  r'''
  Generate and save a scatter plot of two numeric sequences.

  The figure is saved in both PNG and PDF formats in the output directory,
  following the package's publication-quality conventions.

  Parameters:
    x (sequence): X values.
    y (sequence): Y values (same length as x).
    outputDirectory (str|Path): Directory where the figure files are saved (created when missing).
    fileName (str, optional): Base file name without extension. Default is "ScatterPlot".
    xLabel (str, optional): X-axis label. Default is "X".
    yLabel (str, optional): Y-axis label. Default is "Y".
    title (str, optional): Figure title. Default is "Scatter Plot".
    dpi (int, optional): Output resolution. Default is 720.
    pointSize (float, optional): Marker size. Default is 24.
    pointColor (str, optional): Marker color. Default is a publication blue.
    alpha (float, optional): Marker transparency in [0, 1]. Default is 0.8.
    showGrid (bool, optional): Draw a light grid. Default is True.

  Raises:
    ValueError: If x and y have different lengths.

  Notes:
    - The figure is saved as both PNG and PDF.


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import PlotScatterPlot

    # Generate and save a scatter plot of two numeric sequences.
    PlotScatterPlot(
      x=np.zeros((4, 4)),
      y=np.zeros((4, 4)),
      outputDirectory="example",
    )

  '''

  # Update the matplotlib settings for publication quality.
  UpdateMatplotlibSettings()
  # Convert the sequences once and validate their lengths.
  xArr = np.asarray(x, dtype=float)
  yArr = np.asarray(y, dtype=float)
  if (xArr.shape != yArr.shape):
    raise ValueError(f"x and y must have the same length, got {len(xArr)} and {len(yArr)}")
  # Create the destination directory when missing.
  outputPath = Path(outputDirectory)
  outputPath.mkdir(parents=True, exist_ok=True)
  # Draw the scatter with the requested styling.
  plt.figure()
  plt.scatter(xArr, yArr, s=pointSize, c=pointColor, alpha=alpha)
  plt.xlabel(xLabel)
  plt.ylabel(yLabel)
  plt.title(title)
  if (showGrid):
    plt.grid(True, alpha=0.3)
  # Save in both formats and release the figure.
  plt.savefig(outputPath / f"{fileName}.png", dpi=dpi, bbox_inches="tight")
  plt.savefig(outputPath / f"{fileName}.pdf", dpi=dpi, bbox_inches="tight")
  plt.close()


def _SetBoxplotTickLabels(kwargs, labels):
  r'''
  Insert the boxplot tick-label argument under its current matplotlib name.

  Matplotlib 3.9 renamed ``labels`` to ``tick_labels`` (the old name is
  removed in 3.11). This helper detects which spelling the installed
  matplotlib accepts and fills the kwargs dictionary accordingly, so callers
  work unchanged on both old and new versions.

  Parameters:
    kwargs (dict): The keyword-argument dictionary passed to ``plt.boxplot``.
    labels (sequence): The tick labels to apply, one per box.

  Returns:
    None. This function mutates ``kwargs`` in place.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import _SetBoxplotTickLabels

    kwargs = {}
    _SetBoxplotTickLabels(kwargs, ["a", "b"])
    ("tick_labels" in kwargs) or ("labels" in kwargs)
    # True

  '''
  import matplotlib
  # Prefer the new name on matplotlib >= 3.9 and fall back to the old one.
  if (matplotlib.__version__ and tuple(int(part) for part in matplotlib.__version__.split(".")[:2]) >= (3, 9)):
    kwargs["tick_labels"] = labels
  else:
    kwargs["labels"] = labels


def PlotBoxPlot(
  data,
  outputDirectory,
  labels=None,
  fileName="BoxPlot",
  yLabel="Value",
  title="Box Plot",
  dpi=720,
  showMeans=True,
  palette=None,
):
  r'''
  Generate and save a box plot for one or more groups of values.

  Each element of ``data`` is one group (a sequence of numbers); boxes are
  drawn side by side with optional group labels and mean markers.

  Parameters:
    data (sequence of sequences): One sequence of numbers per box.
    outputDirectory (str|Path): Directory where the figure files are saved (created when missing).
    labels (sequence, optional): One label per group. Default is no labels.
    fileName (str, optional): Base file name without extension. Default is "BoxPlot".
    yLabel (str, optional): Y-axis label. Default is "Value".
    title (str, optional): Figure title. Default is "Box Plot".
    dpi (int, optional): Output resolution. Default is 720.
    showMeans (bool, optional): Mark each group's mean with a diamond. Default is True.
    palette (sequence, optional): One fill color per group. Default is matplotlib's cycle.

  Raises:
    ValueError: If data is empty or labels do not match the group count.

  Notes:
    - The figure is saved as both PNG and PDF.


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import PlotBoxPlot

    # Generate and save a box plot for one or more groups of values.
    PlotBoxPlot(
      data=np.zeros((4, 4)),
      outputDirectory="example",
    )

  '''

  # Update the matplotlib settings for publication quality.
  UpdateMatplotlibSettings()
  # Validate the group structure.
  groups = [list(g) for g in data]
  if (not groups):
    raise ValueError("data must contain at least one group")
  if (labels is not None and len(labels) != len(groups)):
    raise ValueError(f"Got {len(groups)} groups but {len(labels)} labels")
  # Create the destination directory when missing.
  outputPath = Path(outputDirectory)
  outputPath.mkdir(parents=True, exist_ok=True)
  # Draw the boxes with optional mean markers.
  plt.figure()
  # Matplotlib 3.9 renamed the boxplot tick-label argument; use the new name on.
  # new versions and the old name as a fallback so the helper works everywhere.
  boxplotKwargs = {"showmeans": showMeans, "patch_artist": True}
  if (labels is not None):
    _SetBoxplotTickLabels(boxplotKwargs, labels)
  box = plt.boxplot(groups, **boxplotKwargs)
  # Color the boxes when a palette was supplied.
  if (palette is not None):
    for patch, color in zip(box["boxes"], list(palette) * len(groups)):
      patch.set_facecolor(color)
      patch.set_alpha(0.7)
  plt.ylabel(yLabel)
  plt.title(title)
  # Save in both formats and release the figure.
  plt.savefig(outputPath / f"{fileName}.png", dpi=dpi, bbox_inches="tight")
  plt.savefig(outputPath / f"{fileName}.pdf", dpi=dpi, bbox_inches="tight")
  plt.close()


def PlotAreaChart(
  x,
  y,
  outputDirectory,
  fileName="AreaChart",
  xLabel="X",
  yLabel="Y",
  title="Area Chart",
  dpi=720,
  color="#4daf4a",
  alpha=0.4,
  stacked=None,
):
  r'''
  Generate and save an area chart (filled line plot).

  With a single sequence the area between the curve and zero is filled; with
  ``stacked`` (a second sequence of the same length) the area between the two
  curves is filled instead.

  Parameters:
    x (sequence): X values.
    y (sequence): Y values (same length as x).
    outputDirectory (str|Path): Directory where the figure files are saved (created when missing).
    fileName (str, optional): Base file name without extension. Default is "AreaChart".
    xLabel (str, optional): X-axis label. Default is "X".
    yLabel (str, optional): Y-axis label. Default is "Y".
    title (str, optional): Figure title. Default is "Area Chart".
    dpi (int, optional): Output resolution. Default is 720.
    color (str, optional): Fill color. Default is a publication green.
    alpha (float, optional): Fill transparency in [0, 1]. Default is 0.4.
    stacked (sequence, optional): Second Y sequence; the area between curves is filled.

  Raises:
    ValueError: If x and y have different lengths, or stacked has a different length.

  Notes:
    - The figure is saved as both PNG and PDF.


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import PlotAreaChart

    # Generate and save an area chart (filled line plot).
    PlotAreaChart(
      x=np.zeros((4, 4)),
      y=np.zeros((4, 4)),
      outputDirectory="example",
    )

  '''

  # Update the matplotlib settings for publication quality.
  UpdateMatplotlibSettings()
  # Convert and validate the inputs once.
  xArr = np.asarray(x, dtype=float)
  yArr = np.asarray(y, dtype=float)
  if (xArr.shape != yArr.shape):
    raise ValueError(f"x and y must have the same length, got {len(xArr)} and {len(yArr)}")
  if (stacked is not None and len(stacked) != len(yArr)):
    raise ValueError("stacked must have the same length as y")
  # Create the destination directory when missing.
  outputPath = Path(outputDirectory)
  outputPath.mkdir(parents=True, exist_ok=True)
  # Draw the filled area (between curves when stacked is given).
  plt.figure()
  if (stacked is None):
    plt.fill_between(xArr, yArr, 0, color=color, alpha=alpha)
    plt.plot(xArr, yArr, color=color)
  else:
    stackedArr = np.asarray(stacked, dtype=float)
    plt.fill_between(xArr, yArr, stackedArr, color=color, alpha=alpha)
    plt.plot(xArr, yArr, color=color)
    plt.plot(xArr, stackedArr, color=color, linestyle="--")
  plt.xlabel(xLabel)
  plt.ylabel(yLabel)
  plt.title(title)
  # Save in both formats and release the figure.
  plt.savefig(outputPath / f"{fileName}.png", dpi=dpi, bbox_inches="tight")
  plt.savefig(outputPath / f"{fileName}.pdf", dpi=dpi, bbox_inches="tight")
  plt.close()


def PlotViolinPlot(
  data,
  outputDirectory,
  labels=None,
  fileName="ViolinPlot",
  yLabel="Value",
  title="Violin Plot",
  dpi=720,
  palette=None,
):
  r'''
  Generate and save a violin plot for one or more groups of values.

  Violin plots show the full distribution shape of each group (a mirrored
  kernel density), complementing box plots for the same data.

  Parameters:
    data (sequence of sequences): One sequence of numbers per violin.
    outputDirectory (str|Path): Directory where the figure files are saved (created when missing).
    labels (sequence, optional): One label per group. Default is no labels.
    fileName (str, optional): Base file name without extension. Default is "ViolinPlot".
    yLabel (str, optional): Y-axis label. Default is "Value".
    title (str, optional): Figure title. Default is "Violin Plot".
    dpi (int, optional): Output resolution. Default is 720.
    palette (sequence, optional): One fill color per group. Default is matplotlib's cycle.

  Raises:
    ValueError: If data is empty or labels do not match the group count.

  Notes:
    - The figure is saved as both PNG and PDF.


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import PlotViolinPlot

    # Generate and save a violin plot for one or more groups of values.
    PlotViolinPlot(
      data=np.zeros((4, 4)),
      outputDirectory="example",
    )

  '''

  # Update the matplotlib settings for publication quality.
  UpdateMatplotlibSettings()
  # Validate the group structure.
  groups = [list(g) for g in data]
  if (not groups):
    raise ValueError("data must contain at least one group")
  if (labels is not None and len(labels) != len(groups)):
    raise ValueError(f"Got {len(groups)} groups but {len(labels)} labels")
  # Create the destination directory when missing.
  outputPath = Path(outputDirectory)
  outputPath.mkdir(parents=True, exist_ok=True)
  # Draw the violins.
  plt.figure()
  parts = plt.violinplot(groups, showmedians=True)
  # Apply the palette to each violin's bodies when supplied.
  if (palette is not None):
    for body, color in zip(parts["bodies"], list(palette) * len(groups)):
      body.set_facecolor(color)
      body.set_alpha(0.7)
  # Place group labels between violins when supplied.
  if (labels is not None):
    plt.xticks(range(1, len(groups) + 1), labels)
  plt.ylabel(yLabel)
  plt.title(title)
  # Save in both formats and release the figure.
  plt.savefig(outputPath / f"{fileName}.png", dpi=dpi, bbox_inches="tight")
  plt.savefig(outputPath / f"{fileName}.pdf", dpi=dpi, bbox_inches="tight")
  plt.close()


def PlotRocCurves(curves, title="ROC Curves", figsize=(7, 7), returnFig=False):
  r'''
  Multi-curve ROC plot with AUC in the legend.

  Parameters:
    curves (list): List of ``(name, fprArray, tprArray, aucValue)`` tuples
    (any of the 3 trailing values may be None to skip them).
    title (str, optional): Plot title. Default is ``"ROC Curves"``.
    figsize (tuple, optional): Figure size. Default is ``(7, 7)``.
    returnFig (bool, optional): Return the figure object. Default is ``False``.

  Returns:
    matplotlib.figure.Figure or None: The figure when ``returnFig`` is True.

  Raises:
    ValueError: If ``curves`` is empty.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotRocCurves
    fig = PlotRocCurves([("A", [0, 0.5, 1], [0, 0.5, 1], 0.9)], returnFig=True)
    fig is not None
    # True

  '''
  if (not curves):
    raise ValueError("PlotRocCurves needs at least one curve.")
  fig, ax = plt.subplots(figsize=figsize)
  for name, fpr, tpr, aucValue in curves:
    label = name
    if (aucValue is not None):
      label = f"{name} (AUC={aucValue:.3f})"
    ax.plot(fpr, tpr, linewidth=2, label=label)
  ax.plot([0, 1], [0, 1], linestyle="--", color="grey", alpha=0.7)
  ax.set_xlabel("False Positive Rate")
  ax.set_ylabel("True Positive Rate")
  ax.set_title(title)
  ax.legend(loc="lower right")
  fig.tight_layout()
  if (returnFig):
    return fig
  plt.show()
  return None


# PlotConfusionMatrix moved: HMB.PerformanceMetrics.PlotConfusionMatrix is the single canonical.
# implementation (richer API: normalize, save, dpi, metrics annotations); this duplicate had no callers.

def PlotLearningCurvesComparison(runs, metric="accuracy", title=None, figsize=(7, 4.5), returnFig=False):
  r'''
  Several training runs on one canvas.

  Parameters:
    runs (list): List of ``(name, trainScores, valScores)`` tuples; each
    score list is indexed by epoch.
    metric (str, optional): Y-axis label suffix. Default is ``"accuracy"``.
    title (str, optional): Plot title; defaults to a generated one.
    figsize (tuple, optional): Figure size. Default is ``(7, 4.5)``.
    returnFig (bool, optional): Return the figure. Default is ``False``.

  Returns:
    matplotlib.figure.Figure or None: The figure when ``returnFig`` is True.

  Raises:
    ValueError: If ``runs`` is empty.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import PlotLearningCurvesComparison
    fig = PlotLearningCurvesComparison([("a", [0.5, 0.6], [0.45, 0.55])], returnFig=True)
    fig is not None
    # True

  '''
  if (not runs):
    raise ValueError("PlotLearningCurvesComparison needs at least one run.")
  fig, ax = plt.subplots(figsize=figsize)
  for name, trainScores, valScores in runs:
    epochs = range(1, len(trainScores) + 1)
    ax.plot(epochs, trainScores, marker="o", markersize=3, label=f"{name} (train)")
    if (valScores is not None and len(valScores)):
      ax.plot(range(1, len(valScores) + 1), valScores, marker="s", markersize=3, linestyle="--", label=f"{name} (val)")
  ax.set_xlabel("Epoch")
  ax.set_ylabel(metric.capitalize())
  ax.set_title(title or f"Learning curves ({metric})")
  ax.legend(loc="best")
  ax.grid(True, alpha=0.3)
  fig.tight_layout()
  if (returnFig):
    return fig
  plt.show()
  return None


def SaveFigureBundle(figure, basePath, formats=("png", "pdf", "svg"), dpi=300):
  r'''
  Save one figure to several formats with a single call.

  Parameters:
    figure (matplotlib.figure.Figure): The figure to save.
    basePath (str): Path without extension; ``.png``/``.pdf``/``.svg`` are
    appended per format.
    formats (tuple, optional): Output formats. Default is
    ``("png", "pdf", "svg")``.
    dpi (int, optional): Raster DPI for pixel formats. Default is 300.

  Returns:
    dict: ``{"files": [paths], "bytes": [sizes]}``.

  Raises:
    ValueError: If ``formats`` is empty.

  Examples
  --------
  .. code-block:: python

    import os
    import tempfile
    import matplotlib.pyplot as plt
    from HMB.PlotsHelper import SaveFigureBundle

    fig, ax = plt.subplots()
    _ = ax.plot([1, 2], [3, 4])
    with tempfile.TemporaryDirectory() as d:
      out = SaveFigureBundle(fig, os.path.join(d, "plot"))
      print(len(out["files"]))  # 3

  '''
  if (not formats):
    raise ValueError("SaveFigureBundle needs at least one format.")
  files, sizes = [], []
  for fmt in formats:
    path = f"{basePath}.{fmt}"
    figure.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight")
    files.append(path)
    sizes.append(os.path.getsize(path))
  return {"files": files, "bytes": sizes}


# Okabe-Ito colourblind-safe qualitative palette for publication figures.
OKABE_ITO_PALETTE = [
  "#0072B2",  # Blue.
  "#D55E00",  # Vermillion.
  "#009E73",  # Bluish green.
  "#CC79A7",  # Reddish purple.
  "#E69F00",  # Orange.
  "#56B4E9",  # Sky blue.
  "#F0E442",  # Yellow.
  "#000000",  # Black.
]

# Journal column widths in inches for single, one-and-a-half, and double columns.
SINGLE_COLUMN_INCHES = 3.5
ONE_HALF_COLUMN_INCHES = 5.0
DOUBLE_COLUMN_INCHES = 7.2


def ApplyPublicationStyle():
  r'''
  Apply the journal-grade rcParams used by publication figures.

  The style sets a colourblind-safe Okabe-Ito color cycle, an 8 point base
  font, despined axes, editable PDF text (fonttype 42), and a 600 dpi save
  default, matching the visual conventions of mainstream journals.


  Examples
  --------
  .. code-block:: python

    import matplotlib.pyplot as plt
    from HMB.PlotsHelper import ApplyPublicationStyle

    ApplyPublicationStyle()
    _ = plt.plot([1, 2], [3, 4])

  '''

  # Reset the rcParams to the pristine defaults.
  plt.rcdefaults()
  # Apply the publication rcParams.
  plt.rcParams.update({
    "font.family"       : "sans-serif",
    "font.sans-serif"   : ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size"         : 8,
    "axes.titlesize"    : 9,
    "axes.labelsize"    : 8,
    "xtick.labelsize"   : 7,
    "ytick.labelsize"   : 7,
    "legend.fontsize"   : 7,
    "legend.frameon"    : False,
    "axes.linewidth"    : 0.8,
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "xtick.direction"   : "out",
    "ytick.direction"   : "out",
    "xtick.major.width" : 0.8,
    "ytick.major.width" : 0.8,
    "xtick.major.size"  : 3.0,
    "ytick.major.size"  : 3.0,
    "lines.linewidth"   : 1.2,
    "lines.markersize"  : 4.0,
    "grid.linewidth"    : 0.5,
    "grid.alpha"        : 0.3,
    "figure.dpi"        : 150,
    "savefig.dpi"       : 600,
    "savefig.bbox"      : "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype"      : 42,
    "ps.fonttype"       : 42,
    "axes.prop_cycle"   : plt.matplotlib.cycler(color=OKABE_ITO_PALETTE),
  })


def AddPanelLabel(axis, letter, offsetX=-0.14, offsetY=1.06, fontSize=11):
  r'''
  Place a bold uppercase panel letter at the top-left of an axes.

  Parameters:
    axis (matplotlib.axes.Axes): The panel axes to label.
    letter (str): The panel letter (for example "A").
    offsetX (float): X offset in axes coordinates. Default: -0.14.
    offsetY (float): Y offset in axes coordinates. Default: 1.06.
    fontSize (int): Font size of the letter. Default: 11.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import AddPanelLabel

    # Place a bold uppercase panel letter at the top-left of an axes.
    AddPanelLabel(
      axis=0,
      letter="example",
    )

  '''

  # Draw the bold uppercase letter at the requested offset.
  axis.text(offsetX, offsetY, str(letter).upper(), transform=axis.transAxes, fontsize=fontSize, fontweight="bold",
            va="top", ha="left")


def LabelPanels(axesList, startLetter="A", **labelKwargs):
  r'''
  Label a sequence of axes with consecutive panel letters (A, B, C, ...).

  Parameters:
    axesList (iterable): The panel axes to label.
    startLetter (str): The letter of the first panel. Default: "A".
    **labelKwargs: Extra keyword arguments forwarded to AddPanelLabel.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import LabelPanels

    # Label a sequence of axes with consecutive panel letters (A, B, C, ...).
    LabelPanels(axesList=[1, 2, 3])

  '''

  # Resolve the ordinal of the starting letter.
  startCode = ord(str(startLetter).upper())
  # Iterate the axes with their positions.
  for position, axis in enumerate(axesList):
    # Label the current panel with the consecutive letter.
    AddPanelLabel(axis, chr(startCode + position), **labelKwargs)


def GetSignificanceStars(pValue):
  r'''
  Convert a p-value into the conventional significance annotation stars.

  Parameters:
    pValue (float): The p-value to annotate.

  Returns:
    str: One of "****", "***", "**", "*", or "ns".

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import GetSignificanceStars

    # Convert a p-value into the conventional significance annotation stars.
    result = GetSignificanceStars(pValue=0.5)
    print(result)

  '''

  # Resolve a missing p-value as not applicable.
  if ((pValue is None) or (not np.isfinite(pValue))):
    # Return the not-applicable marker.
    return "n.a."
  # Resolve four-star significance.
  if (pValue < 1e-4):
    # Return four stars.
    return "****"
  # Resolve three-star significance.
  if (pValue < 1e-3):
    # Return three stars.
    return "***"
  # Resolve two-star significance.
  if (pValue < 1e-2):
    # Return two stars.
    return "**"
  # Resolve one-star significance.
  if (pValue < 5e-2):
    # Return one star.
    return "*"
  # Resolve non-significance.
  return "ns"


def AnnotateSignificanceBracket(axis, x1, x2, y, text, heightFraction=0.02, color="black", fontSize=8):
  r'''
  Draw a significance bracket between two x positions with an annotation.

  Parameters:
    axis (matplotlib.axes.Axes): The target axes.
    x1 (float): Left x position of the bracket.
    x2 (float): Right x position of the bracket.
    y (float): Baseline y position of the bracket.
    text (str): Annotation text (for example the stars of GetSignificanceStars).
    heightFraction (float): Bracket height as a fraction of the y span. Default: 0.02.
    color (str): Bracket color. Default: "black".
    fontSize (int): Annotation font size. Default: 8.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import AnnotateSignificanceBracket

    # Draw a significance bracket between two x positions with an annotation.
    AnnotateSignificanceBracket(
      axis=0,
      x1=0.5,
      x2=0.5,
      y=np.zeros((4, 4)),
      text="A short example text.",
    )

  '''

  # Resolve the y span of the axes.
  ySpan = axis.get_ylim()[1] - axis.get_ylim()[0]
  # Resolve the bracket height in data units.
  bracketHeight = heightFraction * ySpan
  # Draw the bracket segments.
  axis.plot([x1, x1, x2, x2], [y, y + bracketHeight, y + bracketHeight, y], lw=0.8, c=color)
  # Place the annotation above the bracket.
  axis.text((x1 + x2) / 2.0, y + bracketHeight, text, ha="center", va="bottom", fontsize=fontSize, color=color)


def DespineAxis(axis, keepSides=("left", "bottom")):
  r'''
  Hide every spine of an axes except the sides listed in keepSides.

  Parameters:
    axis (matplotlib.axes.Axes): The target axes.
    keepSides (tuple): Sides to keep visible. Default: ("left", "bottom").

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import DespineAxis

    # Hide every spine of an axes except the sides listed in keepSides.
    DespineAxis(axis=0)

  '''

  # Iterate the four possible sides.
  for side in ("top", "right", "left", "bottom"):
    # Toggle the visibility of the current side.
    axis.spines[side].set_visible(side in keepSides)


def DrawSchematicBox(axis, x, y, width, height, text, faceColor="#EAF2FA", edgeColor="#0072B2", fontSize=7,
                     lineWidth=0.9, radius=0.02, textColor="black", bold=False):
  r'''
  Draw a rounded schematic box with centered multi-line text on an axes.

  Parameters:
    axis (matplotlib.axes.Axes): The target axes (use 0-1 coordinates).
    x (float): Left edge of the box.
    y (float): Bottom edge of the box.
    width (float): Box width.
    height (float): Box height.
    text (str): Centered text (newlines allowed).
    faceColor (str): Fill color. Default: "#EAF2FA".
    edgeColor (str): Edge color. Default: "#0072B2".
    fontSize (int): Text font size. Default: 7.
    lineWidth (float): Edge line width. Default: 0.9.
    radius (float): Corner rounding size. Default: 0.02.
    textColor (str): Text color. Default: "black".
    bold (bool): Render the text bold. Default: False.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PlotsHelper import DrawSchematicBox

    # Draw a rounded schematic box with centered multi-line text on an axes.
    DrawSchematicBox(
      axis=0,
      x=np.zeros((4, 4)),
      y=np.zeros((4, 4)),
      width=256,
      height=256,
      text="A short example text.",
    )

  '''

  # Import the rounded box patch.
  from matplotlib.patches import FancyBboxPatch
  # Build the rounded patch with the requested geometry.
  patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.004,rounding_size=" + str(radius),
                         linewidth=lineWidth, edgecolor=edgeColor, facecolor=faceColor, mutation_aspect=1.0)
  # Attach the patch to the axes.
  axis.add_patch(patch)
  # Draw the centered text inside the box.
  axis.text(x + width / 2.0, y + height / 2.0, text, ha="center", va="center", fontsize=fontSize, color=textColor,
            fontweight=("bold" if (bold) else "normal"), linespacing=1.35)


def DrawSchematicArrow(axis, x1, y1, x2, y2, color="#4D4D4D", lineWidth=0.9, arrowStyle="-|>", curve=0.0):
  r'''
  Draw a schematic arrow between two points on an axes.

  Parameters:
    axis (matplotlib.axes.Axes): The target axes (use 0-1 coordinates).
    x1 (float): Source x coordinate.
    y1 (float): Source y coordinate.
    x2 (float): Target x coordinate.
    y2 (float): Target y coordinate.
    color (str): Arrow color. Default: "#4D4D4D".
    lineWidth (float): Arrow line width. Default: 0.9.
    arrowStyle (str): Arrow style string. Default: "-|>".
    curve (float): Curvature of the connection. Default: 0.0.

  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import DrawSchematicArrow

    # Draw a schematic arrow between two points on an axes.
    DrawSchematicArrow(
      axis=0,
      x1=0.5,
      y1=0.5,
      x2=0.5,
      y2=0.5,
    )

  '''

  # Import the fancy arrow patch.
  from matplotlib.patches import FancyArrowPatch
  # Build the curved arrow patch.
  arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=arrowStyle, mutation_scale=8, linewidth=lineWidth, color=color,
                          connectionstyle="arc3,rad=" + str(curve))
  # Attach the arrow to the axes.
  axis.add_patch(arrow)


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


  Examples
  --------
  .. code-block:: python

    from HMB.PlotsHelper import UpdateMatplotlibSettings

    # Update Matplotlib settings for better visualization.
    UpdateMatplotlibSettings(fontSize=16)

  '''

  import seaborn as sns
  import matplotlib as mpl
  from cycler import cycler
  import matplotlib.pyplot as plt

  # Preferred serif fonts (preserve original preferences, but we'll fall back to system-available serifs).
  fontSerif = [
    "Times New Roman", "Georgia", "Garamond", "Palatino", "Bookman", "New Century Schoolbook",
    # Common Linux-friendly fallbacks (checked at runtime).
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
