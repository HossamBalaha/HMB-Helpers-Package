r'''
Helper module of the HMB Helpers Package covering la te x helper.

'''

import numpy as np
import os


def FormatLatexNumber(value):
  r'''
  Format a numeric value for a LaTeX table cell.

  Tiny non-zero magnitudes (below 1e-4) that a fixed four-decimal format
  would flatten to "0.0000" are rendered in scientific notation instead;
  non-numeric values pass through as their string form.

  Parameters:
    value (float or str): The value to format.

  Returns:
    str: The formatted cell text.

  Examples
  --------
  .. code-block:: python

    from HMB.LaTeXHelper import FormatLatexNumber

    print(FormatLatexNumber(0.123456))   # "0.1235".
    print(FormatLatexNumber(2.5e-6))     # "2.50e-06".
    print(FormatLatexNumber("n/a"))      # "n/a".

  '''

  # Try to render the value as a float.
  try:
    # Cast the value.
    number = float(value)
  except (TypeError, ValueError):
    # Return the raw value for strings.
    return str(value)
  # Use scientific notation for tiny magnitudes that a fixed format would flatten to zero.
  if ((number != 0.0) and (abs(number) < 1e-4)):
    # Return the scientific rendering.
    return f"{number:.2e}"
  # Return the fixed rendering.
  return f"{number:.4f}"


def FlattenLatexRows(dataDict):
  r'''
  Flatten a possibly nested metric dictionary into labelled scalar rows.

  Per-class metric dictionaries arrive as {"Class_0": {"Precision": ...}},
  and feeding those nested maps straight into a scalar lookup silently
  writes empty cells; the flattener expands every nested entry into its own
  labelled row ("Class 0 Precision") beside the plain scalar rows.

  Parameters:
    dataDict (dict): A flat or one-level-nested dictionary of metrics.

  Returns:
    list: Row records, each {"Name": str, "Value": scalar-or-dict}.

  Examples
  --------
  .. code-block:: python

    from HMB.LaTeXHelper import FlattenLatexRows

    # Flatten a possibly nested metric dictionary into labelled scalar rows.
    result = FlattenLatexRows(dataDict={"key": "value"})
    print(result)

  '''

  # Initialise the flattened row list.
  flatRows = []
  # Iterate over the dictionary items.
  for key, value in dataDict.items():
    # Branch on a nested metric dictionary.
    if (isinstance(value, dict)):
      # Iterate over the nested metric entries.
      for nestedKey, nestedValue in value.items():
        # Append the flattened row.
        flatRows.append({"Name": f"{key} {nestedKey}", "Value": nestedValue})
    else:
      # Append the scalar row.
      flatRows.append({"Name": str(key), "Value": value})
  # Return the flattened rows.
  return flatRows


def SaveAsLatexTable(dataDict, outputPath, caption="Results", label="tab:results"):
  r'''
  Convert a dictionary of metrics into a publication-ready LaTeX table.

  Every metric becomes one row with its value and a 95% confidence interval
  column. Values may be plain scalars or records {"mean", "std", "lower",
  "upper"}: scalars show a degenerate interval, records show their explicit
  bounds (or the mean +/- 1.96 std fallback). Nested per-class dictionaries
  are flattened into per-class rows. The output uses the booktabs package
  (\\toprule/\\midrule/\\bottomrule).

  Parameters:
    dataDict (dict): A flat, nested, or record-valued metric dictionary.
    outputPath (str): Destination .tex path (parent directories are
      created).
    caption (str, optional): Table caption text. Default is "Results".
    label (str, optional): LaTeX label for cross-referencing.
      Default is "tab:results".

  Returns:
    str: The written LaTeX table text.

  Examples
  --------
  .. code-block:: python

    from HMB.LaTeXHelper import SaveAsLatexTable
    import tempfile, os

    # Export trial metrics with confidence records.
    metrics = {
      "Accuracy": {"mean": 0.93, "std": 0.01},
      "Macro F1": {"mean": 0.88, "std": 0.02},
      "PerClass": {"Precision": 0.9, "Recall": 0.85},
    }
    path = os.path.join(tempfile.mkdtemp, "metrics.tex")
    SaveAsLatexTable(metrics, path, caption="Main results", label="tab:main")
    print(open(path).read[:120])

  '''

  # Create the parent directory when needed.
  parentDir = os.path.dirname(outputPath)
  # Branch on whether a parent directory exists.
  if (parentDir):
    # Create the directory tree.
    os.makedirs(parentDir, exist_ok=True)
  # Initialise the output lines.
  lines = []
  # Write the table header with a valid placement specifier.
  lines.append("\\begin{table}[htbp]")
  # Center the table.
  lines.append("  \\centering")
  # Write the caption.
  lines.append(f"  \\caption{{{caption}}}")
  # Write the label.
  lines.append(f"  \\label{{{label}}}")
  # Open the tabular with a label column, value column, and CI column.
  lines.append("  \\begin{tabular}{lcc}")
  # Write the top rule.
  lines.append("    \\toprule")
  # Write the header row.
  lines.append("    \\textbf{Metric} & \\textbf{Value} & \\textbf{95\\% CI} \\\\")
  # Write the mid rule.
  lines.append("    \\midrule")
  # Flatten the incoming dictionary into scalar rows.
  flatRows = FlattenLatexRows(dataDict)
  # Iterate over the flattened rows.
  for row in flatRows:
    # Read the raw value.
    rawValue = row["Value"]
    # Read an explicit mean when the value is a metric record.
    mean = rawValue.get("mean", rawValue.get("meanValue", 0.0)) if (isinstance(rawValue, dict)) else rawValue
    # Read an explicit standard deviation when available.
    std = (rawValue.get("std", rawValue.get("stdValue", 0.0)) if (isinstance(rawValue, dict)) else 0.0)
    # Read an explicit lower bound when available.
    lower = (rawValue.get("lower", mean - 1.96 * std) if (isinstance(rawValue, dict)) else mean)
    # Read an explicit upper bound when available.
    upper = (rawValue.get("upper", mean + 1.96 * std) if (isinstance(rawValue, dict)) else mean)
    # Coerce the numbers defensively.
    try:
      # Cast the mean.
      mean = float(mean)
      # Cast the standard deviation.
      std = float(std)
      # Cast the bounds.
      lower = float(lower)
      # Cast the upper bound.
      upper = float(upper)
    except (TypeError, ValueError):
      # Fall back to a string cell for non-numeric entries.
      lines.append(f"    {str(row['Name']).replace('_', ' ').title()} & {rawValue} & --- \\\\")
      # Continue to the next row.
      continue
    # Write the formatted row.
    lines.append(f"    {str(row['Name']).replace('_', ' ').title()} & {mean:.4f} & [{lower:.4f}, {upper:.4f}] \\\\")
  # Write the bottom rule.
  lines.append("    \\bottomrule")
  # Close the tabular.
  lines.append("  \\end{tabular}")
  # Close the table environment.
  lines.append("\\end{table}")
  # Join the lines into the table text.
  tableText = "\n".join(lines) + "\n"
  # Open the destination file for writing.
  with open(outputPath, "w", encoding="utf-8") as handle:
    # Write the assembled table.
    handle.write(tableText)
  # Return the written text.
  return tableText


def SaveMultiMetricLatexTable(dataRows, outputPath, caption="Results", label="tab:results", rowLabel="Method"):
  r'''
  Convert a list of metric dictionaries into a multi-column LaTeX table.

  Each element of ``dataRows`` is a dictionary whose first key is the row
  label and whose remaining keys are the numeric columns of that row; the
  column set is taken from the first row and every row is written with those
  columns in that order. Wide tables are wrapped in \\resizebox so they
  always fit the line width.

  Parameters:
    dataRows (list): Row dictionaries (first key = row label, remaining keys
      = numeric cells).
    outputPath (str): Destination .tex path.
    caption (str, optional): Table caption text. Default is "Results".
    label (str, optional): LaTeX label. Default is "tab:results".
    rowLabel (str, optional): Header of the label column.
      Default is "Method".

  Returns:
    str: The written LaTeX table text (empty string for no rows).

  Examples
  --------
  .. code-block:: python

    from HMB.LaTeXHelper import SaveMultiMetricLatexTable
    import tempfile, os

    # Compare methods across metrics.
    rows = [
      {"Method": "Proposed", "Accuracy": 0.9312, "MacroF1": 0.8821, "AUC": 0.971},
      {"Method": "Baseline A", "Accuracy": 0.8941, "MacroF1": 0.8302, "AUC": 0.941},
      {"Method": "Baseline B", "Accuracy": 0.9017, "MacroF1": 0.8455, "AUC": 0.952},
    ]
    path = os.path.join(tempfile.mkdtemp, "comparison.tex")
    SaveMultiMetricLatexTable(rows, path, caption="Method comparison", rowLabel="Approach")
    print(open(path).read[:100])

  '''

  # Create the parent directory when needed.
  parentDir = os.path.dirname(outputPath)
  # Branch on whether a parent directory exists.
  if (parentDir):
    # Create the directory tree.
    os.makedirs(parentDir, exist_ok=True)
  # Guard against an empty row list.
  if (len(dataRows) == 0):
    # Write nothing.
    return ""
  # Read the column keys from the first row.
  columnKeys = list(dataRows[0].keys())
  # Separate the label column from the metric columns.
  labelKey = columnKeys[0]
  # Collect the metric column names.
  metricKeys = columnKeys[1:]
  # Build the column format string.
  columnFormat = "l" + ("c" * len(metricKeys))
  # Initialise the output lines.
  lines = []
  # Write the table header with a valid placement specifier.
  lines.append("\\begin{table}[htbp]")
  # Center the table.
  lines.append("  \\centering")
  # Write the caption.
  lines.append(f"  \\caption{{{caption}}}")
  # Write the label.
  lines.append(f"  \\label{{{label}}}")
  # Resize wide tables to the line width.
  lines.append("  \\resizebox{\\linewidth}{!}{%")
  # Open the tabular.
  lines.append(f"  \\begin{{tabular}}{{{columnFormat}}}")
  # Write the top rule.
  lines.append("    \\toprule")
  # Write the header row.
  headerCells = [f"\\textbf{{{rowLabel}}}"] + [f"\\textbf{{{str(key).replace('_', ' ')}}}" for key in metricKeys]
  # Write the assembled header.
  lines.append("    " + " & ".join(headerCells) + " \\\\")
  # Write the mid rule.
  lines.append("    \\midrule")
  # Iterate over the data rows.
  for row in dataRows:
    # Build the formatted cells.
    cells = [str(row[labelKey])] + [FormatLatexNumber(row[key]) for key in metricKeys]
    # Write the row.
    lines.append("    " + " & ".join(cells) + " \\\\")
  # Write the bottom rule.
  lines.append("    \\bottomrule")
  # Close the tabular and the resizebox.
  lines.append("  \\end{tabular}}")
  # Close the table environment.
  lines.append("\\end{table}")
  # Join the lines into the table text.
  tableText = "\n".join(lines) + "\n"
  # Open the destination file for writing.
  with open(outputPath, "w", encoding="utf-8") as handle:
    # Write the assembled table.
    handle.write(tableText)
  # Return the written text.
  return tableText


def WriteGeneratedMacros(macroValues, outputPath, headerComment="% Auto-generated macros. DO NOT EDIT BY HAND."):
  r'''
  Write a LaTeX macro file mapping names to values (\\newcommand per entry).

  Macro files let a manuscript reference computed numbers by name
  (\\newcommand{\\Acc}{0.9312}), so regenerating the experiment batch and
  rerunning the exporter updates every number in the paper without manual
  edits. Values are formatted with :func:`FormatLatexNumber` when numeric.

  Parameters:
    macroValues (dict): Mapping from macro name to value.
    outputPath (str): Destination .tex path.
    headerComment (str, optional): Leading comment lines of the file.
      Default is "% Auto-generated macros. DO NOT EDIT BY HAND.".

  Returns:
    str: The written macro file text.

  Examples
  --------
  .. code-block:: python

    from HMB.LaTeXHelper import WriteGeneratedMacros
    import tempfile, os

    # Publish the headline numbers as manuscript macros.
    path = os.path.join(tempfile.mkdtemp, "macros.tex")
    WriteGeneratedMacros({"MainAcc": 0.9312, "MainFone": 0.8821, "Dataset": "CIC-IDS"}, path)
    print(open(path).read)

  '''

  # Initialise the output lines.
  lines = []
  # Write the leading comment.
  for commentLine in headerComment.split("\n"):
    # Append the comment line.
    lines.append(commentLine)
  # Iterate over the macro name/value pairs.
  for name, value in macroValues.items():
    # Resolve the rendered cell text.
    rendered = FormatLatexNumber(value) if (isinstance(value, (int, float, np.floating, np.integer))) else str(value)
    # Write the macro definition.
    lines.append(f"\\newcommand{{\\{name}}}{{{rendered}}}")
  # Join the lines into the file text.
  fileText = "\n".join(lines) + "\n"
  # Create the parent directory when needed.
  parentDir = os.path.dirname(outputPath)
  # Branch on whether a parent directory exists.
  if (parentDir):
    # Create the directory tree.
    os.makedirs(parentDir, exist_ok=True)
  # Open the destination file for writing.
  with open(outputPath, "w", encoding="utf-8") as handle:
    # Write the assembled macro file.
    handle.write(fileText)
  # Return the written text.
  return fileText
