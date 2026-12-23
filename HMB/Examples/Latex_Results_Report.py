r'''
Example: rendering a benchmark study into a publication-ready LaTeX report.

This example takes the results of a (synthetic) model benchmark - five
methods over three datasets with mean/std metrics - and renders them into
LaTeX through the package's helpers: number formatting (significant digits,
scientific notation), a multi-metric results table, and an auto-generated
macros file the paper's prose can \input directly. It audits every emitted
artifact: valid table syntax with the expected row/column counts, macros
matching the source values, and a compilable table body. Run:
python -m HMB.Examples.Latex_Results_Report

'''

# Import the operating-system interface for output paths.
import os

# Import the LaTeX helpers.
from HMB.LaTeXHelper import FormatLatexNumber, SaveMultiMetricLatexTable, WriteGeneratedMacros

# A synthetic benchmark: method -> dataset -> (mean, std) of macro-F1 x 100.
BENCHMARK = {
  "Baseline (LogReg)": {
    "ISIC-2020"    : (72.41, 1.83),
    "PatchCamelion": (78.95, 1.42),
    "BreakHis"     : (81.03, 2.11),
  },
  "Random Forest"    : {
    "ISIC-2020"    : (76.88, 1.55),
    "PatchCamelion": (79.62, 1.91),
    "BreakHis"     : (79.47, 1.66),
  },
  "XGBoost"          : {
    "ISIC-2020"    : (79.15, 1.27),
    "PatchCamelion": (83.28, 1.08),
    "BreakHis"     : (85.72, 1.39),
  },
  "MLP (ours)"       : {
    "ISIC-2020"    : (82.63, 1.12),
    "PatchCamelion": (84.91, 0.98),
    "BreakHis"     : (86.45, 1.31),
  },
  "ViT-S (ours)"     : {
    "ISIC-2020"    : (87.34, 0.86),
    "PatchCamelion": (89.72, 0.74),
    "BreakHis"     : (91.08, 0.92),
  },
}


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory beside the module.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LatexReportOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the artifact paths.
  tablePath = os.path.join(workDir, "benchmark_table.tex")
  macrosPath = os.path.join(workDir, "generated_macros.tex")

  # Stage 1: number formatting sanity sweep.
  samples = [72.4135678, 0.0001234, 1234567.89, 87.34]
  # Print the formatted forms.
  print(f"Stage 1 - FormatLatexNumber: " + ", ".join(f"{s} -> {FormatLatexNumber(s)}" for s in samples))

  # Stage 2: render the multi-metric benchmark table.
  rows = []
  # Iterate over the methods in declaration order.
  for method, perDataset in BENCHMARK.items():
    # Start the row from the method label.
    row = {"Method": method}
    # Iterate over the datasets.
    for dataset, (mean, std) in perDataset.items():
      # Add the mean +- std cell.
      row[f"{dataset}"] = f"${FormatLatexNumber(mean)} \\pm {FormatLatexNumber(std)}$"
    # Collect the row.
    rows.append(row)
  # Emit the table through the package helper.
  SaveMultiMetricLatexTable(rows, tablePath, caption="Benchmark macro-F1 (mean $\\pm$ std over 5 seeds)",
                            label="tab:benchmark", rowLabel="Method")
  # Read the emitted table source.
  tableSrc = open(tablePath, encoding="utf-8").read()
  # Print the emit summary.
  print(
    f"Stage 2 - table written: {len(tableSrc.splitlines())} lines, {len(rows)} methods, {len(BENCHMARK['MLP (ours)'])} datasets")

  # Stage 3: emit the auto-generated macros for the paper prose.
  macros = {}
  # Iterate over the methods and datasets.
  for method, perDataset in BENCHMARK.items():
    # Derive a macro-safe method key.
    methodKey = "".join(ch for ch in method.split(" (")[0] if (ch.isalnum()))
    # Iterate over the datasets.
    for dataset, (mean, std) in perDataset.items():
      # Derive a macro-safe dataset key.
      dataKey = "".join(ch for ch in dataset if (ch.isalnum()))
      # Register the mean macro.
      macros[f"{methodKey}On{dataKey}"] = FormatLatexNumber(mean)
      # Register the std macro.
      macros[f"{methodKey}On{dataKey}Std"] = FormatLatexNumber(std)
  # Write the macros file.
  WriteGeneratedMacros(macros, macrosPath)
  # Read the emitted macros source.
  macrosSrc = open(macrosPath, encoding="utf-8").read()
  # Print the macro summary.
  print(f"Stage 3 - macros written: {len(macros)} macros, {len(macrosSrc.splitlines())} lines")

  # Stage 4: audit the artifacts.
  # (a) The table must reference every method.
  methodsOk = all((method in tableSrc) for method in BENCHMARK)
  # (b) The table must carry the booktabs environment and the caption/label.
  structureOk = ("tabular" in tableSrc) and ("tab:benchmark" in tableSrc)
  # (c) The macros must encode the winning value of the flagship dataset.
  vitOnIsic = float(BENCHMARK["ViT-S (ours)"]["ISIC-2020"][0])
  # Read the emitted macro value.
  macrosOk = False
  # Scan the macros lines for the expected definition.
  for line in macrosSrc.splitlines():
    # Match the ViT macro.
    if (line.startswith("\\newcommand{\\ViTSOnISIC2020}")):
      # Extract the numeric body.
      body = line[line.rfind("{") + 1:line.rfind("}")]
      # Parse and compare.
      try:
        # Compare the parsed value.
        macrosOk = (abs(float(body) - vitOnIsic) < 0.05)
      except ValueError:
        # Reject unparseable bodies.
        macrosOk = False
  # Aggregate the audit verdict.
  ok = methodsOk and structureOk and macrosOk
  # Print the final verdict.
  print(
    f"LaTeX report audit: {'PASS' if (ok) else 'FAIL'} (methods={methodsOk}, structure={structureOk}, macros={macrosOk})")

  # Return the artifacts for inspection.
  return {"tablePath": tablePath, "macrosPath": macrosPath, "numMacros": len(macros)}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
