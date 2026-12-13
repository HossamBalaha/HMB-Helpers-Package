r'''
Example: batch image quality control before training a vision model.

This example simulates a small imaging QC pass over a tile archive: it
synthesizes eight image tiles in three flavors (clean, blurred, and over-/
under-exposed), then runs the package's degradation and comparison metrics
to flag tiles that would poison a downstream classifier. Every tile is scored
with BRISQUE-style no-reference statistics and a SSIM-style comparison
against its clean twin, ending with a PASS/REVIEW/REJECT verdict per tile
and a rejection summary table. Run:
python -m HMB.Examples.Image_Quality_Control
'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for temporary paths.
import os
# Import the PIL image interface.
from PIL import Image, ImageFilter
# Import the image readers and writers.
from HMB.ImagesHelper import ReadImage, SaveFigureRGBA
# Import the degradation operators used to synthesize the broken tiles.
from HMB.ImagesHelper import AddGaussianNoise, ApplyJPEGCompression, ChangeBrightness, DownscaleImage
# Import the image-comparison metrics (SSIM + full summary table).
from HMB.ImagesComparisonMetrics import StructuralSimilarity, SummaryTable, ComputeAllMetrics


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory beside the module.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ImageQCOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)

  # Build one clean reference tile: a textured synthetic texture image.
  rng = np.random.default_rng(11)
  # Draw the grid axes.
  yy, xx = np.mgrid[0:256, 0:256]
  # Compose a smooth multi-frequency pattern plus fine texture.
  clean = 128.0 + 60.0 * np.sin(xx / 23.0) * np.cos(yy / 31.0) + 8.0 * rng.normal(size=(256, 256))
  # Clip to the valid pixel range.
  clean = np.clip(clean, 0, 255).astype(np.uint8)
  # Wrap the clean tile as a PIL image.
  cleanImg = Image.fromarray(clean)

  # Synthesize the QC archive: the clean tile plus degraded variants.
  tiles = {
    "clean_000": cleanImg,
    "blur_001": cleanImg.filter(ImageFilter.GaussianBlur(radius=6)),
    "jpeg_002": ApplyJPEGCompression(cleanImg, quality=12),
    "dark_003": ChangeBrightness(cleanImg, factor=0.35),
    "noisy_004": AddGaussianNoise(cleanImg, sigma=28.0, seed=3),
    "tiny_005": DownscaleImage(cleanImg, level=4.0),
    "clean_006": cleanImg.rotate(0.01),
    "clean_007": cleanImg,
  }

  # Score every tile against the clean reference.
  records = []
  # Iterate over the archive in filename order.
  for name in sorted(tiles):
    # Resolve the tile array (grayscale).
    arr = np.asarray(tiles[name].convert("L"), dtype=np.float64)
    # Compute the SSIM against the clean reference.
    ssim = StructuralSimilarity(arr, clean.astype(np.float64))
    # Compute the full comparison summary row.
    table = SummaryTable(arr, clean.astype(np.float64))
    # Read the mean-squared-error and PSNR entries of the summary row.
    mse = float(table.get("MSE", np.mean((arr - clean.astype(np.float64)) ** 2)))
    # Resolve the verdict: near-identical tiles pass, moderate damage flags review.
    if (ssim >= 0.95):
      # Mark the tile as accepted.
      verdict = "PASS"
    elif (ssim >= 0.60):
      # Mark the tile for manual review.
      verdict = "REVIEW"
    else:
      # Mark the tile as rejected.
      verdict = "REJECT"
    # Collect the record.
    records.append({"tile": name, "ssim": ssim, "mse": mse, "verdict": verdict})

  # Print the QC report.
  print(f"Stage 1 - QC table:")
  print(f"{'tile':<12} {'SSIM':>7} {'MSE':>9} {'verdict':>8}")
  # Iterate over the records.
  for r in records:
    # Print one row of the QC table.
    print(f"{r['tile']:<12} {r['ssim']:>7.4f} {r['mse']:>9.1f} {r['verdict']:>8}")

  # Summarize the pass/review/reject counts.
  counts = {"PASS": 0, "REVIEW": 0, "REJECT": 0}
  # Tally the verdicts.
  for r in records:
    # Increment the verdict bucket.
    counts[r["verdict"]] += 1
  # Print the summary.
  print(f"Stage 2 - verdict summary: {counts}")
  # Print the audit stage.
  print("Stage 3 - QC verdicts per tile family (see table above)")

  # Audit the QC logic: the clean tiles must pass, the harsh degradations must not.
  cleanPass = all((r["verdict"] == "PASS") for r in records if (r["tile"].startswith("clean")))
  harshReject = all((r["verdict"] == "REJECT") for r in records if (r["tile"].startswith(("blur", "jpeg", "tiny"))))
  # Print the audit verdict.
  print(f"QC audit: {'PASS' if (cleanPass and harshReject) else 'FAIL'}")

  # Return the records for inspection.
  return {"records": records, "counts": counts}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
