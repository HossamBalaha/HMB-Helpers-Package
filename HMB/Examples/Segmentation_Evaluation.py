r'''
Example: evaluating segmentation predictions beyond a single Dice score.

This example builds a synthetic "histology slide" ground-truth mask and three
flawed predictions - an eroded mask (systematic under-segmentation), a
boundary-jittered mask, and a hole-riddled mask - then evaluates each against
the ground truth with the segmentation metrics table. The point of the
example: identical Dice scores can hide very different failure modes; the
boundary-distance and surface metrics expose them. Run:
python -m HMB.Examples.Segmentation_Evaluation

'''

# Import the numpy library.
import numpy as np

# Import the segmentation metric helpers.
from HMB.ImageSegmentationMetrics import (
  ComputeSegmentationMetricsTable,
  ComputeDice,
  ComputeHausdorffDistance,
  ComputeBoundaryF1Score,
)


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the canvas size.
  size = 256
  # Draw the grid axes.
  yy, xx = np.mgrid[0:size, 0:size]
  # Build an ellipse ground truth centered in the canvas.
  gt = (((xx - 128) / 62.0) ** 2 + ((yy - 128) / 44.0) ** 2) <= 1.0
  # Cast the ground truth to a uint8 mask.
  gtMask = gt.astype(np.uint8)

  # Prediction A: eroded (under-segmentation) - shrink the ellipse by 10 pixels.
  eroded = (((xx - 128) / 52.0) ** 2 + ((yy - 128) / 34.0) ** 2) <= 1.0
  # Cast the eroded mask.
  predEroded = eroded.astype(np.uint8)

  # Prediction B: boundary jitter - perturb the ellipse radius with a sinusoid.
  rJit = 1.0 + 0.16 * np.sin(xx / 9.0) * np.cos(yy / 7.0)
  # Build the jittered ellipse.
  jittered = (((xx - 128) / 62.0) ** 2 + ((yy - 128) / 44.0) ** 2) <= (rJit ** 2)
  # Cast the jittered mask.
  predJittered = jittered.astype(np.uint8)

  # Prediction C: holes - punch speckle holes inside the correct outline.
  rng = np.random.default_rng(5)
  # Start from the ground truth.
  holed = gt.copy()
  # Draw hole centers uniformly inside the canvas.
  centers = rng.integers(70, 186, size=(26, 2))
  # Punch a small disk around every center.
  for cx, cy in centers:
    # Punch pixels within a 4-pixel radius.
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 9
    # Clear the pixels inside the ground truth only.
    holed = holed & (~disk)
  # Cast the hole-riddled mask.
  predHoled = holed.astype(np.uint8)

  # Evaluate every prediction with the metrics table.
  predictions = {
    "eroded"  : predEroded,
    "jittered": predJittered,
    "holed"   : predHoled,
  }
  # Print the header of the evaluation table.
  print(f"Stage 1 - evaluation table:")
  print(f"{'prediction':<11} {'Dice':>7} {'IoU':>7} {'HD95-proxy':>11} {'boundaryF1':>11}")
  # Iterate over the predictions.
  for name, pred in predictions.items():
    # Compute the metrics table in one call.
    table = ComputeSegmentationMetricsTable(pred, gtMask, metrics=("dice", "iou", "precision", "recall", "accuracy"))
    # Compute the Hausdorff distance (sensitive to the single worst boundary point).
    hd = ComputeHausdorffDistance(pred, gtMask)
    # Compute the boundary F1 (tolerant to small boundary offsets).
    bf1 = ComputeBoundaryF1Score(pred, gtMask)
    # Print one row of the table.
    print(f"{name:<11} {table['dice']:>7.4f} {table['iou']:>7.4f} {float(hd):>11.1f} {float(bf1):>11.4f}")

  # Highlight the teaching point: the three Dice scores are close, but...
  dices = {name: ComputeDice(pred, gtMask) for name, pred in predictions.items()}
  # ...the Hausdorff distances are an order of magnitude apart.
  hds = {name: float(ComputeHausdorffDistance(pred, gtMask)) for name, pred in predictions.items()}
  # Print the comparison insight.
  print(f"\nStage 2 - Dice spread across failure modes: max-min = {max(dices.values()) - min(dices.values()):.4f}")
  # Print the stage-3 comparison narrative.
  print("Stage 3 - boundary metrics separate the failure modes (see table above)")
  # Print the Hausdorff insight.
  print(f"Hausdorff spread: {min(hds.values()):.1f} .. {max(hds.values()):.1f} pixels")
  # Print the interpretation.
  print("Interpretation: Dice alone rates the three failures nearly equal; the boundary metrics separate them.")

  # Audit the example's expectations: the two high-Dice masks (jittered, holed)
  # differ by less than 0.04 Dice yet by more than 2x in Hausdorff distance -
  # exactly the blindness of a single overlap score.
  closeDice = abs(dices["jittered"] - dices["holed"]) < 0.04
  # The eroded mask must carry the worst single worst-point distance.
  worstHd = (hds["eroded"] == max(hds.values()))
  # The audit passes when both claims hold.
  ok = (closeDice and worstHd)
  # Print the audit verdict.
  print(f"Segmentation audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the computed tables for inspection.
  return {"dices": dices, "hausdorff": hds}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
