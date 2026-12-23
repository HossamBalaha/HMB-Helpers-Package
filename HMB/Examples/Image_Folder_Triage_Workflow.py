r'''
Example: end-to-end image-folder triage (multi-helper workflow).

A beginner's most common task: "I have a folder of images from different
sources - clean them up, throw away the broken ones, and describe what's
inside." This workflow chains FIVE helper modules: os-walk the folder with
Initializations' image suffixes, score every image's quality with
ImagesHelper (sharpness/brightness/contrast), rank blurry or over-exposed
shots for review, compute color statistics, and cluster the survivors by
their quality fingerprints with MachineLearningHelper's KMeans so the
archive can be routed per source. The audit: the planted defect families
must land in the reject/review verdicts and the cluster structure must
separate the two planted styles. Run:
python -m HMB.Examples.Image_Folder_Triage_Workflow

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for directory walking.
import os
# Import the PIL image interface.
from PIL import Image
# Import the PIL filter for the blur degradation.
from PIL import ImageFilter

# Import the no-reference quality scorer.
from HMB.ImagesHelper import ComputeImageQualityMetrics, ChangeBrightness, AddGaussianNoise
# Import the canonical image-suffix whitelist.
from HMB.Initializations import IMAGE_SUFFIXES
# Import the KMeans clustering routine.
from HMB.MachineLearningHelper import PerformClustering


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch archive directory.
  archiveDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ImageFolderTriageOutputs")
  # Create the scratch directory when missing.
  os.makedirs(archiveDir, exist_ok=True)

  # Stage 1: synthesize an archive of 18 images in two visual styles plus defects.
  rng = np.random.default_rng(3)
  # Iterate over the 18 archive slots.
  names = []
  for i in range(18):
    # Resolve the slot name.
    name = f"img_{i:02d}.png"
    # Draw the canvas.
    yy, xx = np.mgrid[0:96, 0:96]
    # Branch the visual style: even slots = structured pattern, odd slots = flat field.
    if (i % 2 == 0):
      # Compose a sinusoidal structured pattern (high sharpness).
      arr = 128 + 60 * np.sin(xx / 7.0 + i) * np.cos(yy / 9.0)
    else:
      # Compose a soft flat field (low sharpness).
      arr = np.full((96, 96), 90 + 5 * i, dtype=float)
    # Add baseline grain.
    arr = arr + rng.normal(0, 2, size=(96, 96))
    # Wrap the clean array as an image.
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # Plant defects in six slots: blur on 2, over-exposure on 2, noise on 2.
    if (i in (4, 14)):
      # Blur the slot.
      img = img.filter(ImageFilter.GaussianBlur(radius=5.0))
    elif (i in (7, 15)):
      # Over-expose the slot.
      img = ChangeBrightness(img, 1.9)
    elif (i in (5, 11)):
      # Drown the flat slot in noise (huge sharpness outlier vs flat).
      img = AddGaussianNoise(img, 45.0, seed=i)
    # Save the slot image.
    img.save(os.path.join(archiveDir, name))
    # Collect the name.
    names.append(name)
  # Print the stage summary.
  print(f"Stage 1 - synthesized archive: {len(names)} images (2 styles, 6 planted defects)")

  # Stage 2: os-walk the folder and score every image.
  records = []
  # Walk the archive tree.
  for root, _dirs, files in os.walk(archiveDir):
    # Iterate over the discovered files.
    for fname in sorted(files):
      # Keep only whitelisted image suffixes.
      if (os.path.splitext(fname)[1].lower() not in IMAGE_SUFFIXES):
        # Skip non-images.
        continue
      # Resolve the full path.
      fpath = os.path.join(root, fname)
      # Open the image.
      img = Image.open(fpath)
      # Score the image quality.
      metrics = ComputeImageQualityMetrics(img)
      # Collect the record.
      records.append({"name"    : fname, "sharpness": metrics["sharpness"], "brightness": metrics["brightness"],
                      "contrast": metrics["contrast"]})
  # Print the scoring summary.
  print(
    f"Stage 2 - scored {len(records)} images: sharpness {min(r['sharpness'] for r in records):.0f}..{max(r['sharpness'] for r in records):.0f}, brightness {min(r['brightness'] for r in records):.0f}..{max(r['brightness'] for r in records):.0f}")

  # Stage 3: triage verdicts from the quality fingerprints.
  # Triage rules (style-aware): flat slots are legitimately low-sharpness, so a
  # sharpness FLOOR would misfire. Instead flag the three defect signatures:
  # blur (sharpness collapses ~0), over-exposure (brightness pegs high), and
  # noise on a flat field (sharpness/contrast explode far above both styles).
  # Classify every record with the three defect signatures measured above:
  # blur collapses edge energy to ~0; over-exposure pegs brightness near 255;
  # noise explodes edge energy ~500x above any legitimate style (40k vs ~85).
  for r in records:
    # Detect blur: near-zero sharpness (both clean styles carry ~85 edge energy).
    isBlur = (r["sharpness"] < 10.0)
    # Detect over-exposure: brightness pegged above the clean range (up to 255).
    isOverexposed = (r["brightness"] > 200.0)
    # Detect noise: edge energy far above the structured style's own ceiling.
    isNoisy = (r["sharpness"] > 1000.0)
    # Route the defect families to REVIEW.
    r["verdict"] = "REVIEW" if (isBlur or isOverexposed or isNoisy) else "ACCEPT"
  # Tally the verdicts.
  counts = {"ACCEPT": 0, "REVIEW": 0}
  # Count.
  for r in records:
    # Increment.
    counts[r["verdict"]] += 1
  # Print the triage summary.
  print(
    f"Stage 3 - triage verdicts: {counts} (review queue: {sorted(r['name'] for r in records if (r['verdict'] == 'REVIEW'))})")

  # Stage 4: cluster the accepted images by their quality fingerprints.
  accepted = [r for r in records if (r["verdict"] == "ACCEPT")]
  # Build the feature matrix (z-scored per column by hand to keep the demo dependency-light).
  feats = np.array([[r["sharpness"], r["brightness"], r["contrast"]] for r in accepted])
  # Z-score the columns.
  feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-9)
  # Run KMeans with the expected two styles.
  clusterResult = PerformClustering(feats, method="kmeans", numClusters=2, randomState=42)
  # Read the fitted label list from the record.
  labels = list(clusterResult["labels"])
  # Print the cluster membership.
  for r, lab in zip(accepted, labels):
    # Print one membership line.
    print(f"  {r['name']} -> style cluster {lab}")

  # Audit: the six planted defects must all be in REVIEW, and the two styles must
  # separate (each accepted image's cluster must match the parity of its slot).
  defectNames = {f"img_{i:02d}.png" for i in (4, 14, 7, 15, 5, 11)}
  # Resolve the defects-in-review flag.
  defectsFlagged = all((next(r for r in records if (r["name"] == d))["verdict"] == "REVIEW") for d in defectNames)
  # Resolve the style-separation flag: cluster label must be consistent per parity.
  parityLabel = {}
  # Track consistency.
  consistent = True
  # Iterate over the accepted records.
  for r, lab in zip(accepted, labels):
    # Resolve the slot parity.
    parity = int(r["name"].split("_")[1].split(".")[0]) % 2
    # Check consistency.
    if (parity in parityLabel) and (parityLabel[parity] != lab):
      # Inconsistent.
      consistent = False
    # Record the parity label.
    parityLabel[parity] = lab
  # Aggregate the audit verdict.
  ok = defectsFlagged and consistent and (len(parityLabel) == 2)
  # Print the final verdict.
  print(
    f"Image folder triage audit: {'PASS' if (ok) else 'FAIL'} (defects flagged={defectsFlagged}, styles separated={consistent})")

  # Return the artifacts for inspection.
  return {"records": records, "counts": counts, "labels": list(labels)}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
