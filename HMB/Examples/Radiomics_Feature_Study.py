r'''
Example: a radiomics feature study over synthetic lesion phantoms.

This example synthesizes small lesion phantoms in two tissue flavors
("homogeneous" vs. "heterogeneous/textured"), extracts the package's
hand-crafted radiomic features (first-order statistics, GLCM texture,
shape descriptors), and runs a small class-separation study: descriptive
contrast between the two flavors plus a quick single-feature ROC-style
screen. The teaching point: radiomic features must separate tissue classes
by construction of the phantom (texture features carry the planted
heterogeneity signal), and the feature vector is computed with the same
helpers a real digital-pathology pipeline would use. Run:
python -m HMB.Examples.Radiomics_Feature_Study

'''

# Import the numpy library.
import numpy as np

# Import the radiomic feature helpers.
from HMB.HandCraftedFeatures import FirstOrderFeatures2D, CalculateGLCMCooccuranceMatrix, \
  CalculateGLCMFeaturesOptimized, ShapeFeatures2D


def MakePhantom(rng, heterogeneous):
  r'''Build a 64x64 lesion phantom inside a disk mask.'''
  # Draw the grid axes.
  yy, xx = np.mgrid[0:64, 0:64]
  # Resolve the disk mask (lesion boundary).
  mask = (((xx - 32) ** 2 + (yy - 32) ** 2) <= 22 ** 2).astype(np.uint8)
  # Draw the base intensity field (tissue grey level ~ 90 + smooth ripple).
  base = 90.0 + 20.0 * np.sin(xx / 10.0) * np.cos(yy / 12.0)
  # Add tissue texture: homogeneous lesions are smooth, heterogeneous ones speckled.
  if (heterogeneous):
    # Speckle the interior strongly (planted heterogeneity signal).
    image = base + rng.normal(0, 26.0, size=(64, 64))
  else:
    # Keep the interior smooth.
    image = base + rng.normal(0, 4.0, size=(64, 64))
  # Clip to the grey-level range and quantize to 32 levels (radiomics convention).
  image = np.clip(image, 0, 255)
  # Quantize the intensity into 32 discrete levels.
  image = np.round(image / 255.0 * 31.0).astype(np.uint8)
  # Return the phantom pair.
  return image, mask


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the cohort geometry.
  numPerClass = 12
  # Resolve the RNG.
  rng = np.random.default_rng(31)

  # Build the two phantom cohorts.
  cohorts = {"homogeneous": [], "heterogeneous": []}
  # Iterate over the flavors.
  for flavor in cohorts:
    # Build the cohort.
    for i in range(numPerClass):
      # Build one phantom.
      image, mask = MakePhantom(rng, heterogeneous=(flavor == "heterogeneous"))
      # Store the phantom.
      cohorts[flavor].append((image, mask))

  # Stage 1: extract the feature vector of every phantom.
  features = []
  # Iterate over the flavors.
  for flavor in ("homogeneous", "heterogeneous"):
    # Iterate over the phantoms.
    for image, mask in cohorts[flavor]:
      # Extract the first-order statistics inside the mask (dict + histogram pair).
      first, _histogram = FirstOrderFeatures2D(image, mask, isNorm=True, ignoreZeros=True)
      # Extract the GLCM texture matrix (distance 1, angle 0).
      glcm = CalculateGLCMCooccuranceMatrix(image, d=1, theta=0, isSymmetric=True, isNorm=True, ignoreZeros=True)
      # Extract the GLCM texture features.
      texture = CalculateGLCMFeaturesOptimized(glcm)
      # Extract the shape descriptors of the mask.
      shape = ShapeFeatures2D(mask)
      # Assemble the flat feature record.
      record = {"flavor": flavor}
      # Merge the first-order payload (skip non-scalar entries).
      record.update({f"first_{k}": float(v) for k, v in first.items() if (isinstance(v, (int, float, np.floating)))})
      # Merge the texture payload.
      record.update({f"glcm_{k}": float(v) for k, v in texture.items()})
      # Merge the shape payload.
      record.update({f"shape_{k}": float(v) for k, v in shape.items()})
      # Collect the record.
      features.append(record)
  # Print the extraction summary.
  print(f"Stage 1 - extracted {len(features[0]) - 1} features per phantom over {len(features)} phantoms")

  # Stage 2: screen the features by class contrast (standardized mean difference).
  featureNames = [k for k in features[0] if (k != "flavor")]
  # Collect the per-class feature matrices.
  homo = {k: [r[k] for r in features if (r["flavor"] == "homogeneous")] for k in featureNames}
  # Collect the heterogeneous values.
  hetero = {k: [r[k] for r in features if (r["flavor"] == "heterogeneous")] for k in featureNames}
  # Compute the standardized contrast per feature.
  contrasts = {}
  # Iterate over the features.
  for k in featureNames:
    # Compute the class means.
    mHomo = float(np.mean(homo[k]))
    # Compute the heterogeneous mean.
    mHetero = float(np.mean(hetero[k]))
    # Compute the pooled std.
    sPooled = float(np.sqrt((np.var(homo[k]) + np.var(hetero[k])) / 2.0)) or 1e-12
    # Store the contrast.
    contrasts[k] = (mHetero - mHomo) / sPooled
  # Rank the features by |contrast|.
  ranked = sorted(contrasts, key=lambda k: -abs(contrasts[k]))
  # Print the top discriminative features.
  print(f"Stage 2 - top discriminative features: " + ", ".join(f"{k} ({contrasts[k]:+.2f} SD)" for k in ranked[:5]))

  # Stage 3: quick single-feature separability audit (AUC of the top feature).
  top = ranked[0]
  # Resolve the top feature's values and labels.
  vals = np.array([r[top] for r in features])
  # Resolve the binary labels (heterogeneous = 1).
  labs = np.array([1 if (r["flavor"] == "heterogeneous") else 0 for r in features])
  # Compute the rank-based AUC (Mann-Whitney U / n1n2).
  order = np.argsort(vals)
  # Resolve the ranks (with tie handling by average rank).
  ranks = np.empty(len(vals))
  # Sort the values.
  sv = vals[order]
  # Assign average ranks for ties.
  i = 0
  while (i < len(sv)):
    # Find the tie block.
    j = i
    # Extend the block.
    while ((j + 1 < len(sv)) and (sv[j + 1] == sv[i])):
      # Grow.
      j += 1
    # Assign the average rank (1-based).
    ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
    # Continue.
    i = j + 1
  # Compute the AUC.
  auc = (ranks[labs == 1].sum() - numPerClass * (numPerClass + 1) / 2.0) / (numPerClass * numPerClass)
  # Print the AUC.
  print(f"Stage 3 - AUC of '{top}' separating the flavors: {auc:.4f}")

  # Audit: the top feature must separate the flavors nearly perfectly (AUC >= 0.9),
  # and a GLCM texture feature must outrank a first-order one (the planted signal is texture).
  topIsTexture = top.startswith("glcm_")
  # Aggregate the verdict.
  ok = (auc >= 0.9) and topIsTexture
  # Print the final verdict.
  print(f"Radiomics audit: {'PASS' if (ok) else 'FAIL'} (AUC {auc:.4f}, top feature is {top})")

  # Return the artifacts for inspection.
  return {"contrasts": contrasts, "ranked": ranked[:5], "auc": auc}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
