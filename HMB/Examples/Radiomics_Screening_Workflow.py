r'''
Example: radiomics screening cohort with statistics and clustering (multi-helper).

A beginner's medical-imaging question: "I extracted radiomic features from a
cohort of lesions - which features matter, are they redundant, and do they
cluster the patients meaningfully?" This workflow chains FOUR helper
modules: synthesize a two-phenotype phantom cohort, extract first-order +
GLCM texture features with HandCraftedFeatures, screen the features with
StatisticalAnalysisHelper (Mann-Whitney per feature + correlation matrix),
and cluster the lesions with MachineLearningHelper's KMeans. The audit: the
top feature must separate the phenotypes (p < 0.01), the correlated twin
feature must be detected (|r| > 0.9), and KMeans must recover the phenotype
partition. Run: python -m HMB.Examples.Radiomics_Screening_Workflow

'''

# Import the numpy library.
import numpy as np

# Import the radiomic feature helpers.
from HMB.HandCraftedFeatures import FirstOrderFeatures2D, CalculateGLCMCooccuranceMatrix, CalculateGLCMFeaturesOptimized
# Import the KMeans clustering routine.
from HMB.MachineLearningHelper import PerformClustering
# Import the Mann-Whitney U test and the correlation helper.
from HMB.StatisticalAnalysisHelper import MannWhitneyUTest, CalculateCorrelation


def MakePhantom(rng, heterogeneous):
  r'''Build a 64x64 lesion phantom inside a disk mask (see Radiomics_Feature_Study).'''
  # Draw the grid axes.
  yy, xx = np.mgrid[0:64, 0:64]
  # Resolve the disk mask.
  mask = (((xx - 32) ** 2 + (yy - 32) ** 2) <= 22 ** 2).astype(np.uint8)
  # Draw the base intensity field.
  base = 90.0 + 20.0 * np.sin(xx / 10.0) * np.cos(yy / 12.0)
  # Branch the interior texture.
  if (heterogeneous):
    # Speckle the interior.
    image = base + rng.normal(0, 26.0, size=(64, 64))
  else:
    # Keep the interior smooth.
    image = base + rng.normal(0, 4.0, size=(64, 64))
  # Quantize to 32 grey levels.
  image = np.round(np.clip(image, 0, 255) / 255.0 * 31.0).astype(np.uint8)
  # Return the phantom pair.
  return image, mask


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the cohort geometry.
  numPerClass = 10
  # Resolve the RNG.
  rng = np.random.default_rng(41)

  # Stage 1: build the two-phenotype cohort.
  cohort = []
  # Iterate over the phenotypes.
  for phenotype in ("smooth", "textured"):
    # Iterate over the members.
    for i in range(numPerClass):
      # Build the phantom.
      image, mask = MakePhantom(rng, heterogeneous=(phenotype == "textured"))
      # Collect the member.
      cohort.append({"phenotype": phenotype, "image": image, "mask": mask})
  # Print the stage summary.
  print(f"Stage 1 - cohort built: {len(cohort)} lesions ({numPerClass} smooth, {numPerClass} textured)")

  # Stage 2: extract the feature matrix.
  for member in cohort:
    # Extract the first-order statistics.
    first, _hist = FirstOrderFeatures2D(member["image"], member["mask"], isNorm=True, ignoreZeros=True)
    # Extract the GLCM matrix.
    glcm = CalculateGLCMCooccuranceMatrix(member["image"], d=1, theta=0, isSymmetric=True, isNorm=True,
                                          ignoreZeros=True)
    # Extract the GLCM features.
    texture = CalculateGLCMFeaturesOptimized(glcm)
    # Store the scalar features of interest (energy + entropy family).
    member["features"] = {
      "first_Variance"  : float(first["Variance"]),
      "first_StdDev"    : float(first["Standard Deviation"]),
      "glcm_Entropy"    : float(texture["Entropy"]),
      "glcm_Homogeneity": float(texture["Homogeneity"]),
    }
  # Print the extraction summary.
  print(f"Stage 2 - extracted 4 features per lesion over {len(cohort)} members")

  # Stage 3: per-feature screening with Mann-Whitney U + redundancy check with correlation.
  featureNames = list(cohort[0]["features"].keys())
  # Resolve the phenotype value columns.
  smoothVals = {k: [m["features"][k] for m in cohort if (m["phenotype"] == "smooth")] for k in featureNames}
  # Resolve the textured values.
  texturedVals = {k: [m["features"][k] for m in cohort if (m["phenotype"] == "textured")] for k in featureNames}
  # Print the screening header.
  print(f"Stage 3 - feature screening (Mann-Whitney U, textured vs smooth):")
  # Collect the p-values.
  pvals = {}
  # Iterate over the features.
  for k in featureNames:
    # Run the test.
    uRes = MannWhitneyUTest(smoothVals[k], texturedVals[k], alternative="two-sided")
    # Store the p-value.
    pvals[k] = float(uRes["pValue"])
    # Print one screening row.
    print(f"  {k:<16} p={uRes['pValue']:.6f}")
  # Check redundancy: entropy pair should be strongly correlated across the cohort.
  corrRecord = CalculateCorrelation([m["features"]["glcm_Entropy"] for m in cohort],
                                    [m["features"]["glcm_Homogeneity"] for m in cohort], method="pearson")
  # Read the Pearson coefficient from the record.
  rEntropy = float(corrRecord["coefficient"])
  # Print the redundancy finding.
  print(f"  redundancy check: corr(glcm_Entropy, glcm_Homogeneity) = {rEntropy:+.3f} (p={corrRecord['pValue']:.6f})")

  # Stage 4: cluster the lesions on the two non-redundant top features.
  feats = np.array([[m["features"]["glcm_Entropy"], m["features"]["glcm_Homogeneity"]] for m in cohort])
  # Run KMeans with the expected two phenotypes.
  clusterResult = PerformClustering(feats, method="kmeans", numClusters=2, randomState=42)
  # Read the labels.
  labels = list(clusterResult["labels"])
  # Score the recovery: cluster label must be consistent per phenotype.
  mapping = {}
  # Track consistency.
  consistent = True
  # Iterate over the members.
  for m, lab in zip(cohort, labels):
    # Check consistency.
    if (m["phenotype"] in mapping) and (mapping[m["phenotype"]] != lab):
      # Inconsistent.
      consistent = False
    # Record the mapping.
    mapping[m["phenotype"]] = lab
  # Print the clustering result.
  print(f"Stage 4 - KMeans recovered the phenotype partition: {consistent} (mapping: {mapping})")

  # Audit: the top feature separates (p < 0.01), the redundancy is detected, and KMeans agrees.
  bestP = min(pvals.values())
  # Aggregate the verdict.
  ok = (bestP < 0.01) and (abs(rEntropy) > 0.9) and consistent and (len(mapping) == 2)
  # Print the final verdict.
  print(
    f"Radiomics screening audit: {'PASS' if (ok) else 'FAIL'} (best p={bestP:.6f}, redundancy |r|={abs(rEntropy):.3f}, partition recovered={consistent})")

  # Return the artifacts for inspection.
  return {"pvals": pvals, "correlation": rEntropy, "consistent": consistent}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
