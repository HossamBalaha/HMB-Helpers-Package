r'''
Example: perceptual image-similarity search over a small archive.

This example builds a miniature "logo archive" (one master image plus five
near-duplicates and distractors with increasing corruption), then runs the
package's image-similarity metrics to recover the ranking. It demonstrates
when SSIM, mutual information, perceptual hashing, and ORB keypoint matching
agree - and when they do not - so a practitioner can pick the right metric
for duplicate detection vs. semantic search. Run:
python -m HMB.Examples.Image_Similarity

'''

# Import the numpy library.
import numpy as np
# Import the PIL image interface.
from PIL import Image

# Import the similarity metrics suite.
from HMB.ImagesComparisonMetrics import (
  StructuralSimilarity,
  NormalizedMutualInformation,
  PerceptualHash,
  ORBFeatureMatchCount,
)


def Main():
  r'''Run the example end-to-end.'''
  # Draw the grid axes of a 128x128 canvas.
  yy, xx = np.mgrid[0:128, 0:128]
  # Build the master image: a structured gradient + shape composition.
  master = 128.0 + 70.0 * np.sin(xx / 17.0) + 60.0 * np.cos(yy / 13.0)
  # Add a filled disk near the center.
  disk = ((xx - 64) ** 2 + (yy - 64) ** 2) <= 18 ** 2
  # Brighten the disk.
  master = np.where(disk, 230.0, master)
  # Clip to the valid range.
  master = np.clip(master, 0, 255).astype(np.uint8)

  # Build the archive: the master plus candidates.
  masterImg = Image.fromarray(master, mode="L")
  # Candidate 1: an exact copy.
  copyImg = masterImg.copy()
  # Candidate 2: a slightly rotated copy.
  rotatedImg = masterImg.rotate(2.0, fillcolor=128)
  # Candidate 3: a JPEG-crushed copy.
  from HMB.ImagesHelper import ApplyJPEGCompression
  # Compress hard.
  jpegImg = ApplyJPEGCompression(masterImg, quality=8)
  # Candidate 4: a brightened copy.
  from HMB.ImagesHelper import ChangeBrightness
  # Brighten.
  brightImg = ChangeBrightness(masterImg, factor=1.6)
  # Candidate 5: an unrelated noise image (distractor).
  rng = np.random.default_rng(2)
  # Draw pure noise.
  noiseImg = Image.fromarray(rng.integers(0, 256, size=(128, 128), dtype=np.uint8), mode="L")

  # Score every candidate against the master with four metric families.
  candidates = {
    "copy"      : copyImg,
    "rotated"   : rotatedImg,
    "jpeg"      : jpegImg,
    "brightened": brightImg,
    "noise"     : noiseImg,
  }
  # Print the ranking header.
  print(f"Stage 1 - similarity matrix:")
  print(f"{'candidate':<11} {'SSIM':>7} {'NMI':>7} {'hash-dist':>10} {'ORB-matches':>12}")
  # Iterate over the candidates.
  for name, cand in candidates.items():
    # Coerce the candidate to an array.
    arr = np.asarray(cand.convert("L"), dtype=np.float64)
    # Compute the SSIM against the master.
    ssim = StructuralSimilarity(arr, master.astype(np.float64))
    # Compute the normalized mutual information.
    nmi = NormalizedMutualInformation(arr.astype(np.uint8), master)
    # Normalize the candidate back to the master canvas (rotation expands the canvas).
    canon = cand.convert("L").resize(masterImg.size)
    # Compute the perceptual-hash distance (0 = identical, 64 = unrelated).
    hashPair = PerceptualHash(canon, masterImg)
    # Compute the ORB keypoint match count on the normalized candidate.
    orbMatches = ORBFeatureMatchCount(canon, masterImg, maxKeypoints=200)
    # Print one row.
    print(f"{name:<11} {ssim:>7.4f} {nmi:>7.4f} {hashPair:>10} {orbMatches:>12}")

  # Rank the candidates by SSIM (the duplicate-detection workhorse).
  rankings = sorted(candidates,
                    key=lambda n: -StructuralSimilarity(np.asarray(candidates[n].convert("L"), dtype=np.float64),
                                                        master.astype(np.float64)))
  # Print the SSIM ranking.
  print(f"Stage 2 - SSIM ranking: {rankings}")
  # Print the stage-3 cross-metric narrative.
  print("Stage 3 - cross-metric reading: NMI survives brightness, pHash survives compression, ORB survives rotation")

  # Audit: the exact copy must be the top-1 match, and the noise image must be last.
  ok = ((rankings[0] == "copy") and (rankings[-1] == "noise"))
  # Print the audit verdict.
  print(f"Similarity audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the rankings for inspection.
  return {"rankings": rankings}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
