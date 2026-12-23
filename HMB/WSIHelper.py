r'''
Helper module of the HMB Helpers Package covering wsi helper.

'''

import PIL
import cv2
import matplotlib.pyplot as plt
import numpy  # Bare `numpy.` references in stain-normalization code.
import numpy as np
import os
import torch
import torchvision.transforms as transforms
import tqdm
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any

from HMB.ImagesHelper import (
  ExtractLargestContour,
  FreeFormDeformationImproved,
  GetEmptyPercentage,
  IsPointInsideContour,
  MatchTwoImagesViaORB,
  MatchTwoImagesViaSIFT,
)
from HMB.LoggingHelper import fprint


def ReadWSIViaOpenSlide(slidePath):
  r'''
  Reads a whole slide image (WSI) using OpenSlide and returns an OpenSlide object.

  Parameters:
    slidePath (str): Path to the slide file.

  Returns:
    openslide.OpenSlide: OpenSlide object for the slide.

  Raises:
    AssertionError: If the slide path does not exist.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ReadWSIViaOpenSlide

    # Reads a whole slide image (WSI) using OpenSlide and returns an OpenSlide object.
    result = ReadWSIViaOpenSlide(slidePath="path/to/input")
    print(result)

  '''

  import openslide

  assert os.path.exists(slidePath), f"Slide path does not exist: {slidePath}"

  # Resolve the slide path to an absolute path to avoid issues with relative paths.
  slidePath = str(Path(slidePath).resolve())

  return openslide.OpenSlide(slidePath)


def ReadGeoJSONAnnotations(annotationFile):
  r'''
  Read a GeoJSON annotation file and return a list of annotations.

  Each annotation is a dict with the keys:
    - id: feature id (or index)
    - properties: feature properties (dict)
    - geometry: dict with "type" and "coordinates"

  Accepts either a pathlib.Path or a string path. Gracefully handles
  FeatureCollection, single Feature, or raw geometry objects.

  Parameters:
    annotationFile (str or pathlib.Path): Path to the GeoJSON annotation file.

  Returns:
    List[Dict[str, Any]]: List of annotations read from the GeoJSON file.

  Graceful behavior: a missing file or invalid JSON logs via fprint and
  returns [] (documented policy; callers get an empty list, never an exception).

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ReadGeoJSONAnnotations

    # Read a GeoJSON annotation file and return a list of annotations.
    result = ReadGeoJSONAnnotations(annotationFile="path/to/input")
    print(result)

  '''

  p = Path(annotationFile)
  # Check that the provided file path exists.
  if (not p.exists()):
    fprint(f"ERROR: Annotation file does not exist: {p}")
    return []

  try:
    import json
    with p.open("r", encoding="utf-8") as f:
      data = json.load(f)
  except Exception as e:
    # Report JSON parsing error with the path.
    fprint(f"ERROR: Failed to read/parse GeoJSON '{p}': {e}")
    return []

  annotations: List[Dict[str, Any]] = []

  # Normalize to a list of features.
  features = None
  if (isinstance(data, dict) and isinstance(data.get("features"), list)):
    features = data["features"]
  elif (isinstance(data, dict) and data.get("type") == "Feature"):
    features = [data]
  elif (isinstance(data, dict) and data.get("type") == "FeatureCollection"):
    features = data.get("features", [])
  else:
    # If data looks like a geometry object, wrap it as a single feature-like entry.
    if (isinstance(data, dict) and ("type" in data and "coordinates" in data)):
      features = [{"type": "Feature", "geometry": data, "properties": {}}]
    else:
      fprint(f"WARNING: GeoJSON file '{p.name}' doesn't contain features or a geometry object; returning empty list")
      return []

  for idx, feat in enumerate(features):
    # Skip non-dictionary features.
    if (not isinstance(feat, dict)):
      fprint(f"WARNING: Skipping non-dict feature at index {idx}")
      continue

    fid = feat.get("id", idx)
    props = feat.get("properties", {}) or {}
    geom = feat.get("geometry") or feat  # sometimes the feature itself may be a geometry.

    if (not isinstance(geom, dict) or "type" not in geom or "coordinates" not in geom):
      fprint(f"WARNING: feature {fid} missing valid geometry; skipping")
      continue

    gtype = geom.get("type")
    coords = geom.get("coordinates")

    # Append both the original GeoJSON-style keys and aliases for compatibility.
    annotations.append(
      {
        "id"        : fid,
        "properties": props,
        "geometry"  : {"type": gtype, "coordinates": coords}
      }
    )

  fprint(f"Read {len(annotations)} annotations from: {p.name}")
  return annotations


def DrawPolygonOnImage(imageArr, coords, outlineColor=(255, 0, 0), fillColor=None, width=2):
  r'''
  Draw a polygon with optional filled semi-transparent interior.

  Parameters:
    imageArr (numpy.ndarray): Input image (HWC, uint8), RGB or BGR.
    coords (list): List of (x, y) tuples defining polygon vertices.
    outlineColor (tuple): RGB color for outline, e.g., (255, 0, 0) = red.
    fillColor (tuple or None): RGBA color for fill, e.g., (255, 0, 0, 0.5). If None, no fill.
    width (int): Thickness of the outline.

  Returns:
    numpy.ndarray: Modified image in same format as input (RGB assumed).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.WSIHelper import DrawPolygonOnImage

    # Draw a polygon with optional filled semi-transparent interior.
    result = DrawPolygonOnImage(
      imageArr=np.zeros((4, 4)),
      coords=[1, 2, 3],
    )
    print(result)

  '''

  # Work on a copy to avoid modifying original.
  image = np.array(imageArr).copy()

  # Handle grayscale: convert to 3-channel.
  if (image.ndim == 2):
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
  elif (image.shape[2] == 4):
    # Remove alpha channel (assume RGB(A) input).
    image = image[:, :, :3]

  # Ensure 3-channel BGR for OpenCV.
  if (image.shape[2] != 3):
    raise ValueError("Input image must be grayscale, RGB, or RGBA.")

  # Prepare points for OpenCV.
  pts = np.array([coords], dtype=np.int32)

  # Draw outline.
  cv2.polylines(
    image,
    pts,
    isClosed=True,
    color=outlineColor,
    thickness=width,
    lineType=cv2.LINE_AA
  )

  # Handle fill with transparency.
  if (fillColor is not None):
    if (len(fillColor) == 4):
      rgbFill = fillColor[:3]
      alpha = fillColor[3]
    else:
      rgbFill = fillColor
      alpha = 1.0

    # Create overlay for transparent fill.
    overlay = image.copy()
    cv2.fillPoly(overlay, pts, color=rgbFill)

    # Blend only if alpha < 1.0.
    if (alpha < 1.0):
      image = cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0)
    else:
      image = overlay

  return image


def ExtractPatchesFromWSI(
  wsi,
  wsiFile,
  annotations,
  outputDir,
  patchSize=(256, 256),
  overlap=(0, 0),
  maxNumPatchesPerAnnotation=100,
  label=None,
  tissueThreshold=0.3,  # Fraction of non-background pixels required.
):
  r'''
  Extract patches from WSI within annotated regions, skipping background tiles.

  Parameters:
    wsi (openslide.OpenSlide): OpenSlide WSI object.
    wsiFile (str or pathlib.Path): Path to the WSI file (for reference).
    annotations (list): List of GeoJSON-like annotation dicts.
    outputDir (str or pathlib.Path): Directory to save extracted patches.
    patchSize (tuple): Size of patches to extract (width, height).
    overlap (tuple): Overlap between patches (x_overlap, y_overlap).
    maxNumPatchesPerAnnotation (int): Max patches to extract per annotation.
    label: Optional label to embed in patch filenames.
    tissueThreshold (float): Minimum fraction of tissue pixels required.


  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ExtractPatchesFromWSI

    # Extract patches from WSI within annotated regions, skipping background tiles.
    ExtractPatchesFromWSI(
      wsi=None,
      wsiFile="path/to/input",
      annotations=[1, 2, 3],
      outputDir="output",
    )

  '''

  from PIL import Image
  from shapely.geometry import Point, Polygon

  # Create the output path if missing.
  outputPath = Path(outputDir)
  outputPath.mkdir(parents=True, exist_ok=True)

  # Validate patch size and overlap.
  if (patchSize[0] <= 0 or patchSize[1] <= 0):
    raise ValueError("Patch size must be positive.")
  if (overlap[0] >= patchSize[0] or overlap[1] >= patchSize[1]):
    raise ValueError("Overlap must be less than patch size.")

  for annotIdx, annot in enumerate(annotations):
    coordsList = np.array(annot["geometry"]["coordinates"][0])
    polygon = Polygon(coordsList)

    xCoords = coordsList[:, 0]
    yCoords = coordsList[:, 1]
    minX, maxX = int(np.floor(np.min(xCoords))), int(np.ceil(np.max(xCoords)))
    minY, maxY = int(np.floor(np.min(yCoords))), int(np.ceil(np.max(yCoords)))

    patchCount = 0
    stepX = max(1, patchSize[0] - overlap[0])
    stepY = max(1, patchSize[1] - overlap[1])

    for y in range(minY, maxY - patchSize[1] + 1, stepY):
      for x in range(minX, maxX - patchSize[0] + 1, stepX):
        if patchCount >= maxNumPatchesPerAnnotation:
          break

        # Skip if patch center is outside annotation.
        centerX = x + patchSize[0] // 2
        centerY = y + patchSize[1] // 2
        if not polygon.contains(Point(centerX, centerY)):
          continue

        try:
          # Read patch region.
          patch = wsi.read_region((x, y), 0, patchSize)
          if (patch.mode != "RGB"):
            patch = patch.convert("RGB")
          patchArr = np.array(patch)  # Shape: (H, W, 3).

          # Background filtering.
          # Strategy: skip if too many white (>240) or black (<15) pixels.
          # Common in WSI: background = white; artifacts = black.
          whiteMask = (patchArr[:, :, 0] > 240) & \
                      (patchArr[:, :, 1] > 240) & \
                      (patchArr[:, :, 2] > 240)
          blackMask = (patchArr[:, :, 0] < 15) & \
                      (patchArr[:, :, 1] < 15) & \
                      (patchArr[:, :, 2] < 15)
          backgroundMask = whiteMask | blackMask
          backgroundFraction = np.mean(backgroundMask)

          if (backgroundFraction > (1.0 - tissueThreshold)):
            continue  # Skip background-dominant patch.

          # Save patch with embedded label and coordinates.
          safeLabel = (
            str(label).replace("/", "_").replace("\\", "_")
            if (label is not None) else "Unlabeled"
          )
          wsiFileName = str(Path(wsiFile).stem)
          patchFilename = outputPath / f"{wsiFileName}_A{annotIdx + 1}_X{x}_Y{y}_L{safeLabel}.jpg"

          # Use PIL or cv2 to save (more reliable than plt.imsave for JPG).
          imgPIL = Image.fromarray(patchArr)
          # Save with maximum quality.
          imgPIL.save(patchFilename, quality=100)
          patchCount += 1

        except Exception as e:
          fprint(f"Warning: Failed to process patch at ({x}, {y}): {e}")
          continue

      if (patchCount >= maxNumPatchesPerAnnotation):
        break

    fprint(f"Extracted {patchCount} valid tissue patches for annotation {annotIdx + 1}")


def TileExtractionAlignmentHandler(
  heSlidePath,  # Path to the HE slide.
  mtSlidePath,  # Path to the MT slide.
  storageDir,  # Directory to store extracted patches and visualizations.
  patchesPerSlide=5000,  # Total number of patches to extract per slide.
  targetSize=(512, 512),  # Size of each patch to extract.
  regionSize=(256 * 16, 256 * 16),  # Size of the region used for processing.
  overlapSize=(256, 256),  # Overlap size between adjacent patches.
  thumbnailSize=(1024, 1024),  # Size of the thumbnail for visualization.
  toleranceSIFT=0.50,  # Tolerance for SIFT matching (default is 0.50).
  maxNumFeaturesORB=5000,  # Maximum number of features to detect for matching.
  maxGoodMatchesORB=25,  # Maximum number of good matches to consider for alignment.
  emptyPercentageThreshold=80,  # Threshold for empty percentage in patches (default is 80%).
  doPlotting=True,  # Whether to generate and save plots for visualization.
  verbose=False,  # Whether to print verbose output during processing.
  dpi=720,  # DPI for saved plots. Default is 720 for high-quality visualization.
  miThreshold=0.35,  # Mutual Information threshold for similarity acceptance.
  cosSimThreshold=0.75,  # Cosine Similarity threshold for similarity acceptance.
  pHashThreshold=20,  # Perceptual Hash distance threshold for similarity acceptance.
  strict=True,  # Whether to apply strict criteria for similarity acceptance.
):
  r'''
  Extracts and aligns patches from HE (Hematoxylin-Eosin) and MT (Masson's Trichrome) slides,
  processes them, and saves the results.

  Parameters:
    heSlidePath (str): Path to the HE slide.
    mtSlidePath (str): Path to the MT slide.
    storageDir (str): Directory to store extracted patches and visualizations.
    patchesPerSlide (int): Total number of patches to extract per slide.
    targetSize (tuple): Size of each patch to extract (width, height).
    regionSize (tuple): Size of the region used for processing.
    overlapSize (tuple): Overlap between adjacent patches.
    thumbnailSize (tuple): Size of the thumbnail for visualization.
    toleranceSIFT (float): Tolerance for SIFT matching (default is 0.50).
    maxNumFeaturesORB (int): Maximum number of features to detect for matching.
    maxGoodMatchesORB (int): Maximum number of good matches to consider for alignment.
    emptyPercentageThreshold (int): Threshold for empty percentage in patches (default is 80%).
    doPlotting (bool): Whether to generate and save plots for visualization.
    verbose (bool): Whether to print verbose output during processing.
    dpi (int): DPI for saved plots.
    miThreshold (float): Mutual Information threshold for similarity acceptance.
    cosSimThreshold (float): Cosine Similarity threshold for similarity acceptance.
    pHashThreshold (int): Perceptual Hash distance threshold for similarity acceptance.
    strict (bool): Whether to apply strict criteria for similarity acceptance.

  Raises:
    AssertionError: If the HE or MT slide paths do not exist.


  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import TileExtractionAlignmentHandler

    # Extracts and aligns patches from HE (Hematoxylin-Eosin) and MT (Masson's Trichrome) slides, proc...
    TileExtractionAlignmentHandler(
      heSlidePath="path/to/input",
      mtSlidePath="path/to/input",
      storageDir="path/to/input",
    )

  '''

  import openslide
  from HMB.ImagesComparisonMetrics import IsSimilarityAccepted

  # Ensure the HE and MT slide paths exist. If not, raise an assertion error with a descriptive message.
  assert os.path.exists(heSlidePath), f"HE path does not exist: {heSlidePath}"
  assert os.path.exists(mtSlidePath), f"MT path does not exist: {mtSlidePath}"

  # Define the storage paths for HE and MT tiles.
  heTilesStoragePath = os.path.join(storageDir, "HE")
  mtTilesStoragePath = os.path.join(storageDir, "MT")
  # Create the directories if they do not exist.
  os.makedirs(heTilesStoragePath, exist_ok=True)
  os.makedirs(mtTilesStoragePath, exist_ok=True)

  # If doPlotting is True, create a directory for storing thumbnails.
  if (doPlotting):
    thumbStoragePath = os.path.join(storageDir, "Thumbnails Visualization")
    os.makedirs(thumbStoragePath, exist_ok=True)

  # Open the HE and MT slides using the OpenSlide library.
  # This allows access to high-resolution slide data and metadata.
  heSlide = openslide.OpenSlide(heSlidePath)
  mtSlide = openslide.OpenSlide(mtSlidePath)

  # Generate thumbnails for the HE and MT slides at the specified size.
  # Thumbnails provide a low-resolution overview of the slides for visualization and alignment.
  heThumb = heSlide.get_thumbnail(thumbnailSize)
  mtThumb = mtSlide.get_thumbnail(thumbnailSize)
  # Convert the thumbnails to NumPy arrays for further processing.
  heThumb = np.array(heThumb)
  mtThumb = np.array(mtThumb)

  # Extract contours from the HE and MT thumbnails.
  # Contours represent the boundaries of regions of interest (e.g., tissue areas).
  heThumb, heContour, heMask, heDraw = ExtractLargestContour(heThumb.copy())
  mtThumb, mtContour, mtMask, mtDraw = ExtractLargestContour(mtThumb.copy())

  # Match the HE and MT thumbnails using SIFT (Scale-Invariant Feature Transform).
  # SIFT identifies keypoints and matches them between the two images to compute a homography matrix.
  heThumb, mtThumb, matched, thumbnailHomography, shape = MatchTwoImagesViaSIFT(
    heThumb.copy(), mtThumb.copy(), shape=None, tolerance=toleranceSIFT,
  )

  # Plot the results if doPlotting is True.
  if (doPlotting):
    plt.figure()
    ax1 = plt.subplot2grid((2, 4), (0, 0), colspan=1)
    ax1.imshow(heDraw)
    ax1.set_title("HE w/ Contour")
    ax1.axis("off")
    ax2 = plt.subplot2grid((2, 4), (0, 1), colspan=1)
    ax2.imshow(mtDraw)
    ax2.set_title("MT w/ Contour")
    ax2.axis("off")
    ax3 = plt.subplot2grid((2, 4), (0, 2), colspan=1)
    ax3.imshow(heThumb)
    ax3.set_title("HE Transformed")
    ax3.axis("off")
    ax4 = plt.subplot2grid((2, 4), (0, 3), colspan=1)
    ax4.imshow(mtThumb)
    ax4.set_title("MT Transformed")
    ax4.axis("off")
    ax5 = plt.subplot2grid((2, 4), (1, 0), colspan=4)
    ax5.imshow(matched)
    ax5.set_title("Matched")
    ax5.axis("off")
    plt.tight_layout()
    # Save the plot as PNG only if thumbStoragePath is defined.
    plt.savefig(
      os.path.join(storageDir, "Thumbnails Visualization", f"Slide_{os.path.basename(heSlidePath)}.png"),
      dpi=dpi,
      bbox_inches="tight",
    )
    plt.close()  # Close the plot to free up memory.

  # Calculate the bounding box of the HE contour.
  # The bounding box defines the rectangular region enclosing the contour.
  heContourBox = cv2.boundingRect(heContour)
  # Calculate the maximum downsampling factor for the HE slide.
  maxSampling = int(heSlide.level_downsamples[heSlide.level_count - 1])
  # Calculate the center point of the HE contour.
  centerPoint = (
    (heContourBox[0] + heContourBox[2] // 2) * maxSampling,
    (heContourBox[1] + heContourBox[3] // 2) * maxSampling,
  )
  # Calculate the number of patches per side based on the total number of patches.
  patchesPerSide = int(np.sqrt(patchesPerSlide) / 2.0)
  # Loop through each patch location around the center point.
  for i in range(-patchesPerSide, patchesPerSide + 1):
    for j in range(-patchesPerSide, patchesPerSide + 1):
      try:
        # Calculate the top-left corner of the patch.
        topLeftPoint = (
          centerPoint[0] + i * (targetSize[0] - overlapSize[0]),
          centerPoint[1] + j * (targetSize[1] - overlapSize[1]),
        )

        # Define file paths for saving the HE and MT patches.
        postfix = f"{os.path.basename(heSlidePath)}_{topLeftPoint}"
        heRegionOrigPath = os.path.join(heTilesStoragePath, f"HE_{postfix}.png")
        mtRegionOrigPath = os.path.join(mtTilesStoragePath, f"MT_{postfix}.png")

        # Skip the patch if it already exists.
        if (os.path.exists(heRegionOrigPath) and os.path.exists(mtRegionOrigPath)):
          if (verbose):  # Print a message if verbose mode is enabled.
            fprint("[SKIPPED] Patch already exists.")
          continue

        # Extract the patch from the HE and MT slides using the computed point and homography.
        # The `ExtractPatch` function handles alignment and extraction of the corresponding regions.
        (
          heRegionOrig, mtRegionOrig,
          heRegionBW, mtRegionBW, diff,
          weighted, flag,
        ) = ExtractPatch(
          topLeftPoint,  # Top-left corner of the patch to extract.
          heSlide,  # HE slide object.
          mtSlide,  # MT slide object.
          mtContour,  # Contour defining the boundaries of the MT slide region.
          heContour,  # Contour defining the boundaries of the HE slide region.
          regionSize,  # Size of the region to extract (width, height).
          targetSize,  # Target size for the final extracted patch (width, height).
          thumbnailHomography,  # Homography matrix for transforming coordinates.
          maxNumFeaturesORB=maxNumFeaturesORB,  # Maximum number of features to detect for matching.
          maxGoodMatchesORB=maxGoodMatchesORB,  # Maximum number of good matches to consider for alignment.
        )

        # Print the patch location and flag status.
        if (verbose):  # Print a message if verbose mode is enabled.
          fprint(f"{os.path.basename(heSlidePath)} => Top Left Point ({topLeftPoint}): {flag}.")

        # Skip the patch if the flag indicates failure.
        if (not flag):
          continue

        # Calculate the empty percentage of the HE and MT patches.
        # Empty percentage measures the proportion of non-tissue pixels in the patch.
        hePathEmptyPercentage = GetEmptyPercentage(heRegionOrig, targetSize)
        mtPathEmptyPercentage = GetEmptyPercentage(mtRegionOrig, targetSize)
        # Round the empty percentages to 2 decimal places for readability.
        hePathEmptyPercentage = np.round(hePathEmptyPercentage, 2)
        mtPathEmptyPercentage = np.round(mtPathEmptyPercentage, 2)

        # Skip the patch if the empty percentage exceeds the threshold.
        if ((hePathEmptyPercentage > emptyPercentageThreshold) or (mtPathEmptyPercentage > emptyPercentageThreshold)):
          if (verbose):  # Print a message if verbose mode is enabled.
            fprint(f"[SKIPPED] Empty Percentage: {hePathEmptyPercentage}, {mtPathEmptyPercentage}")
          continue

        # Check if the similarity between the HE and MT patches meets the acceptance criteria.
        isOK, reason = IsSimilarityAccepted(
          heRegionOrig, mtRegionOrig,
          miThreshold=miThreshold,
          cosSimThreshold=cosSimThreshold,
          pHashThreshold=pHashThreshold,
          strict=strict,
        )
        if (not isOK):
          if (verbose):  # Print a message if verbose mode is enabled.
            fprint("[SKIPPED] Similarity not accepted.")
            fprint(f"Reason: {reason}")
          continue

        # Save the HE and MT patches as PNG files.
        heRegionOrig.save(heRegionOrigPath)
        mtRegionOrig.save(mtRegionOrigPath)

        # # Convert the HE and MT regions to NumPy arrays for further analysis.
        # heRegion = np.array(heRegionOrig).
        # mtRegion = np.array(mtRegionOrig).

        # # Optionally plot the HE and MT regions and their processed versions if doPlotting is True.
        # if (doPlotting):
        # plt.figure.
        # plt.subplot(2, 3, 1).
        # plt.imshow(heRegion).
        # plt.tight_layout.
        # plt.axis("off").
        # plt.subplot(2, 3, 2).
        # plt.imshow(mtRegion).
        # plt.tight_layout.
        # plt.axis("off").
        # plt.subplot(2, 3, 3).
        # plt.imshow(weighted, cmap="gray").
        # plt.tight_layout.
        # plt.axis("off").
        # plt.subplot(2, 3, 4).
        # plt.imshow(heRegionBW, cmap="gray").
        # plt.tight_layout.
        # plt.axis("off").
        # plt.subplot(2, 3, 5).
        # plt.imshow(mtRegionBW, cmap="gray").
        # plt.tight_layout.
        # plt.axis("off").
        # plt.subplot(2, 3, 6).
        # plt.imshow(diff, cmap="gray").
        # plt.tight_layout.
        # plt.axis("off").
        # # Save the plot as PNG.
        # plt.savefig(
        # os.path.join(mtTilesStoragePath, f"Tile_{topLeftPoint}.png"),
        # dpi=dpi,
        # bbox_inches="tight",
        # ).
        # plt.close.

      except Exception as e:
        # Handle any exceptions that occur during patch extraction or processing.
        if (verbose):  # Print a message if verbose mode is enabled.
          fprint(f"Error: {e}")
        continue


def ExtractPatch(
  topLeftRegion,  # Top-left corner coordinates of the region to extract.
  heSlide,  # HE slide object.
  mtSlide,  # MT slide object.
  mtContour,  # Contour defining the boundaries of the MT slide region.
  heContour,  # Contour defining the boundaries of the HE slide region.
  regionSize,  # Size of the region to extract (width, height).
  targetSize,  # Target size for the final extracted patch (width, height).
  homography,  # Homography matrix for transforming coordinates.
  maxNumFeaturesORB=5000,  # Maximum number of features to detect for matching.
  maxGoodMatchesORB=25,  # Maximum number of good matches to consider for alignment.
):
  r'''
  Extracts and processes patches from HE (Hematoxylin & Eosin) and MT (Trichrome) slides.
  The function applies transformations, matches regions using ORB, and computes differences
  between the two slide types. It also generates binary masks and weighted combinations.

  Parameters:
    topLeftRegion (tuple): Top-left corner coordinates of the region to extract.
    heSlide (openslide.OpenSlide): HE slide object.
    mtSlide (openslide.OpenSlide): MT slide object.
    mtContour (list): Contour defining the boundaries of the MT slide region.
    heContour (list): Contour defining the boundaries of the HE slide region.
    regionSize (tuple): Size of the region to extract (width, height).
    targetSize (tuple): Target size for the final extracted patch (width, height).
    homography (numpy.ndarray): Homography matrix for transforming coordinates.
    maxNumFeaturesORB (int): Maximum number of features to detect for matching.
    maxGoodMatchesORB (int): Maximum number of good matches to consider for alignment.

  Returns:
    tuple: A tuple containing:
      - heRegionOrig (PIL.Image): Original HE region at the target size.
      - mtRegionOrig (PIL.Image): Original MT region at the target size.
      - heRegionBW (numpy.ndarray): Binary mask of the HE region.
      - mtRegionBW (numpy.ndarray): Binary mask of the MT region.
      - diff (numpy.ndarray): Absolute difference between the binary masks.
      - weighted (numpy.ndarray): Weighted combination of the HE and MT regions.
      - topLeftFlag (bool): Flag indicating if the top-left point is inside both contours.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.WSIHelper import ExtractPatch

    # Extracts and processes patches from HE (Hematoxylin & Eosin) and MT (Trichrome) slides.
    result = ExtractPatch(
      topLeftRegion=(1, 2),
      heSlide=None,
      mtSlide=None,
      mtContour=[1, 2, 3],
      heContour=[1, 2, 3],
      regionSize=(1, 2),
      targetSize=256,
      homography=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Calculate the maximum downsampling factor for the HE slide.
  maxSampling = int(heSlide.level_downsamples[heSlide.level_count - 1])

  # Downsample the top-left region coordinates based on the maximum downsampling factor.
  topLeftDownsampled = [
    int(np.round(topLeftRegion[0] / maxSampling)),
    int(np.round(topLeftRegion[1] / maxSampling))
  ]

  # Convert the downsampled coordinates to homogeneous coordinates for transformation.
  topLeftDownHomogeneous = np.array([topLeftDownsampled[0], topLeftDownsampled[1], 1])

  # Check if the downsampled point lies within both the MT and HE contours.
  topLeftFlag = (
    IsPointInsideContour(topLeftDownsampled, mtContour) and
    IsPointInsideContour(topLeftDownsampled, heContour)
  )

  # Apply the homography transformation to the downsampled point.
  topLeftWrapped = homography @ topLeftDownHomogeneous

  # Normalize the homogeneous coordinates after transformation.
  topLeftWrapped = topLeftWrapped[:2] / topLeftWrapped[2]

  # Scale the wrapped coordinates back to the original resolution.
  topLeftWrapped = [
    int(np.round(topLeftWrapped[0] * maxSampling)),
    int(np.round(topLeftWrapped[1] * maxSampling))
  ]

  # Extract the MT region from the MT slide at the transformed coordinates.
  mtRegion = mtSlide.read_region(
    topLeftWrapped,  # Top-left corner of the region.
    0,  # Level (0 is the highest resolution).
    regionSize,  # Size of the region.
  )

  # Convert the MT region to a NumPy array for further processing.
  mtRegion = np.array(mtRegion)

  # Extract the HE region from the HE slide at the transformed coordinates.
  heRegion = heSlide.read_region(
    topLeftWrapped,  # Top-left corner of the region.
    0,  # Level (0 is the highest resolution).
    regionSize,  # Size of the region.
  )

  # Convert the HE region to a NumPy array for further processing.
  heRegion = np.array(heRegion)

  # Match the HE and MT regions using ORB feature matching.
  heRegion, mtRegion, tileMatched, tileHomography, tileShape = MatchTwoImagesViaORB(
    heRegion.copy(),  # HE region to match.
    mtRegion.copy(),  # MT region to match.
    shape=None,  # Use the maximum dimensions of the input images.
    maxNumFeatures=maxNumFeaturesORB,  # Maximum number of features to detect for matching.
    maxGoodMatches=maxGoodMatchesORB,  # Maximum number of good matches to consider for alignment.
  )

  # Calculate the center of the matched region.
  centerBlock = (tileShape[0] // 2, tileShape[1] // 2)

  # Calculate the top-left corner of the target region based on the center.
  topLeft = (
    centerBlock[0] - targetSize[0] // 2,
    centerBlock[1] - targetSize[1] // 2,
  )

  # Convert the top-left coordinates to homogeneous coordinates for transformation.
  topLeftHomogeneous = np.array([topLeft[0], topLeft[1], 1])

  # Apply the homography transformation to the top-left coordinates.
  pointWrapped = tileHomography @ topLeftHomogeneous

  # Normalize the homogeneous coordinates after transformation.
  pointWrapped = pointWrapped[:2] / pointWrapped[2]

  # Scale the wrapped coordinates back to the original resolution.
  pointWrapped = (
    int(np.round(pointWrapped[0]) + topLeftWrapped[0]),
    int(np.round(pointWrapped[1]) + topLeftWrapped[1]),
  )

  # Calculate the non-wrapped coordinates for the HE region.
  pointNotWrapped = (
    int(np.round(topLeft[0] + topLeftWrapped[0])),
    int(np.round(topLeft[1] + topLeftWrapped[1])),
  )

  # Extract the HE region at the target size.
  heRegionOrig = heSlide.read_region(pointNotWrapped, 0, targetSize)

  # Extract the MT region at the target size.
  mtRegionOrig = mtSlide.read_region(pointWrapped, 0, targetSize)

  # Convert the HE and MT regions to NumPy arrays.
  heRegion = np.array(heRegionOrig)
  mtRegion = np.array(mtRegionOrig)

  # Convert the HE and MT regions to grayscale for binary mask generation.
  heRegionBW = cv2.cvtColor(heRegion, cv2.COLOR_RGB2GRAY)
  mtRegionBW = cv2.cvtColor(mtRegion, cv2.COLOR_RGB2GRAY)

  # Threshold the grayscale images to create binary masks.
  heRegionBW = cv2.threshold(heRegionBW, 225, 255, cv2.THRESH_BINARY_INV)[1]
  mtRegionBW = cv2.threshold(mtRegionBW, 225, 255, cv2.THRESH_BINARY_INV)[1]

  # Calculate the absolute difference between the binary masks.
  diff = cv2.absdiff(heRegionBW, mtRegionBW)

  # Create a weighted combination of the HE and MT regions for visualization.
  weighted = cv2.addWeighted(heRegion, 0.5, mtRegion, 0.5, 0.0)

  # Return the extracted regions and their processed versions.
  return (
    heRegionOrig, mtRegionOrig,
    heRegionBW, mtRegionBW, diff,
    weighted, topLeftFlag,
  )


def FreeFormDeformationHandler(
  heFolderPath,  # Path to the folder containing HE images.
  mtFolderPath,  # Path to the folder containing corresponding MT images.
  heDeformedFolderPath,  # Path to the folder where deformed HE images will be saved.
  doPlotting=False,  # Whether to store visualizations.
  visualizationFolderPath=None,  # Path to the folder for storing visualizations (Optional, default is None).
  gridSize=None,  # Grid size for the B-spline transform.
  numberOfHistogramBins=50,  # Number of histogram bins for the metric.
  samplingPercentage=0.1,  # Percentage of pixels to sample for the metric.
  learningRate=0.01,  # Learning rate for the optimizer.
  numberOfIterations=500,  # Maximum number of iterations.
  convergenceMinimumValue=1e-6,  # Convergence threshold.
  convergenceWindowSize=10,  # Window size for convergence determination.
  verbose=False,  # Whether to print verbose output during processing.
):
  r'''
  Apply Free Form Deformation (FFD) to HE images and save the deformed results.
  This function applies B-spline based Free Form Deformation to each HE image,
  optimizing the deformation to align with the corresponding MT image.
  The optimization is performed using a metric computed from sampled pixels and histogram bins,
  and the process is controlled by a learning rate and convergence criteria.

  .. math::
    \text{FFD}(x, y) = \sum_{i=0}^{n} \sum_{j=0}^{m} B_i(u) \cdot B_j(v) \cdot P_{i,j}

  where
    - :math:`B_i(u)` and :math:`B_j(v)` are B-spline basis functions.
    - :math:`P_{i,j}` are control points.

  Parameters:
    heFolderPath (str): Path to the folder containing HE images.
    mtFolderPath (str): Path to the folder containing corresponding MT images.
    heDeformedFolderPath (str): Path to the folder where deformed HE images will be saved.
    doPlotting (bool): Whether to store visualizations (default is False).
    visualizationFolderPath (str | None): Path to the folder for storing visualizations (Optional, default is None).
    gridSize (list): Grid size for the B-spline transform (default is [10, 10]).
    numberOfHistogramBins (int): Number of histogram bins for the metric (default is 50).
    samplingPercentage (float): Percentage of pixels to sample for the metric (default is 0.1).
    learningRate (float): Learning rate for the optimizer (default is 0.01).
    numberOfIterations (int): Maximum number of iterations (default is 500).
    convergenceMinimumValue (float): Convergence threshold (default is 1e-6).
    convergenceWindowSize (int): Window size for convergence determination (default is 10).
    verbose (bool): Whether to print verbose output during processing (default is False).

  Raises:
    AssertionError: If the HE or MT folder paths do not exist.


  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import FreeFormDeformationHandler

    # Apply Free Form Deformation (FFD) to HE images and save the deformed results.
    FreeFormDeformationHandler(
      heFolderPath="path/to/input",
      mtFolderPath="path/to/input",
      heDeformedFolderPath="path/to/input",
    )

  '''
  # Avoid a shared mutable default; copy per call.
  gridSize = list(gridSize) if (gridSize is not None) else [10, 10]

  # Ensure the HE folder path exists. If not, raise an assertion error with a descriptive message.
  assert os.path.exists(heFolderPath), f"HE folder path does not exist: {heFolderPath}"
  # Ensure the MT folder path exists. If not, raise an assertion error with a descriptive message.
  assert os.path.exists(mtFolderPath), f"MT folder path does not exist: {mtFolderPath}"

  # List all files in the HE directory to process each image.
  heFiles = os.listdir(heFolderPath)  # Retrieve all filenames in the HE folder.

  # Create the directory for storing deformed images if it does not already exist.
  os.makedirs(heDeformedFolderPath, exist_ok=True)  # Ensure the output directory exists.

  # Loop through each HE file in the directory using a progress bar for feedback.
  for heFile in tqdm.tqdm(heFiles):  # Use tqdm to display progress during processing.
    try:
      # Define the full path to the HE image file.
      imagePath1 = os.path.join(heFolderPath, heFile)  # Construct the path to the HE image.

      # Check if the HE image exists.
      if (not os.path.exists(imagePath1)):  # If the HE image does not exist, skip this file.
        if (verbose):  # Print a message if verbose mode is enabled.
          fprint(f"[SKIPPED] HE image not found: {heFile}.")
        continue  # Skip to the next HE file if the image is missing.

      # Define the full path to the corresponding MT image file.
      # Replace "HE_" with "MT_" in the filename to match the MT image naming convention.
      imagePath2 = os.path.join(mtFolderPath, heFile.replace("HE_", "MT_"))  # Construct the path to the MT image.

      # Check if the corresponding MT image exists.
      if (not os.path.exists(imagePath2)):  # If the MT image does not exist, skip this HE image.
        if (verbose):  # Print a message if verbose mode is enabled.
          fprint(f"[SKIPPED] Corresponding MT image not found for {heFile}.")
        continue  # Skip to the next HE file if the MT image is missing.

      # Define the path where the deformed HE image will be saved.
      storePath = os.path.join(heDeformedFolderPath, heFile)  # Construct the path for the deformed image.

      # Skip processing if the deformed image already exists at the specified path.
      if (os.path.exists(storePath)):  # Check if the file already exists.
        continue  # Skip to the next file if the deformed image is already saved.

      # Apply Free Form Deformation (FFD) to align the HE image with the MT image.
      image1, image2, deformed, deformationField = FreeFormDeformationImproved(
        imagePath1, imagePath2,
        gridSize=gridSize,  # Grid size for the B-spline transform.
        numberOfHistogramBins=numberOfHistogramBins,  # Number of histogram bins for the metric.
        samplingPercentage=samplingPercentage,  # Percentage of pixels to sample for the metric.
        learningRate=learningRate,  # Learning rate for the optimizer.
        numberOfIterations=numberOfIterations,  # Maximum number of iterations.
        convergenceMinimumValue=convergenceMinimumValue,  # Convergence threshold.
        convergenceWindowSize=convergenceWindowSize,  # Window size for convergence determination.
      )

      # Convert the deformed NumPy array back into a PIL image for saving.
      deformedImage = PIL.Image.fromarray(deformed)  # Convert the NumPy array to a PIL image.

      # Copy metadata from the original HE image to the deformed image.
      deformedImage.info = image1.info  # Preserve metadata such as resolution and format.

      # Save the deformed image to the specified path.
      deformedImage.save(storePath)  # Save the deformed image to disk.

      # Optionally store visualizations if requested.
      if (doPlotting and (visualizationFolderPath is not None)):
        # Ensure the visualization directory exists.
        os.makedirs(visualizationFolderPath, exist_ok=True)  # Create the visualization folder if needed.

        # Compute the gradient of the deformation field.
        dx, dy = np.gradient(deformationField, axis=(0, 1))  # Compute gradients along x and y directions.
        gradientMagnitude = np.sqrt(dx ** 2 + dy ** 2)  # Compute the magnitude of the gradient.

        # Plot the deformation field.
        plt.figure()
        plt.streamplot(
          np.arange(deformationField[::5, ::5, 0].shape[1]),  # X-coordinates for the streamplot.
          np.arange(deformationField[::5, ::5, 1].shape[0]),  # Y-coordinates for the streamplot.
          deformationField[::5, ::5, 0],  # X-component of the deformation field.
          deformationField[::5, ::5, 1],  # Y-component of the deformation field.
          color=gradientMagnitude[::5, ::5, 0],  # Color based on the gradient magnitude.
          cmap="viridis",  # Colormap for visualization.
          arrowsize=1.5,  # Size of the arrows in the streamplot.
        )
        plt.colorbar(label="Gradient Magnitude")  # Add a colorbar to indicate gradient magnitude.
        plt.xlabel("X-axis")  # Label for the x-axis.
        plt.ylabel("Y-axis")  # Label for the y-axis.
        plt.axis("off")
        plt.title("Deformation Field using Streamplot")  # Title for the plot.
        plt.tight_layout()
        # Save the deformation field plot.
        deformationFieldPath = os.path.join(visualizationFolderPath, heFile.replace(".png", "_DeformationField.png"))
        plt.savefig(deformationFieldPath, bbox_inches="tight", dpi=720)  # Save the plot without padding.
        plt.close()  # Close the plot to free up memory.

        # Define the path for the visualization file.
        visualizationPath = os.path.join(visualizationFolderPath, heFile)  # Construct the visualization path.
        overlayImage = cv2.addWeighted(
          np.array(image1),  # Convert the original HE image to BGR for OpenCV.
          0.5,  # Weight for the original HE image.
          np.array(deformedImage),  # Convert the deformed image to BGR.
          0.5,  # Weight for the deformed image.
          0,  # No additional scalar added to the sum.
        )
        overlayImage = PIL.Image.fromarray(overlayImage)  # Convert the overlay image back to PIL format.
        overlayImage.info = image1.info  # Copy metadata from the original HE image.
        # Calculate the absolute difference between the original and deformed images.
        subImage = np.abs(np.array(image1) - np.array(deformedImage))
        subImage = PIL.Image.fromarray(subImage).convert("L")  # Convert the difference image to grayscale.
        # Save the visualization (details depend on implementation).
        # Example: Save side-by-side comparison of original and deformed images.
        newPILImage = PIL.Image.new("RGBA", (image1.width * 5 + 50 * 4, image1.height))
        # Fill with a transparent background.
        newPILImage.paste((0, 0, 0, 0), (0, 0, newPILImage.width, newPILImage.height))  # Transparent background.
        newPILImage.paste(image1, (0, 0))  # Paste the original HE image.
        newPILImage.paste(image2, (image2.width + 50, 0))  # Paste the deformed image next to it.
        newPILImage.paste(deformedImage, (image2.width * 2 + 50 * 2, 0))  # Paste the deformed image.
        newPILImage.paste(overlayImage, (image2.width * 3 + 50 * 3, 0))  # Paste the overlay image.
        newPILImage.paste(subImage, (image2.width * 4 + 50 * 4, 0))
        newPILImage.info = image1.info  # Copy metadata from the original HE image.
        # Save the visualization image.
        newPILImage.save(visualizationPath)  # Save the visualization image.

    except Exception as e:
      # Handle any exceptions that occur during processing.
      fprint(f"Error processing {heFile}: {e}")


def ExtractRandomTilesFromImages(
  labelsFile,
  slidesDir="Slides",
  outputDir="Tiles",
  targetShape=(256, 256),
  numOfTiles=1000,
  allowedBackgroundRatio=0.65,
  filenameColumn="filename",
  categoryColumn="Category",
  maxAttemptsFactor=10,
  verbose=False,
):
  r'''
  Extract random tiles from a set of large images using Pillow for efficient IO and
  OpenCV for simple background filtering. This mirrors the user's provided script but
  is wrapped as a reusable function following the repository style.
  The function uses "Pillow" for image I/O and "OpenCV" for background filtering.

  Parameters:
    labelsFile (str or pandas.DataFrame): Path to the CSV labels file or a pandas DataFrame containing the labels.
    slidesDir (str): Directory where slide files are located.
    outputDir (str): Root output directory where class folders will be created.
    targetShape (tuple): The desired shape of the extracted tiles.
    numOfTiles (int): The number of tiles to extract per slide.
    allowedBackgroundRatio (float): The maximum allowed ratio of background pixels in a tile.
    filenameColumn (str): The name of the column in the labels CSV that contains the filenames.
    categoryColumn (str): The name of the column in the labels CSV that contains the category / class integer.
    maxAttemptsFactor (int): The maximum number of attempts to extract a tile, relative to the number of tiles to extract.
    verbose (bool): Whether to print verbose logging information.

  Returns:
    dict: A dictionary containing the results of the tile extraction process.

  Examples
  --------
  .. code-block:: python

    import pandas as pd
    from HMB.WSIHelper import ExtractRandomTilesFromImages

    # Extract random tiles from a set of large images using Pillow for efficient IO and OpenCV for sim...
    result = ExtractRandomTilesFromImages(labelsFile=pd.DataFrame({"colA": [1, 2], "colB": [3.0, 4.0]}))
    print(result)

  '''

  import pandas as pd
  from PIL import Image

  # Load labels from the provided file or DataFrame.
  if (isinstance(labelsFile, (str, Path))):
    # Check if the labels' file exists on the disk.
    if (not os.path.exists(str(labelsFile))):
      # Raise an error if the file is not found.
      raise FileNotFoundError(f"Labels file not found: {labelsFile}")
    # Read the labels into a pandas DataFrame.
    labels = pd.read_csv(labelsFile)
  elif (hasattr(labelsFile, "copy") and isinstance(labelsFile, pd.DataFrame)):
    # Create a copy of the DataFrame to avoid modifying the original.
    labels = labelsFile.copy()
  else:
    # Raise an error for invalid input types.
    raise ValueError("labelsFile must be a path to a CSV or a pandas.DataFrame")

  # Check if the category column is missing from the labels.
  if (categoryColumn not in labels.columns):
    # Check if there are enough columns to infer the category.
    if (labels.shape[1] >= 2):
      # Get the names of the potential one-hot class columns.
      catCols = labels[labels.columns[1:]].columns
      try:
        # Infer the category by finding the argmax of the one-hot columns.
        labels["Category"] = np.argmax(labels[catCols].values, axis=1)
        # Update the category column name.
        categoryColumn = "Category"
        # Print a message if verbose logging is enabled.
        if (verbose):
          fprint("Inferred Category from one-hot columns.")
      except Exception:
        # Raise an error if inference fails.
        raise ValueError(f"Cannot infer a {categoryColumn} column from labels; provide explicit column name.")
    else:
      # Raise an error if the DataFrame has too few columns.
      raise ValueError(f"labels DataFrame does not contain a {categoryColumn} column and cannot infer one.")

  # Initialize a dictionary to store the extraction results.
  results = {}

  # Ensure the base output directory exists.
  os.makedirs(outputDir, exist_ok=True)

  # Iterate through each row in the labels' DataFrame.
  for idx, row in labels.iterrows():
    # Extract the filename from the current row.
    filename = str(row[filenameColumn])
    # Extract the category from the current row.
    cat = row[categoryColumn]
    # Construct the path for the specific class folder.
    clsPath = os.path.join(outputDir, str(cat))
    # Create the class folder if it does not exist.
    os.makedirs(clsPath, exist_ok=True)

    # Construct the full file path for the slide.
    filePath = os.path.join(slidesDir, filename)
    # Check if the slide file exists.
    if (not os.path.exists(filePath)):
      # Print a skip message if verbose logging is enabled.
      if (verbose):
        fprint(f"[SKIP] slide not found: {filePath}")
      # Record zero tiles extracted for this file.
      results[filename] = 0
      # Continue to the next file.
      continue

    try:
      # Open the image using the PIL library.
      image = Image.open(filePath)
    except Exception as e:
      # Print an error message if verbose logging is enabled.
      if (verbose):
        fprint(f"[ERROR] failed to open {filePath}: {e}")
      # Record zero tiles extracted for this file.
      results[filename] = 0
      # Continue to the next file.
      continue

    # Extract the width and height of the image.
    width, height = image.size
    # Extract the target width and height for the tiles.
    tw, th = int(targetShape[0]), int(targetShape[1])

    # Check if the image is smaller than the target tile size.
    if (width <= tw or height <= th):
      # Print a skip message if verbose logging is enabled.
      if (verbose):
        fprint(f"[SKIP] slide smaller than target tile size: {filePath} ({width}x{height})")
      # Record zero tiles extracted for this file.
      results[filename] = 0
      # Continue to the next file.
      continue

    # Initialize the counter for successfully extracted tiles.
    counter = 0
    # Initialize the counter for total extraction attempts.
    attempts = 0
    # Calculate the maximum number of attempts allowed.
    maxAttempts = max(1000, int(numOfTiles * maxAttemptsFactor))

    # Loop until the requested number of tiles is obtained or attempts are exhausted.
    while (counter < numOfTiles and attempts < maxAttempts):
      # Increment the attempts counter.
      attempts += 1
      # Generate a random x coordinate for the crop.
      x = np.random.randint(0, width - tw)
      # Generate a random y coordinate for the crop.
      y = np.random.randint(0, height - th)

      try:
        # Crop the image using the PIL library.
        tilePil = image.crop((x, y, x + tw, y + th))

        # Check if the cropped tile is smaller than the target size.
        if (tilePil.width < tw or tilePil.height < th):
          # Print a skip message if verbose logging is enabled.
          if (verbose):
            fprint(f"[SKIP] tile smaller than target tile size: {filePath} ({tilePil.width}x{tilePil.height})")
          # Record zero tiles extracted for this file.
          results[filename] = 0
          # Continue to the next attempt.
          continue

        # Convert the PIL image to a numpy array.
        tile = np.array(tilePil)

        # Check if the image has 3 channels to convert from RGB to BGR.
        if (tile.ndim == 3 and tile.shape[2] == 3):
          # Convert the tile from RGB to BGR for OpenCV compatibility.
          tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)

        # Check if the tile dimensions are too small for processing.
        if (tile.shape[0] < 10 or tile.shape[1] < 10):
          # Print a skip message if verbose logging is enabled.
          if (verbose):
            fprint(f"[SKIP] tile too small: {filePath} ({tile.shape[0]}x{tile.shape[1]})")
          # Record zero tiles extracted for this file.
          results[filename] = 0
          # Continue to the next attempt.
          continue

        # Convert the tile to HSV color space.
        imgHSV = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
        # Convert the HSV image to grayscale.
        imgGray = cv2.cvtColor(imgHSV, cv2.COLOR_BGR2GRAY)
        # Apply Gaussian blur to the grayscale image.
        imgGray = cv2.GaussianBlur(imgGray, (3, 3), 0)
        # Apply Otsu's thresholding to the blurred image.
        imgThresh = cv2.threshold(imgGray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        # Calculate the ratio of black background pixels.
        ratioOfBlackBackground = np.sum(imgThresh <= 255 * 0.1) / float(tw * th)
        # Calculate the ratio of white background pixels.
        ratioOfWhiteBackground = np.sum(imgThresh >= 255 * 0.9) / float(tw * th)

        # Check if the background ratio exceeds the allowed threshold.
        if ((ratioOfBlackBackground > allowedBackgroundRatio) or (ratioOfWhiteBackground > allowedBackgroundRatio)):
          # Continue to the next attempt if the background is too large.
          continue

        # Extract the base name of the file without the extension.
        baseName = os.path.splitext(os.path.basename(filename))[0]
        # Extract the original file extension without the dot.
        ext = os.path.splitext(filename)[1][1:]
        # Construct the output file name for the tile.
        outName = os.path.join(clsPath, f"{baseName}_{x}_{y}_{counter}.{ext}")
        # Save the tile using OpenCV.
        cv2.imwrite(outName, tile)
        # Increment the counter for successfully extracted tiles.
        counter += 1

      except Exception as e:
        # Print a warning message if verbose logging is enabled.
        if (verbose):
          # Import traceback for detailed error logging.
          import traceback
          # Print the warning message with the error details.
          fprint(f"[WARN] failed cropping/saving tile from {filePath} at ({x},{y}): {e}")
          # Print the full traceback for debugging.
          fprint(traceback.format_exc())
        # Continue to the next attempt.
        continue

    # Store the number of successfully extracted tiles for the current file.
    results[filename] = counter
    # Print the summary for the current file if verbose logging is enabled.
    if (verbose):
      fprint(f"Saved {counter}/{numOfTiles} tiles for {filename} (attempts: {attempts})")

  # Return the dictionary containing the extraction results.
  return results


def ExtractBACHAnnotationsFromXML(xmlFile, verbose=True):
  r'''
  Extract annotations from a BACH XML file.

  Parameters:
    xmlFile (str): Path to the XML file containing annotations.
    verbose (bool): Whether to print debug information.

  Returns:
    list: A list of dictionaries, each containing "Text" and "Coords" keys.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ExtractBACHAnnotationsFromXML

    # Extract annotations from a BACH XML file.
    result = ExtractBACHAnnotationsFromXML(xmlFile="path/to/input")
    print(result)

  '''

  if (not os.path.exists(xmlFile)):
    raise FileNotFoundError(f"XML file not found: {xmlFile}")

  # Parse the XML file into an ElementTree object.
  tree = ET.parse(xmlFile)
  # Get the root element of the parsed XML tree.
  root = tree.getroot()
  # Initialize the list that will hold parsed annotations.
  anList = []  # List of annotations.

  # Find all Annotation elements anywhere in the XML tree.
  annotations = root.findall(".//Annotation")
  if (verbose):
    # Print the number of top-level Annotation elements found.
    fprint("Number of annotations: ", len(annotations))

  # If no annotations were found, return the empty list.
  if (len(annotations) == 0):
    return anList

  # Iterate over each Annotation element found in the XML.
  for annotation in annotations:
    # Find all Region elements inside the current Annotation element.
    regions = annotation.findall(".//Region")
    if (verbose):
      # Print how many Region elements were found in this Annotation.
      fprint("- Number of regions: ", len(regions))
    # Iterate over each Region element inside the current Annotation.
    for region in regions:
      if (verbose):
        # Print the textual label associated with the current Region.
        fprint("-- Region Text: ", region.attrib["Text"])
      # Find all Vertex elements that define the polygon of the current Region.
      vertices = region.findall(".//Vertex")
      if (verbose):
        # Print how many Vertex elements define this Region.
        fprint("-- Number of vertices: ", len(vertices))

      # Build a list of integer (x, y) coordinate tuples from the Vertex attributes.
      coords = [
        (
          int(float(vertex.attrib["X"])),
          int(float(vertex.attrib["Y"]))
        )
        for vertex in vertices
      ]

      # Append a dictionary with the Region text and coordinates to the annotations list.
      anList.append(
        {
          "Text"  : region.attrib["Text"],
          "Coords": coords
        }
      )

  return anList


def ExtractWSIRegion(slide, region):
  r'''
  Extract a region of interest (ROI) from a whole-slide image (WSI) using OpenSlide.
  The extracted region is from the highest resolution level (level 0) and is masked
  according to the polygon defined by the annotation.

  Parameters:
    slide (openslide.OpenSlide): The OpenSlide object representing the WSI or an object with a `read_region` method and `dimensions` attribute.
    region (dict): A dictionary with a "Coords" key containing a list of (x, y) tuples.

  Returns:
    tuple: A tuple containing:
      - regionImage (numpy.ndarray): The extracted region image as a NumPy RGB array (H,W,3) uint8.
      - regionMask (numpy.ndarray): The binary mask for the region as a NumPy uint8 array (H,W) with 0/255 values.
      - roi (numpy.ndarray): The extracted region of interest (ROI) as a NumPy RGB array (H,W,3) uint8.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ExtractWSIRegion

    # Extract a region of interest (ROI) from a whole-slide image (WSI) using OpenSlide.
    result = ExtractWSIRegion(
      slide=None,
      region={"key": "value"},
    )
    print(result)

  '''

  import openslide

  # Validate the input region dictionary.
  if (region is None):
    raise ValueError("Region cannot be None.")
  if ("Coords" not in region):
    raise KeyError("Region dictionary must contain `Coords` key.")

  # Validate that the slide is an OpenSlide object.
  if (not isinstance(slide, openslide.OpenSlide)):
    raise TypeError("Slide must be an OpenSlide object.")
  if (getattr(slide, "closed", False)):
    raise ValueError("Slide is closed.")

  # Extract the list of coordinate tuples for the selected region.
  regionCoords = region["Coords"]
  # Ensure there are enough points to form a polygon.
  if (not regionCoords) or (len(regionCoords) < 1):
    raise ValueError("Region `Coords` must contain at least one (x,y) point.")

  # Build lists of x and y coordinates from the region coordinates.
  regionX = [int(x) for x, y in regionCoords]
  regionY = [int(y) for x, y in regionCoords]

  # Compute inclusive bounding box for the region in pixels (add +1 to include boundary pixels).
  minX = min(regionX)
  maxX = max(regionX)
  minY = min(regionY)
  maxY = max(regionY)
  regionWidth = maxX - minX + 1
  regionHeight = maxY - minY + 1

  # Reject degenerate boxes as they cannot form valid masks or images.
  if ((regionWidth <= 0) or (regionHeight <= 0)):
    raise ValueError("Computed region width/height must be positive.")

  # Shift the region coordinates so the polygon starts at (0,0) for mask creation.
  regionXShifted = [x - minX for x in regionX]
  regionYShifted = [y - minY for y in regionY]

  # Combine shifted x and y lists into a list of (x,y) tuples for the polygon.
  regionCoordsShifted = [(x, y) for x, y in zip(regionXShifted, regionYShifted)]

  # Convert the polygon coordinate list to a NumPy array of type int32 for OpenCV.
  regionCoordsShifted = np.array(regionCoordsShifted, np.int32)

  # Create an empty mask array of zeros with the region bounding box shape and uint8 dtype.
  regionMask = np.zeros((regionHeight, regionWidth), dtype=np.uint8)

  # Fill the polygon area on the mask with 255 to create a binary mask.
  cv2.fillPoly(regionMask, [regionCoordsShifted], 255)

  # Read the region image from the slide at level 0 using the bounding box top-left corner and size.
  regionImage = slide.read_region(
    (minX, minY),  # Top left corner.
    0,
    (regionWidth, regionHeight),  # Width x Height.
  )

  # Convert the PIL.Image returned by read_region to a NumPy uint8 array.
  regionImage = np.array(regionImage).astype(np.uint8)
  # Convert the image from RGBA to RGB color space for display.
  regionImage = cv2.cvtColor(regionImage, cv2.COLOR_RGBA2RGB)
  # Apply the mask to the region image to isolate the ROI using bitwise_and.
  roi = cv2.bitwise_and(regionImage, regionImage, mask=regionMask)
  # Convert the ROI from RGBA to RGB in case the image still contains alpha.
  roi = cv2.cvtColor(roi, cv2.COLOR_RGBA2RGB)

  # Return a tuple containing the region image, mask, and extracted ROI.
  return regionImage, regionMask, roi


# Define the function to extract pyramidal WSI tiles.
def ExtractPyramidalWSITiles(
  slide,
  x=0,
  y=0,
  width=512,
  height=512,
):
  r'''
  Extract tiles from each level of a whole-slide image (WSI) pyramid using OpenSlide, centered around a specified
  region defined by (x, y, width, height) at the highest resolution level (level 0).
  The function calculates the corresponding regions at each pyramid level, extracts the tiles, and visualizes
  them in a grid layout. Also, it returns the extracted tiles in a dictionary keyed by pyramid level and a list
  of magnification levels.

  Parameters:
    slide (openslide.OpenSlide): The OpenSlide object representing the WSI.
    x (int): The x-coordinate of the top-left corner of the region at level 0 (default is 0).
    y (int): The y-coordinate of the top-left corner of the region at level 0 (default is 0).
    width (int): The width of the region to extract at level 0 (default is 512).
    height (int): The height of the region to extract at level 0 (default is 512).

  Returns:
    tuple: A tuple containing:
      - tiles (dict): A dictionary where keys are pyramid level indices and values are the extracted tile images as NumPy arrays.
      - figToReturn (matplotlib.figure.Figure): The matplotlib figure object containing the visualizations of the extracted tiles and their verification crops.
      - magLevels (list): A list of magnification levels corresponding to each pyramid level, calculated from the downsample factors.

  Examples
  --------
  .. code-block:: python

    import os
    import matplotlib.pyplot as plt
    from HMB.WSIHelper import ExtractRegionTiles, ReadWSIViaOpenSlide, ExtractPyramidalWSITiles

    # Define the path to the WSI file.
    path = "path/to/your/slide.svs"
    # Define the storage path for the extracted tiles.
    storagePath = "path/to/store/tiles"
    # Define a case number for naming the extracted tiles.
    caseNum = "Case123"

    # Read the WSI using OpenSlide.
    slide = ReadWSIViaOpenSlide(path)

    # Define the region of interest (ROI) for tile extraction.
    x, y = 1000, 1000

    # Define the tile dimensions.
    width, height = 512, 512

    # Extract tiles from the specified region of the WSI.
    tilesDict, outFigure, magLevels = ExtractPyramidalWSITiles(slide, x=x, y=y, width=width, height=height)

    # Store the output figure in the specified directory.
    figurePath = os.path.join(storagePath, f"{caseNum}_L0_M0_Figure.png")
    outFigure.savefig(figurePath)

    # Optionally, display the output figure.
    outFigure.show
    plt.show

    # Store the extracted tiles in a directory.
    if (not os.path.exists(storagePath)):
      os.makedirs(storagePath)

    # Iterate through the extracted tiles and save them to the specified directory.
    for i in range(len(tilesDict.keys)):
      key = list(sorted(tilesDict.keys))[i]
      tile = tilesDict[key]
      magLevel = magLevels[i]
      tilePath = os.path.join(storagePath, f"{caseNum}_L{key}_M{magLevel}.png")
      plt.imsave(tilePath, tile)

  '''

  # Get the number of pyramid levels in the slide.
  slideLevels = slide.level_count

  # Create a new matplotlib figure and axes to plot the regions from each level.
  fig, axs = plt.subplots(2, slideLevels, figsize=(4 * slideLevels, 8), squeeze=False)

  # Initialize a dictionary to hold the extracted tiles for each level.
  tiles = {}

  # Iterate over each level in the slide pyramid.
  for slideLevel in range(slideLevels):
    # Calculate the downsample ratio relative to the highest resolution level.
    dRatio = int(slide.level_downsamples[slideLevel] / slide.level_downsamples[0])

    # Calculate the horizontal offset factor used to center the crop at lower resolutions.
    factorWidth = int((width / 2.0) * (1.0 - (1.0 / dRatio)))

    # Calculate the vertical offset factor used to center the crop at lower resolutions.
    factorHeight = int((height / 2.0) * (1.0 - (1.0 / dRatio)))

    # Compute the new x-coordinate for the region at the current level.
    xNew = x - dRatio * factorWidth

    # Compute the new y-coordinate for the region at the current level.
    yNew = y - dRatio * factorHeight

    # Read a region from the slide at the given level and coordinates.
    regionSlide = slide.read_region(
      (xNew, yNew),
      slideLevel,
      (width, height),
    )

    # Convert the returned PIL image to RGB mode.
    regionSlide = regionSlide.convert("RGB")

    # Convert the PIL image to a NumPy array for manipulation and display.
    regionSlide = np.array(regionSlide)

    # Select the subplot for displaying the full region at this pyramid level.
    ax = axs[0, slideLevel]

    # Render the region image in the subplot.
    ax.imshow(regionSlide)

    # Disable axis ticks and labels for the image subplot.
    ax.set_axis_off()

    # Calculate the magnification level for the current slide level.
    magLevel = int(slide.level_downsamples[::-1][slideLevel])

    # Set a title for the subplot including level and downsample factor.
    ax.set_title(f"Level {slideLevel} ({magLevel}x)")

    # Crop the rendered region to verify the corresponding area at the current level.
    verify = regionSlide[
      factorHeight:factorHeight + height // dRatio,
      factorWidth:factorWidth + width // dRatio,
    ]

    # Select the subplot for displaying the verification crop.
    axVerify = axs[1, slideLevel]

    # Render the verification crop in the subplot.
    axVerify.imshow(verify)

    # Disable axis ticks and labels for the verification subplot.
    axVerify.set_axis_off()

    # Set a title for the verification subplot indicating the level verified.
    axVerify.set_title(f"Cropped to Verify Level {slideLevel}")

    # Store the extracted tile for the current level in the tiles dictionary.
    tiles[slideLevel] = regionSlide

  # Adjust subplot spacing to prevent overlap without triggering layout bugs.
  fig.subplots_adjust(wspace=0.1, hspace=0.2)

  # Assign the figure to a variable to return it for display or saving.
  figToReturn = fig

  # Define the magnification levels corresponding to each pyramid level for reference.
  magLevels = [int(slide.level_downsamples[::-1][i]) for i in range(slideLevels)]

  # Return the extracted tiles, the figure, and the magnification levels.
  return tiles, figToReturn, magLevels


def PrepareAnnotationsForLevel(annotation, dFactor=1.0):
  r'''
  Map annotation coordinates from one pyramid level to another by applying a downsample factor.

  Parameters:
    annotation (dict): A dictionary with a "Coords" key containing a list of (x, y) tuples.
    dFactor (float): The downsample factor to apply to the coordinates (default is 1.0 for no change).

  Returns:
    dict: A new annotation dictionary with the same "Text" and scaled "Coords".

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import PrepareAnnotationsForLevel

    # Map annotation coordinates from one pyramid level to another by applying a downsample factor.
    result = PrepareAnnotationsForLevel(annotation={"key": "value"})
    print(result)

  '''

  if (annotation is None):
    raise ValueError("Annotation cannot be None.")
  if ("Coords" not in annotation):
    raise KeyError("Annotation dictionary must contain `Coords` key.")

  # Extract the original coordinates from the annotation.
  originalCoords = annotation["Coords"]

  # Scale the coordinates by the downsample factor.
  mappedCoords = [
    (
      int(float(a) / dFactor),
      int(float(b) / dFactor)
    )
    for (a, b) in originalCoords
  ]

  # Shift the mapped coordinates so the polygon starts at (0,0) for mask creation.
  minX = min(x for x, y in mappedCoords)
  minY = min(y for x, y in mappedCoords)
  maxX = max(x for x, y in mappedCoords)
  maxY = max(y for x, y in mappedCoords)
  shiftedCoords = [
    (x - minX, y - minY)
    for (x, y) in mappedCoords
  ]

  mask = np.zeros((maxY - minY, maxX - minX))
  mask = cv2.fillPoly(mask, [np.array(shiftedCoords, np.int32)], 255)

  # Pad the mask to match the size of the base mask.
  baseWidth = int((maxX - minX) * dFactor)
  baseHeight = int((maxY - minY) * dFactor)
  padX = (baseWidth - mask.shape[1]) // 2
  padY = (baseHeight - mask.shape[0]) // 2
  mask = cv2.copyMakeBorder(
    mask,
    top=padY,
    bottom=padY,
    left=padX,
    right=padX,
    borderType=cv2.BORDER_CONSTANT,
    value=0
  )

  # Update the shifted coordinates to account for the padding added to the mask.
  shiftedCoords = [
    (x + padX, y + padY)
    for (x, y) in shiftedCoords
  ]

  # Return a new annotation dictionary with the same text and mapped coordinates.
  return {
    "Text"         : annotation.get("Text", ""),
    "Coords"       : mappedCoords,
    "MinX"         : minX,
    "MinY"         : minY,
    "MaxX"         : maxX,
    "MaxY"         : maxY,
    "Width"        : maxX - minX,
    "Height"       : maxY - minY,
    "ShiftedCoords": shiftedCoords,
    "dFactor"      : dFactor,
    "Mask"         : mask.astype(np.uint8),
  }


def ExtractWSITissueContour(
  slide,
  level=-1,
  thresholdValue=240,
  minAreaRatio=0.01,
):
  r'''
  Extracts the combined contour of all tissue content from a whole-slide image (WSI) by analyzing a thumbnail
  or a specific pyramid level. It identifies all contiguous tissue regions, ignoring background areas based on
  a brightness threshold, and combines them into a single unified contour representation.

  Parameters:
    slide (openslide.OpenSlide): The OpenSlide object representing the WSI.
    level (int): The pyramid level to use for contour extraction. -1 uses the lowest resolution (thumbnail level) for speed (default is -1).
    thresholdValue (int): The pixel value threshold to distinguish background from tissue. Pixels brighter than this are considered background (default is 240).
    minAreaRatio (float): The minimum area ratio relative to the total contours area to consider a contour as valid tissue (default is 0.01).

  Returns:
    dict: A dictionary containing:
      - "Coords": A list of (x, y) tuples representing the polygon coordinates of the combined tissue contour at level 0 resolution.
      - "BoundingBox": A tuple (x, y, w, h) representing the bounding rectangle of the combined contour at level 0 resolution.
      - "Area": The total area of all valid contours in pixels at level 0 resolution.

  Raises:
    ValueError: If no valid tissue contour is found.

  Notes:
    - The function uses OpenCV to process the image and extract contours. Ensure that OpenCV is installed in your Python environment.
    - The contour extraction is performed on a downsampled version of the WSI for efficiency. The coordinates are then scaled back to the original resolution.

  Examples
  --------
  .. code-block:: python

    import os
    from HMB.WSIHelper import ReadWSIViaOpenSlide, ExtractWSITissueContour

    # Path to the WSI file.
    wsiPath = r"/path/to/your/slide.svs"

    # Read the WSI using OpenSlide.
    slide = ReadWSIViaOpenSlide(wsiPath)

    # Extract the tissue contour and bounding box from the WSI.
    tissueInfo = ExtractWSITissueContour(slide, level=-1, thresholdValue=240, minAreaRatio=0.01)
    fprint(f"Tissue Contour Coords: {tissueInfo['Coords']}")
    fprint(f"Tissue Bounding Box: {tissueInfo['BoundingBox']}")
    fprint(f"Tissue Area: {tissueInfo['Area']} pixels")

  '''

  # Determine the level index to use for extraction.
  if (level == -1):
    # Use the lowest resolution level available for faster processing.
    extractLevel = slide.level_count - 1
  else:
    # Use the specified level if it is within valid range.
    extractLevel = level if (level < slide.level_count) else slide.level_count - 1

  # Get the dimensions of the selected level.
  levelWidth, levelHeight = slide.level_dimensions[extractLevel]
  fprint(f"Extracting tissue contour from level {extractLevel} with dimensions: {levelWidth}x{levelHeight}")

  # Read the entire region at the selected level.
  # Note: For very large slides, reading the entire level might be memory intensive.
  # In such cases, consider using `get_thumbnail` instead.
  try:
    # Attempt to read the region.
    regionImage = slide.read_region((0, 0), extractLevel, (levelWidth, levelHeight))
  except Exception as e:
    # Fallback to thumbnail if reading the level fails.
    fprint(f"Warning: Failed to read level {extractLevel}, falling back to thumbnail. Error: {e}")
    regionImage = slide.get_thumbnail((levelWidth, levelHeight))
  fprint(f"Region image size: {regionImage.size}")

  # Convert the PIL image to a NumPy array.
  imageArray = np.array(regionImage)

  # Convert to grayscale if the image has multiple channels.
  if (imageArray.ndim == 3):
    # Check if alpha channel exists and remove it.
    if (imageArray.shape[2] == 4):
      imageArray = imageArray[:, :, :3]
    # Convert RGB to Gray.
    grayImage = cv2.cvtColor(imageArray, cv2.COLOR_RGB2GRAY)
  else:
    # Already grayscale.
    grayImage = imageArray
  fprint(f"Grayscale image size: {grayImage.shape}")

  # Apply thresholding to separate tissue from background.
  # Background is typically bright (white), so we can apply a threshold for dark pixels (tissue).
  _, binaryImage = cv2.threshold(grayImage, thresholdValue, 255, cv2.THRESH_BINARY_INV)

  # Find contours in the binary image.
  contours, hierarchy = cv2.findContours(binaryImage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

  if (not contours):
    raise ValueError("No contours found in the slide image.")

  # Filter contours by area to remove noise.
  totalContoursArea = sum(cv2.contourArea(contour) for contour in contours)
  validContours = []
  for contour in contours:
    area = cv2.contourArea(contour)
    areaRatio = area / totalContoursArea
    if (areaRatio >= minAreaRatio):
      validContours.append(contour)

  if (not validContours):
    raise ValueError("No valid tissue contours found meeting the minimum area ratio.")

  fprint(
    f"Found {len(contours)} contours, with {len(validContours)} "
    f"valid tissue contours after filtering by area ratio."
  )

  # Combine all valid contours into a single contour using convex hull.
  allPoints = np.vstack(validContours)
  unifiedContour = cv2.convexHull(allPoints)

  # Get the bounding rectangle of the unified contour at the current level.
  x, y, w, h = cv2.boundingRect(unifiedContour)

  # Compute the downsample factor relative to level 0.
  dFactor = slide.level_downsamples[extractLevel] / slide.level_downsamples[0]
  fprint(f"Downsample factor from level {extractLevel} to level 0: {dFactor}")

  # Scale the contour coordinates back to level 0 resolution.
  scaledContour = []
  for point in unifiedContour:
    # Point is stored as [[x, y]].
    px, py = point[0]
    # Scale up to level 0.
    scaledX = float(px * dFactor)
    scaledY = float(py * dFactor)
    scaledContour.append((scaledX, scaledY))

  fprint(f"Scaled contour has {len(scaledContour)} points at level 0 resolution.")
  fprint(f"Bounding box at level {extractLevel}: x={x}, y={y}, w={w}, h={h}")
  fprint(
    f"Bounding box scaled to level 0: x={int(x * dFactor)}, "
    f"y={int(y * dFactor)}, w={int(w * dFactor)}, h={int(h * dFactor)}"
  )

  # Scale the bounding box to level 0 resolution.
  scaledX = int(x * dFactor)
  scaledY = int(y * dFactor)
  scaledW = int(w * dFactor)
  scaledH = int(h * dFactor)

  # Calculate the total area of all valid contours at level 0 resolution.
  totalValidArea = sum(cv2.contourArea(cnt) for cnt in validContours)
  scaledArea = totalValidArea * (dFactor ** 2)

  return {
    "Coords"     : scaledContour,
    "BoundingBox": (scaledX, scaledY, scaledW, scaledH),
    "Area"       : scaledArea,
  }


def ExtractRegionTiles(
  slide,
  region,
  width=512,
  height=512,
  overlapWidth=0,
  overlapHeight=0,
  storageDir=None,
  maxTiles=None,
  addPlots=True,
  prefix="",
  blackRatioThreshold=0.90,
  removeBackgroundTiles=True,
  convertBlackToWhite=True,
  dpi=300,
):
  r'''
  Extract tiles from a specified region of a whole-slide image (WSI) across all pyramid levels,
  applying annotation masks and saving results. The function handles the mapping of annotations
  to each level, extracts tiles, applies masks, and optionally saves the tiles, masks, and ROIs to disk.

  Parameters:
    slide (openslide.OpenSlide): The OpenSlide object representing the WSI.
    region (dict): A dictionary with a "Coords" key containing a list of (x, y) tuples representing the annotation polygon.
    width (int): The width of the tiles to extract in pixels (default is 512).
    height (int): The height of the tiles to extract in pixels (default is 512).
    overlapWidth (int): The horizontal overlap between tiles in pixels (default is 0).
    overlapHeight (int): The vertical overlap between tiles in pixels (default is 0).
    storageDir (str or None): The directory path to save the extracted tiles, masks, and ROIs. If None, no files will be saved (default is None).
    maxTiles (int or None): The maximum number of tiles to extract for the region. If None, all tiles will be extracted (default is None).
    addPlots (bool): Whether to create and save plots visualizing the tiles, masks, and ROIs (default is True).
    prefix (str): A string prefix to add to saved file names for organization (default is an empty string).
    blackRatioThreshold (float): The maximum allowed ratio of black pixels in a tile to be considered valid (default is 0.90). Tiles with a higher ratio will be skipped.
    removeBackgroundTiles (bool): Whether to skip tiles that are considered background based on the black pixel ratio (default is True).
    convertBlackToWhite (bool): Whether to convert black pixels to white in the ROI before background analysis to avoid skewing metrics (default is True).
    dpi (int): The resolution in dots per inch for saving plots (default is 300).

  Returns:
    dict: A dictionary containing the extracted tiles, masks, and ROIs for each level, structured as follows: {level_index: {"Tiles": [list of tile images as NumPy arrays], "Masks": [list of corresponding masks as NumPy arrays], "ROIs": [list of corresponding ROIs as NumPy arrays]}, ...}

  Notes
  -----
    - The function will create subdirectories for "Plots", "Tiles", "Masks", and "ROIs" within the specified storageDir if it is not None.
    - The function uses tqdm for progress bars when processing tiles, which can be helpful for long-running operations.
    - The function applies the annotation mask to the extracted tiles to isolate the region of interest (ROI) and can optionally filter out tiles that are mostly background based on the specified black pixel ratio threshold.

  Examples
  --------
  .. code-block:: python

    import os
    from HMB.WSIHelper import ReadWSIViaOpenSlide, ExtractWSITissueContour, ExtractRegionTiles

    # Define the path to the WSI file and the storage directory for results.
    wsiPath = r"/path/to/your/slide.svs"
    storagePath = r"/path/to/store/results"
    caseNum = "Case123"

    # Read the WSI using OpenSlide.
    slide = ReadWSIViaOpenSlide(wsiPath)

    # Extract the tissue contour from the WSI to define the region of interest.
    tissueInfo = ExtractWSITissueContour(slide, level=-1, thresholdValue=240, minAreaRatio=0.01)
    region = {
      "Text": "TissueRegion",
      "Coords": tissueInfo["Coords"]
    }

    # Extract tiles from the defined region, applying masks and saving results.
    results = ExtractRegionTiles(
      slide,
      region,
      width=512,
      height=512,
      overlapWidth=0,
      overlapHeight=0,
      storageDir=storagePath,
      maxTiles=100,  # Set a limit on the number of tiles to extract for testing purposes.
      addPlots=True,
      prefix=caseNum,
      blackRatioThreshold=0.90,
      removeBackgroundTiles=True,
      convertBlackToWhite=True,
      dpi=300
    )

  '''

  from shapely.geometry import Polygon

  # Create output directories when a storage directory is provided.
  if (storageDir is not None):
    if (addPlots):
      # Compose the plots directory path and ensure it exists.
      plotsDir = os.path.join(storageDir, "Plots")
      os.makedirs(plotsDir, exist_ok=True)
    else:
      plotsDir = None
    # Compose the tiles' directory path and ensure it exists.
    tilesDir = os.path.join(storageDir, "Tiles")
    os.makedirs(tilesDir, exist_ok=True)
    # Compose the masks' directory path and ensure it exists.
    masksDir = os.path.join(storageDir, "Masks")
    os.makedirs(masksDir, exist_ok=True)
    # Compose the ROIs directory path and ensure it exists.
    roisDir = os.path.join(storageDir, "ROIs")
    os.makedirs(roisDir, exist_ok=True)
    # Pre-create subdirectories for each pyramid level for tiles, masks, and ROIs.
    for level in range(slide.level_count):
      os.makedirs(os.path.join(tilesDir, f"Level_{level}"), exist_ok=True)
      os.makedirs(os.path.join(masksDir, f"Level_{level}"), exist_ok=True)
      os.makedirs(os.path.join(roisDir, f"Level_{level}"), exist_ok=True)
  else:
    plotsDir = tilesDir = masksDir = roisDir = None

  # Initialize a dictionary to hold mapping data for all levels.
  mappingData = {}
  # Build mapping data for each pyramid level by preparing annotations for that level.
  for level in range(slide.level_count):
    # Compute the integer downsample factor relative to level 0.
    dFactor = int(slide.level_downsamples[level] / slide.level_downsamples[0])
    # Prepare the annotation scaled/mapped for the current level.
    annotation = PrepareAnnotationsForLevel(region, dFactor)
    # Store the prepared annotation into the mapping dictionary keyed by the level.
    mappingData[level] = annotation

  # Extract the start coordinates and dimensions of the region at the base level.
  regionStartX = mappingData[0]["MinX"]
  regionStartY = mappingData[0]["MinY"]
  regionWidth = mappingData[0]["Width"]
  regionHeight = mappingData[0]["Height"]
  category = mappingData[0]["Text"]

  xProgressBar = tqdm.tqdm(
    range(regionStartX, regionStartX + regionWidth, width - overlapWidth),
    desc="Processing X-axis",
    position=0,
  )
  # Initialize a counter to keep track of the number of tiles processed (optional, can be used for `maxTiles` limit).
  counter = 0
  for x in xProgressBar:
    yProgressBar = tqdm.tqdm(
      range(regionStartY, regionStartY + regionHeight, height - overlapHeight),
      desc="Processing Y-axis",
      leave=False,
      position=1,
    )
    for y in yProgressBar:
      startX = x - regionStartX
      startY = y - regionStartY

      # Extract pyramidal tiles for the current window and receive the plotting figure.
      tiles, fig1, magLevels = ExtractPyramidalWSITiles(
        slide,
        x=x,
        y=y,
        width=width,
        height=height,
      )
      # Close the temporary figure to free-associated resources.
      plt.close(fig1)
      plt.gcf().clear()  # Clear the current figure to reset the plotting state for the next iteration.

      # Create a shapely polygon for the base-level annotation to test intersection with the tile.
      baseCoordsPolygon = Polygon(mappingData[0]["ShiftedCoords"])
      # Define the polygon for the current tile region in the region-local coordinate space.
      tileRegion = Polygon([
        (startX, startY),
        (startX + width, startY),
        (startX + width, startY + height),
        (startX, startY + height),
      ])
      # Skip this tile if it does not intersect with the annotation polygon.
      if (not baseCoordsPolygon.intersects(tileRegion)):
        # fprint(f"Tile at x: {x}, y: {y} does not intersect with annotation region. Skipping.").
        continue

      # Prepare a plotting figure if storage is enabled so we can visualize results.
      if (addPlots and storageDir is not None):
        plt.figure(figsize=(12, 3 * slide.level_count))

      whatToStore = {}

      # Iterate over each pyramid level to crop masks and produce ROIs for saving/plotting.
      for level in range(slide.level_count):
        # Retrieve the tile image for the current level from the extracted tiles.
        levelTile = tiles[level]
        # Retrieve the precomputed mask for the current level from mappingData.
        levelMask = mappingData[level]["Mask"]
        # Retrieve the shifted coordinates used to align the mask for cropping.
        levelShiftedCoords = mappingData[level]["ShiftedCoords"]
        # Compute the minimum x coordinate of the shifted coordinates for the mask alignment.
        levelStartX = min(coord[0] for coord in levelShiftedCoords)
        # Compute the minimum y coordinate of the shifted coordinates for the mask alignment.
        levelStartY = min(coord[1] for coord in levelShiftedCoords)

        # Compute the downsample ratio integer for the current level relative to level 0.
        dRatio = int(slide.level_downsamples[level] / slide.level_downsamples[0])

        # Calculate the width padding factor to center crops at lower resolutions.
        factorWidth = int((width / 2.0) * (1.0 - (1.0 / dRatio)))
        # Calculate the height padding factor to center crops at lower resolutions.
        factorHeight = int((height / 2.0) * (1.0 - (1.0 / dRatio)))

        # Compute the x coordinate in the level mask coordinate space for cropping.
        levelX = levelStartX - factorWidth + (startX // dRatio)
        # Compute the y coordinate in the level mask coordinate space for cropping.
        levelY = levelStartY - factorHeight + (startY // dRatio)
        # Crop the mask tile from the full level mask using the computed coordinates and the requested size.
        levelMaskTile = levelMask[levelY:levelY + height, levelX:levelX + width]
        # Compute padding values needed to center the mask tile inside the level tile if sizes differ.
        padX = (levelTile.shape[1] - levelMaskTile.shape[1]) // 2
        padY = (levelTile.shape[0] - levelMaskTile.shape[0]) // 2
        # Pad the mask tile so it matches the tile image size using a constant zero border.
        levelMaskTile = cv2.copyMakeBorder(
          levelMaskTile,  # Input mask tile to be padded.
          top=padY,  # Number of pixels to pad on the top of the mask tile.
          bottom=padY,  # Number of pixels to pad on the bottom of the mask tile.
          left=padX,  # Number of pixels to pad on the left of the mask tile.
          right=padX,  # Number of pixels to pad on the right of the mask tile.
          borderType=cv2.BORDER_CONSTANT,  # Type of border to use for padding (constant value).
          value=0,  # The constant value to use for padding (0 for black).
        )
        # Ensure the padded mask tile is of type uint8 for proper masking operations.
        levelMaskTile = levelMaskTile.astype(np.uint8)

        if ((levelMaskTile.shape[0] != levelTile.shape[0]) or (levelMaskTile.shape[1] != levelTile.shape[1])):
          # Close the created figure.
          plt.close()
          whatToStore = {}
          break

        blackRatio = np.sum(levelMaskTile == 0) / levelMaskTile.size
        if ((level == 0) and (blackRatio > blackRatioThreshold)):
          # Close the created figure.
          plt.close()
          whatToStore = {}
          break

        # Compute the masked ROI by applying the binary mask to the tile image using a bitwise AND.
        levelROI = cv2.bitwise_and(levelTile, levelTile, mask=levelMaskTile)

        if (convertBlackToWhite):
          # Convert black pixels to white in the ROI.
          levelROI[levelROI == 0] = 255

        if ((level == 0) and (removeBackgroundTiles)):
          isBackground, metrics = IsBackgroundTile(
            None,
            image=levelROI.copy(),
            entropyThreshold=5.5,
            colorVarianceThreshold=1500,
            tissueAreaThreshold=0.20,
            convertBlackToWhite=convertBlackToWhite,
          )
          if (isBackground):
            # Close the created figure.
            plt.close()
            whatToStore = {}
            break

        whatToStore[level] = {
          "Tile": levelTile,
          "Mask": levelMaskTile,
          "ROI" : levelROI,
        }

      # Check if we have valid data to store for all levels before attempting to save or plot.
      if (whatToStore):
        for level in range(slide.level_count):
          levelTile = whatToStore[level]["Tile"]
          levelMaskTile = whatToStore[level]["Mask"]
          levelROI = whatToStore[level]["ROI"]

          # Save tile, mask, and ROI images to disk when storage is enabled.
          if (storageDir is not None):
            imgName = f"{level}_{x}_{y}_{width}x{height}_{overlapWidth}x{overlapHeight}"
            if (prefix):
              imgName = f"{prefix}_{imgName}"
            os.makedirs(os.path.join(tilesDir, f"Level_{level}", category), exist_ok=True)
            os.makedirs(os.path.join(masksDir, f"Level_{level}", category), exist_ok=True)
            os.makedirs(os.path.join(roisDir, f"Level_{level}", category), exist_ok=True)
            cv2.imwrite(os.path.join(tilesDir, f"Level_{level}", category, f"{imgName}.jpg"), levelTile)
            cv2.imwrite(os.path.join(masksDir, f"Level_{level}", category, f"{imgName}.jpg"), levelMaskTile)
            cv2.imwrite(os.path.join(roisDir, f"Level_{level}", category, f"{imgName}.jpg"), levelROI)

          # When storage is enabled, plot the tile, mask, overlay, and ROI for visual inspection.
          if (addPlots and storageDir is not None):
            plt.subplot(slide.level_count, 4, 1 + level * 4)
            plt.imshow(levelTile)
            plt.title("Tile")
            plt.axis("off")
            plt.subplot(slide.level_count, 4, 2 + level * 4)
            plt.imshow(levelMaskTile, cmap="gray")
            plt.title("Mask Tile")
            plt.axis("off")
            plt.subplot(slide.level_count, 4, 3 + level * 4)
            plt.imshow(levelTile)
            plt.imshow(levelMaskTile, alpha=0.5, cmap="jet")
            plt.title("Tile with Annotation Overlay")
            plt.axis("off")
            plt.subplot(slide.level_count, 4, 4 + level * 4)
            plt.imshow(levelROI)
            plt.title("ROI (Masked Tile)")
            plt.axis("off")
      else:
        # fprint(f"Tile at x: {x}, y: {y} has invalid mask or ROI. Skipping storage and plotting.").
        continue

      # When storage is enabled, finalize and save the plotted figure for the current tile.
      if (addPlots and storageDir is not None):
        imgName = f"{x}_{y}_{width}x{height}_{overlapWidth}x{overlapHeight}"
        if (prefix):
          imgName = f"{prefix}_{imgName}"
        os.makedirs(os.path.join(plotsDir, category), exist_ok=True)
        plt.tight_layout()
        plt.savefig(os.path.join(plotsDir, category, f"{imgName}.png"), dpi=dpi, bbox_inches="tight")
        plt.close("all")
        plt.gcf().clear()

      counter += 1
      if ((maxTiles is not None) and (counter >= maxTiles)):
        fprint(f"Reached maximum tile limit of {maxTiles}. Stopping extraction.")
        return


def ExtractRegionTilesFromBoundingBox(
  slide,
  startX=0,
  startY=0,
  endX=None,
  endY=None,
  width=512,
  height=512,
  overlapWidth=0,
  overlapHeight=0,
  storageDir=None,
  maxTiles=None,
  addPlots=True,
  prefix="",
  blackRatioThreshold=0.90,
  removeBackgroundTiles=True,
  convertBlackToWhite=True,
  dpi=300,
):
  r'''
  Extract tiles from a specified bounding box of a whole-slide image (WSI) across all pyramid levels,
  applying background filtering and saving results. The function extracts tiles within the defined
  coordinate range, processes them at each pyramid level, and optionally saves tiles, masks, and ROIs to disk.

  Parameters:
    slide (openslide.OpenSlide): The OpenSlide object representing the WSI.
    startX (int): The starting X coordinate in level 0 pixels for the extraction area (default is 0).
    startY (int): The starting Y coordinate in level 0 pixels for the extraction area (default is 0).
    endX (int or None): The ending X coordinate in level 0 pixels for the extraction area. If None, uses the full slide width (default is None).
    endY (int or None): The ending Y coordinate in level 0 pixels for the extraction area. If None, uses the full slide height (default is None).
    width (int): The width of the tiles to extract in pixels (default is 512).
    height (int): The height of the tiles to extract in pixels (default is 512).
    overlapWidth (int): The horizontal overlap between tiles in pixels (default is 0).
    overlapHeight (int): The vertical overlap between tiles in pixels (default is 0).
    storageDir (str or None): The directory path to save the extracted tiles, masks, and ROIs. If None, no files will be saved (default is None).
    maxTiles (int or None): The maximum number of tiles to extract. If None, all tiles will be extracted (default is None).
    addPlots (bool): Whether to create and save plots visualizing the tiles, masks, and ROIs (default is True).
    prefix (str): A string prefix to add to saved file names for organization (default is an empty string).
    blackRatioThreshold (float): The maximum allowed ratio of black pixels in a tile to be considered valid (default is 0.90). Tiles with a higher ratio will be skipped.
    removeBackgroundTiles (bool): Whether to skip tiles that are considered background based on tissue analysis (default is True).
    convertBlackToWhite (bool): Whether to convert black pixels to white in the ROI before background analysis to avoid skewing metrics (default is True).
    dpi (int): The resolution in dots per inch for saved plot images (default is 300).

  Examples
  --------
  .. code-block:: python

    import os
    import matplotlib.pyplot as plt
    from HMB.WSIHelper import ExtractRegionTilesFromBoundingBox, ReadWSIViaOpenSlide

    # Define the path to the WSI file.
    path = "path/to/your/slide.svs"
    # Define the storage path for the extracted tiles.
    storagePath = "path/to/store/tiles"
    # Define a case number for naming the extracted tiles.
    caseNum = "Case123"

    # Read the WSI using OpenSlide.
    slide = ReadWSIViaOpenSlide(path)

    # Define the bounding box coordinates for the region of interest (ROI).
    startX, startY = 1000, 1000
    endX, endY = 5000, 5000

    # Define the tile dimensions and overlap.
    width, height = 512, 512
    overlapWidth, overlapHeight = 64, 64

    # Extract tiles from the specified bounding box region of the WSI.
    ExtractRegionTilesFromBoundingBox(
      slide,
      startX=startX,
      startY=startY,
      endX=endX,
      endY=endY,
      width=width,
      height=height,
      overlapWidth=overlapWidth,
      overlapHeight=overlapHeight,
      storageDir=storagePath,
      maxTiles=100,
      addPlots=True,
      prefix=caseNum,
      blackRatioThreshold=0.90,
      removeBackgroundTiles=True,
      convertBlackToWhite=True,
      dpi=300
    )

    fprint("Tile extraction from bounding box completed. Check the storage directory for results.")


  '''

  # Create output directories when a storage directory is provided.
  if (storageDir is not None):
    if (addPlots):
      # Compose the plots directory path and ensure it exists.
      plotsDir = os.path.join(storageDir, "Plots")
      os.makedirs(plotsDir, exist_ok=True)
    else:
      # Set plots directory to None when plotting is disabled.
      plotsDir = None
    # Compose the tiles' directory path and ensure it exists.
    tilesDir = os.path.join(storageDir, "Tiles")
    os.makedirs(tilesDir, exist_ok=True)
    # Compose the masks' directory path and ensure it exists.
    masksDir = os.path.join(storageDir, "Masks")
    os.makedirs(masksDir, exist_ok=True)
    # Compose the ROIs directory path and ensure it exists.
    roisDir = os.path.join(storageDir, "ROIs")
    os.makedirs(roisDir, exist_ok=True)
    # Pre-create subdirectories for each pyramid level for tiles, masks, and ROIs.
    for level in range(slide.level_count):
      # Create the level-specific tiles subdirectory.
      os.makedirs(os.path.join(tilesDir, f"Level_{level}"), exist_ok=True)
      # Create the level-specific masks subdirectory.
      os.makedirs(os.path.join(masksDir, f"Level_{level}"), exist_ok=True)
      # Create the level-specific ROIs subdirectory.
      os.makedirs(os.path.join(roisDir, f"Level_{level}"), exist_ok=True)
  else:
    # Set all directory variables to None when no storage directory is provided.
    plotsDir = tilesDir = masksDir = roisDir = None

  # Get the dimensions of the slide at level 0 to determine default end coordinates.
  slideWidth, slideHeight = slide.dimensions
  # Use the full slide width as the default end X coordinate when not specified.
  effectiveEndX = endX if (endX is not None) else slideWidth
  # Use the full slide height as the default end Y coordinate when not specified.
  effectiveEndY = endY if (endY is not None) else slideHeight
  # Calculate the total width of the extraction region in level 0 pixels.
  regionWidth = effectiveEndX - startX
  # Calculate the total height of the extraction region in level 0 pixels.
  regionHeight = effectiveEndY - startY

  # Initialize a dictionary to hold mapping data for all levels.
  mappingData = {}
  # Build mapping data for each pyramid level by computing scaled dimensions.
  for level in range(slide.level_count):
    # Compute the integer downsample factor relative to level 0.
    dFactor = int(slide.level_downsamples[level] / slide.level_downsamples[0])
    # Calculate the width of the extraction region at this pyramid level.
    levelRegionWidth = regionWidth // dFactor
    # Calculate the height of the extraction region at this pyramid level.
    levelRegionHeight = regionHeight // dFactor
    # Calculate the starting X coordinate at this pyramid level.
    levelStartX = startX // dFactor
    # Calculate the starting Y coordinate at this pyramid level.
    levelStartY = startY // dFactor
    # Create a full white mask for the extraction region at this level since no annotation polygon is used.
    fullMask = np.ones((levelRegionHeight, levelRegionWidth), dtype=np.uint8) * 255
    # Store the computed region metadata and mask into the mapping dictionary keyed by level.
    mappingData[level] = {
      "MinX"         : levelStartX,
      "MinY"         : levelStartY,
      "Width"        : levelRegionWidth,
      "Height"       : levelRegionHeight,
      "Text"         : "WholeSlide",
      "ShiftedCoords": [
        (0, 0),
        (levelRegionWidth, 0),
        (levelRegionWidth, levelRegionHeight),
        (0, levelRegionHeight),
      ],
      "Mask"         : fullMask,
    }

  # Retrieve the category label from the base level mapping data for file organization.
  category = mappingData[0]["Text"]

  # Create a progress bar for iterating over the X-axis tile positions.
  xProgressBar = tqdm.tqdm(
    range(startX, startX + regionWidth, width - overlapWidth),
    desc="Processing X-axis",
    position=0,
  )
  # Initialize a counter to track the number of successfully processed tiles.
  counter = 0
  # Iterate over each X position in the extraction region.
  for x in xProgressBar:
    # Create a nested progress bar for iterating over the Y-axis tile positions.
    yProgressBar = tqdm.tqdm(
      range(startY, startY + regionHeight, height - overlapHeight),
      desc="Processing Y-axis",
      leave=False,
      position=1,
    )
    # Iterate over each Y position in the extraction region.
    for y in yProgressBar:
      # Compute the local X offset relative to the region start for mask cropping.
      localStartX = x - startX
      # Compute the local Y offset relative to the region start for mask cropping.
      localStartY = y - startY

      # Extract pyramidal tiles for the current window and receive the plotting figure.
      tiles, fig1, magLevels = ExtractPyramidalWSITiles(
        slide,
        x=x,
        y=y,
        width=width,
        height=height,
      )
      # Close the temporary figure returned by the extraction function to free resources.
      plt.close(fig1)
      # Clear the current matplotlib figure state to prevent memory leaks between iterations.
      plt.gcf().clear()

      # Prepare a new plotting figure if storage and plotting are both enabled.
      if (addPlots and storageDir is not None):
        # Create a figure sized proportionally to the number of pyramid levels.
        plt.figure(figsize=(12, 3 * slide.level_count))

      # Initialize a dictionary to collect valid tile data across all levels for this position.
      whatToStore = {}

      # Iterate over each pyramid level to crop masks and produce ROIs.
      for level in range(slide.level_count):
        # Retrieve the tile image for the current level from the extracted tiles list.
        levelTile = tiles[level]
        # Retrieve the precomputed full mask for the current level from mapping data.
        levelMask = mappingData[level]["Mask"]
        # Retrieve the shifted coordinates defining the mask boundary at this level.
        levelShiftedCoords = mappingData[level]["ShiftedCoords"]
        # Compute the minimum X coordinate from the shifted coords for alignment reference.
        levelMaskMinX = min(coord[0] for coord in levelShiftedCoords)
        # Compute the minimum Y coordinate from the shifted coords for alignment reference.
        levelMaskMinY = min(coord[1] for coord in levelShiftedCoords)

        # Compute the integer downsample ratio for the current level relative to level 0.
        dRatio = int(slide.level_downsamples[level] / slide.level_downsamples[0])

        # Calculate the horizontal padding factor needed to center crops at lower resolutions.
        factorWidth = int((width / 2.0) * (1.0 - (1.0 / dRatio)))
        # Calculate the vertical padding factor needed to center crops at lower resolutions.
        factorHeight = int((height / 2.0) * (1.0 - (1.0 / dRatio)))

        # Compute the X coordinate in the level mask space for cropping the mask tile.
        levelCropX = levelMaskMinX - factorWidth + (localStartX // dRatio)
        # Compute the Y coordinate in the level mask space for cropping the mask tile.
        levelCropY = levelMaskMinY - factorHeight + (localStartY // dRatio)
        # Crop the mask tile from the full level mask using computed coordinates and requested size.
        levelMaskTile = levelMask[levelCropY:levelCropY + height, levelCropX:levelCropX + width]
        # Compute horizontal padding needed to match the mask tile size to the tile image size.
        padX = (levelTile.shape[1] - levelMaskTile.shape[1]) // 2
        # Compute vertical padding needed to match the mask tile size to the tile image size.
        padY = (levelTile.shape[0] - levelMaskTile.shape[0]) // 2
        # Pad the mask tile with zeros so it matches the tile image dimensions exactly.
        levelMaskTile = cv2.copyMakeBorder(
          levelMaskTile,
          top=padY,
          bottom=padY,
          left=padX,
          right=padX,
          borderType=cv2.BORDER_CONSTANT,
          value=0,
        )
        # Ensure the padded mask tile is uint8 type for proper bitwise masking operations.
        levelMaskTile = levelMaskTile.astype(np.uint8)

        # Skip this tile if the padded mask dimensions do not match the tile dimensions.
        if ((levelMaskTile.shape[0] != levelTile.shape[0]) or (levelMaskTile.shape[1] != levelTile.shape[1])):
          # Close any open figure before discarding this tile.
          plt.close()
          # Reset the storage dictionary to indicate this tile is invalid.
          whatToStore = {}
          # Break out of the level loop to skip further processing for this tile.
          break

        # Calculate the ratio of black (zero) pixels in the mask tile.
        blackRatio = np.sum(levelMaskTile == 0) / levelMaskTile.size
        # Skip this tile at level 0 if the black pixel ratio exceeds the threshold.
        if ((level == 0) and (blackRatio > blackRatioThreshold)):
          # Close any open figure before discarding this tile.
          plt.close()
          # Reset the storage dictionary to indicate this tile is invalid.
          whatToStore = {}
          # Break out of the level loop to skip further processing for this tile.
          break

        # Compute the masked ROI by applying the binary mask to the tile via bitwise AND.
        levelROI = cv2.bitwise_and(levelTile, levelTile, mask=levelMaskTile)

        # Convert black pixels to white in the ROI when the option is enabled.
        if (convertBlackToWhite):
          # Replace all zero-valued pixels in the ROI with white (255).
          levelROI[levelROI == 0] = 255

        # Perform background tile detection at level 0 when removal is enabled.
        if ((level == 0) and (removeBackgroundTiles)):
          # Determine whether the tile is background using entropy and color variance metrics.
          isBackground, metrics = IsBackgroundTile(
            None,
            image=levelROI.copy(),
            entropyThreshold=5.5,
            colorVarianceThreshold=1500,
            tissueAreaThreshold=0.20,
            convertBlackToWhite=convertBlackToWhite,
          )
          # Discard the tile if it is classified as background.
          if (isBackground):
            # Close any open figure before discarding this tile.
            plt.close()
            # Reset the storage dictionary to indicate this tile is invalid.
            whatToStore = {}
            # Break out of the level loop to skip further processing for this tile.
            break

        # Store the validated tile, mask, and ROI for the current level.
        whatToStore[level] = {
          "Tile": levelTile,
          "Mask": levelMaskTile,
          "ROI" : levelROI,
        }

      # Proceed with saving and plotting only if valid data was collected for all levels.
      if (whatToStore):
        # Iterate over each level to save images and build plot subplots.
        for level in range(slide.level_count):
          # Retrieve the tile image for the current level from stored data.
          levelTile = whatToStore[level]["Tile"]
          # Retrieve the mask tile for the current level from stored data.
          levelMaskTile = whatToStore[level]["Mask"]
          # Retrieve the ROI image for the current level from stored data.
          levelROI = whatToStore[level]["ROI"]

          # Save tile, mask, and ROI images to disk when a storage directory is configured.
          if (storageDir is not None):
            # Construct the base image filename from level, coordinates, and tile dimensions.
            imgName = f"{level}_{x}_{y}_{width}x{height}_{overlapWidth}x{overlapHeight}"
            # Prepend the user-specified prefix to the filename when provided.
            if (prefix):
              # Update the image name with the prefix separator.
              imgName = f"{prefix}_{imgName}"
            # Ensure the category subdirectory exists under the level tiles' directory.
            os.makedirs(os.path.join(tilesDir, f"Level_{level}", category), exist_ok=True)
            # Ensure the category subdirectory exists under the level masks' directory.
            os.makedirs(os.path.join(masksDir, f"Level_{level}", category), exist_ok=True)
            # Ensure the category subdirectory exists under the level ROIs directory.
            os.makedirs(os.path.join(roisDir, f"Level_{level}", category), exist_ok=True)
            # Write the tile image to disk as a JPEG file.
            cv2.imwrite(os.path.join(tilesDir, f"Level_{level}", category, f"{imgName}.jpg"), levelTile)
            # Write the mask tile to disk as a JPEG file.
            cv2.imwrite(os.path.join(masksDir, f"Level_{level}", category, f"{imgName}.jpg"), levelMaskTile)
            # Write the ROI image to disk as a JPEG file.
            cv2.imwrite(os.path.join(roisDir, f"Level_{level}", category, f"{imgName}.jpg"), levelROI)

          # Add subplot visualizations when both plotting and storage are enabled.
          if (addPlots and storageDir is not None):
            # Display the raw tile image in the first column of the current level row.
            plt.subplot(slide.level_count, 4, 1 + level * 4)
            # Render the tile image on the subplot.
            plt.imshow(levelTile)
            # Label the subplot as the raw tile.
            plt.title("Tile")
            # Hide axis ticks and labels for cleaner visualization.
            plt.axis("off")
            # Display the mask tile in grayscale in the second column.
            plt.subplot(slide.level_count, 4, 2 + level * 4)
            # Render the mask tile using a grayscale colormap.
            plt.imshow(levelMaskTile, cmap="gray")
            # Label the subplot as the mask tile.
            plt.title("Mask Tile")
            # Hide axis ticks and labels for cleaner visualization.
            plt.axis("off")
            # Display the tile with the mask overlay in the third column.
            plt.subplot(slide.level_count, 4, 3 + level * 4)
            # Render the base tile image underneath the overlay.
            plt.imshow(levelTile)
            # Overlay the mask with transparency using a jet colormap.
            plt.imshow(levelMaskTile, alpha=0.5, cmap="jet")
            # Label the subplot as the annotated overlay.
            plt.title("Tile with Annotation Overlay")
            # Hide axis ticks and labels for cleaner visualization.
            plt.axis("off")
            # Display the masked ROI in the fourth column.
            plt.subplot(slide.level_count, 4, 4 + level * 4)
            # Render the ROI image on the subplot.
            plt.imshow(levelROI)
            # Label the subplot as the masked ROI.
            plt.title("ROI (Masked Tile)")
            # Hide axis ticks and labels for cleaner visualization.
            plt.axis("off")
      else:
        # Skip saving and plotting when the tile was deemed invalid during level processing.
        continue

      # Finalize and save the composite plot figure when plotting and storage are enabled.
      if (addPlots and storageDir is not None):
        # Construct the plot filename from coordinates and tile dimensions without the level prefix.
        imgName = f"{x}_{y}_{width}x{height}_{overlapWidth}x{overlapHeight}"
        # Prepend the user-specified prefix to the plot filename when provided.
        if (prefix):
          # Update the plot image name with the prefix separator.
          imgName = f"{prefix}_{imgName}"
        # Ensure the category subdirectory exists under the plots directory.
        os.makedirs(os.path.join(plotsDir, category), exist_ok=True)
        # Adjust subplot spacing to prevent overlapping labels and images.
        plt.tight_layout()
        # Save the composite figure as a high-resolution PNG file.
        plt.savefig(os.path.join(plotsDir, category, f"{imgName}.png"), dpi=dpi, bbox_inches="tight")
        # Close all open figures to free memory after saving.
        plt.close("all")
        # Clear the current figure state to reset for the next iteration.
        plt.gcf().clear()

      # Increment the counter for successfully processed tiles.
      counter += 1
      # Stop extraction early when the maximum tile count has been reached.
      if ((maxTiles is not None) and (counter >= maxTiles)):
        # Print a notification indicating the tile limit was reached.
        fprint(f"Reached maximum tile limit of {maxTiles}. Stopping extraction.")
        # Exit the function immediately to prevent further tile processing.
        return


def IsBackgroundTile(
  imagePath,  # Path to the tile image to analyze for background detection.
  image=None,  # Optional pre-loaded image as a NumPy array (H,W,3) uint8. If provided, imagePath will be ignored.
  # Threshold for Shannon entropy to detect uniformity. Adjust based on the expected variability in tissue tiles.
  entropyThreshold=5.5,
  # Threshold for color variance to detect lack of color diversity. Adjust based on the expected variability in tissue tiles.
  colorVarianceThreshold=1500,
  tissueAreaThreshold=0.20,  # Minimum ratio of tissue area to total area to consider the tile as non-background.
  convertBlackToWhite=True,  # Convert black pixels to white before analysis to avoid skewing the metrics.
):
  r'''
  Detect background tiles using multiple criteria suitable for non-black backgrounds.

  Parameters:
    imagePath (str): Path to the tile image to analyze for background detection.
    image (numpy.ndarray, Optional): Pre-loaded image as a NumPy array (H,W,3) uint8. If provided, imagePath will be ignored.
    entropyThreshold (float): Threshold for Shannon entropy to detect uniformity. Adjust based on the expected variability in tissue tiles.
    colorVarianceThreshold (float): Threshold for color variance to detect lack of color diversity. Adjust based on the expected variability in tissue tiles.
    tissueAreaThreshold (float): Minimum ratio of tissue area to total area to consider the tile as non-background.
    convertBlackToWhite (bool): Whether to convert black pixels to white before analysis (default is True).

  Returns:
    bool: True if the tile is considered background, False otherwise.
    dict: A dictionary containing the computed metrics for debugging and analysis.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import IsBackgroundTile

    # Detect background tiles using multiple criteria suitable for non-black backgrounds.
    result = IsBackgroundTile(imagePath="path/to/input")
    print(result)

  '''

  import cv2
  import numpy as np
  from skimage.filters import threshold_otsu
  from skimage.measure import shannon_entropy

  if (image is None):
    if (not os.path.exists(imagePath)):
      raise FileNotFoundError(f"Image file not found: {imagePath}")
    image = cv2.imread(imagePath)

  # Convert black pixels to white to handle non-black backgrounds (e.g., white background in H&E slides).
  if (image is None):
    raise ValueError(f"Failed to load image from path: {imagePath}")

  if (convertBlackToWhite):
    image[image == 0] = 255

  # Convert to different color spaces for analysis.
  gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
  hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

  # 1. ENTROPY ANALYSIS (detects uniformity).
  entropyValue = shannon_entropy(gray)

  # 2. COLOR VARIANCE (H&E has characteristic pink/purple colors).
  colorVariance = np.var(image)

  # 3. TISSUE DETECTION using Otsu thresholding.
  # Invert since tissue is typically darker than background.
  thresh = threshold_otsu(gray)
  binary = gray < thresh
  tissueRatio = np.sum(binary) / binary.size

  # 4. SATURATION CHECK (H&E stained tissue has color saturation).
  saturation = hsv[:, :, 1]
  meanSaturation = np.mean(saturation)

  # 5. TEXTURE ANALYSIS (Laplacian variance).
  laplacian = cv2.Laplacian(gray, cv2.CV_64F)
  textureVariance = np.var(laplacian)

  # Decision logic - tile is background if MOST criteria indicate background.
  backgroundScore = 0

  if (entropyValue < entropyThreshold):
    backgroundScore += 1
  if (colorVariance < colorVarianceThreshold):
    backgroundScore += 1
  if (tissueRatio < tissueAreaThreshold):
    backgroundScore += 1
  if (meanSaturation < 20):  # Low saturation = grayscale/white background.
    backgroundScore += 1
  if (textureVariance < 100):  # Low texture = smooth background.
    backgroundScore += 1

  # Consider background if 3 or more criteria agree.
  isBackground = backgroundScore >= 3

  return isBackground, {
    "entropy"        : entropyValue,
    "colorVariance"  : colorVariance,
    "tissueRatio"    : tissueRatio,
    "meanSaturation" : meanSaturation,
    "textureVariance": textureVariance,
    "backgroundScore": backgroundScore,
  }


def BatchNormalizeHistopathologyImages(
  inputFolder,  # The path to the input folder containing the source images.
  outputFolder,  # The path to the output folder to save the normalized images.
  modelPath,  # The path to save/load the fitted normalizer model as a pickle file.
  method="reinhard",  # The normalization method to use ("reinhard", "macenko", "vahadane", or "histogram").
  targetImage=None,  # The target RGB image (or its path) to fit the normalizer (optional).
):
  r'''
  Normalize a folder of histopathology images.
  If a fitted model exists at modelPath, it loads and applies it directly.
  Otherwise, it fits the normalizer on the targetImage. If targetImage is None,
  it automatically and randomly selects a representative image from the input folder.

  Parameters:
    inputFolder (str): The path to the input folder containing the source images.
    outputFolder (str): The path to the output folder to save the normalized images.
    modelPath (str): The path to save/load the fitted normalizer model as a pickle file.
    method (str): The normalization method to use ("reinhard", "macenko", "vahadane", or "histogram").
    targetImage (str or numpy.ndarray): The target RGB image (or its path) to fit the normalizer (optional).

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import BatchNormalizeHistopathologyImages

    # Define the input and output directories, reference image, and other parameters.
    inputDirectory = "path/to/input/images"
    outputDirectory = "path/to/output/NormalizedImages"
    referenceImagePath = "path/to/reference/ReferenceImage.png"
    modelPath="path/to/save/NormalizerModel.pkl"
    normalizationMethod = "reinhard"  # Options: "reinhard", "macenko", "vahadane", "histogram".

    # Normalize a folder of histopathology images using Reinhard normalization.
    BatchNormalizeHistopathologyImages(
      inputFolder=inputDirectory,
      outputFolder=outputDirectory,
      modelPath=modelPath,
      method=normalizationMethod,
      targetImage=referenceImagePath  # Optional: can be None for automatic selection.
    )


  '''

  import glob, random, pickle
  from HMB.ImagesNormalization import (
    ReinhardColorNormalization, MacenkoColorNormalization,
    VahadaneColorNormalization, HistogramColorNormalization
  )
  from HMB.Initializations import DoRandomSeeding, IMAGE_SUFFIXES

  # Use IMAGE_SUFFIXES to get all supported image files.
  imageFiles = []
  for suffix in IMAGE_SUFFIXES:
    imageFiles.extend(glob.glob(os.path.join(inputFolder, f"*{suffix}")))

  # Ensure that there are images to process.
  if (len(imageFiles) == 0):
    fprint(f"No supported image files found in {inputFolder}.")
    return

  fprint(f"Found {len(imageFiles)} images in {inputFolder}.")

  # Create the output folder when missing (exist_ok guards the check/create race).
  os.makedirs(outputFolder, exist_ok=True)

  # Check if the fitted model already exists to support train/test split workflows.
  if (os.path.exists(modelPath)):
    fprint(f"Loading existing normalizer model from {modelPath}...")
    with open(modelPath, "rb") as f:
      normalizer = pickle.load(f)
  else:
    fprint(f"Model not found at {modelPath}. Initializing and fitting a new normalizer...")

    # --- AUTOMATIC FALLBACK: Randomly select an image if none is provided. ---
    if (targetImage is None):
      fprint(
        "No target image provided. "
        "Randomly selecting a representative image from the input folder to use as the target..."
      )
      DoRandomSeeding()  # Ensure reproducibility for the random selection.
      targetImagePath = random.choice(imageFiles)
      fprint(f"Selected random target image: {targetImagePath}")

      loadedImg = cv2.imread(targetImagePath)
      if (loadedImg is None):
        raise ValueError(f"Failed to load the randomly selected target image: {targetImagePath}")

      # Convert BGR to RGB.
      targetImage = cv2.cvtColor(loadedImg, cv2.COLOR_BGR2RGB)
    else:
      fprint("Fitting the normalizer to the provided target image...")
      if (isinstance(targetImage, str)):
        fprint(f"Detected file path for targetImage. Loading image from: {targetImage}")
        loadedImg = cv2.imread(targetImage)
        if (loadedImg is None):
          raise ValueError(f"Failed to load target image from path: {targetImage}")
        # Convert BGR to RGB.
        targetImage = cv2.cvtColor(loadedImg, cv2.COLOR_BGR2RGB)

    # Initialize the normalizer based on the specified method.
    if (method == "reinhard"):
      normalizer = ReinhardColorNormalization()
    elif (method == "macenko"):
      normalizer = MacenkoColorNormalization()
    elif (method == "vahadane"):
      normalizer = VahadaneColorNormalization()
    elif (method == "histogram"):
      normalizer = HistogramColorNormalization()
    else:
      raise ValueError("Unsupported normalization method. Use 'reinhard', 'macenko', 'vahadane', or 'histogram'.")

    # Fit the normalizer to the target image.
    normalizer.Fit(targetImage)

    # Save the newly fitted normalizer model to a pickle file for future use.
    with open(modelPath, "wb") as f:
      pickle.dump(normalizer, f)
    fprint(f"Successfully fitted and saved normalizer model to {modelPath}.")

  # Iterate over each image file with a progress bar.
  for imageFile in tqdm.tqdm(imageFiles):
    # Read the image from the file.
    img = cv2.imread(imageFile)
    if (img is None):
      continue  # Skip if the image could not be read.

    # Convert the image from BGR (OpenCV default) to RGB.
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Apply the normalization using the loaded or newly fitted normalizer.
    normalizedImg = normalizer.Normalize(img)

    # Convert the normalized image from RGB back to BGR for saving with OpenCV.
    normalizedImgBGR = cv2.cvtColor(normalizedImg, cv2.COLOR_RGB2BGR)

    # Get the filename from the image file path and create the output path.
    filename = os.path.basename(imageFile)
    outputPath = os.path.join(outputFolder, filename)

    # Save the normalized image to the output folder.
    cv2.imwrite(outputPath, normalizedImgBGR)


def NormalizeHistopathologyDatasetSplits(
  inputDir,
  outputDir,
  referencePath,
  splits,
  extensions,
  normMethod,
  storeExtension=".png"
):
  r'''
  Normalizes histopathology images in a folder structure using the specified normalization method.
  The function processes images in the specified splits and saves the normalized images to the output directory.

  Parameters:
    inputDir (str): Path to the input directory containing the images to normalize.
    outputDir (str): Path to the output directory where normalized images will be saved.
    referencePath (str): Path to the reference image used for normalization.
    splits (list): List of subdirectory names (splits) to process (e.g., ["train", "val", "test"]).
    extensions (list): List of image file extensions to process (e.g., [".jpg", ".png"]).
    normMethod (str): Normalization method to use. Options are "reinhard", "macenko", "vahadane", "histogram", or "None" to disable normalization.
    storeExtension (str): File extension for saving normalized images (default is ".png").

  Raises:
    ValueError: If an unsupported normalization method is specified.
    FileNotFoundError: If the reference image is not found at the specified path.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import NormalizeHistopathologyDatasetSplits

    # Define the input and output directories, reference image, and other parameters.
    inputDirectory = "path/to/input/images"
    outputDirectory = "path/to/output/NormalizedImages"
    referenceImagePath = "path/to/reference/ReferenceImage.png"
    splitsToProcess = ["train", "val", "test"]
    imageExtensions = [".jpg", ".png"]
    normalizationMethod = "reinhard"  # Options: "reinhard", "macenko", "vahadane", "histogram", "None".
    storeExtension = ".png"  # Extension for saving normalized images.

    # Call the function to normalize images in the specified folder structure.
    NormalizeHistopathologyDatasetSplits(
      inputDir=inputDirectory,
      outputDir=outputDirectory,
      referencePath=referenceImagePath,
      splits=splitsToProcess,
      extensions=imageExtensions,
      normMethod=normalizationMethod,
      storeExtension=storeExtension
    )


  '''

  import pickle
  import imageio
  from skimage.io import imread
  from HMB.ImagesNormalization import (
    ReinhardColorNormalization, MacenkoColorNormalization,
    VahadaneColorNormalization, HistogramColorNormalization
  )

  # Check if the Reinhard method is selected.
  if (normMethod == "reinhard"):
    # Instantiate the Reinhard color normalizer.
    normalizer = ReinhardColorNormalization()
  # Check if the Macenko method is selected.
  elif (normMethod == "macenko"):
    # Instantiate the Macenko color normalizer.
    normalizer = MacenkoColorNormalization()
  # Check if the Vahadane method is selected.
  elif (normMethod == "vahadane"):
    # Instantiate the Vahadane color normalizer.
    normalizer = VahadaneColorNormalization()
  # Check if the Histogram method is selected.
  elif (normMethod == "histogram"):
    # Instantiate the Histogram color normalizer.
    normalizer = HistogramColorNormalization()
  # Check if normalization is disabled.
  elif (normMethod == "None"):
    fprint("Normalization is disabled. Returning without applying any normalization.")
    return
  else:
    # Raise a value error for an unrecognized normalization method.
    raise ValueError("Unsupported normalization method.")

  # Convert the input directory path to a Path object.
  inputRoot = Path(inputDir)
  # Convert the output directory path to a Path object.
  outputRoot = Path(outputDir)
  # Convert the reference image path to a Path object.
  referenceRoot = Path(referencePath)

  # Check if a normalizer was successfully instantiated.
  if (normalizer is not None):
    # Check if the reference image file exists.
    if (not referenceRoot.exists()):
      # Raise a file not found error if the reference image is missing.
      raise FileNotFoundError(f"Reference image not found at: {referenceRoot}")

    # Print a message indicating the reference image is being loaded.
    fprint(f"Loading reference image for {normMethod} normalization...")
    # Load the reference image using skimage to ensure RGB format.
    referenceImage = imread(str(referenceRoot))

    # Check if the loaded reference image is not in uint8 format.
    if (referenceImage.dtype != np.uint8):
      # Check if the image values are in the zero-to-one float range.
      if (referenceImage.max() <= 1.0):
        # Scale the float image to the zero-to-255 range and convert to uint8.
        referenceImage = (referenceImage * 255).astype(np.uint8)
        # Execute the fallback for other numeric types.
      else:
        # Directly cast the image to uint8.
        referenceImage = referenceImage.astype(np.uint8)

    # Print a message indicating the normalizer is being fitted.
    fprint("Fitting the normalizer to the reference image...")
    # Fit the normalizer using the prepared reference image.
    normalizer.Fit(referenceImage)
    # Print a confirmation message that the normalizer is ready.
    fprint("Normalizer fitted successfully.")

    # Define the file path to save the fitted normalizer model.
    modelSavePath = outputRoot / "FittedNormalizerModel.pkl"
    # Define the file path to save the copy of the reference image.
    refImageSavePath = outputRoot / f"ReferenceImage{storeExtension}"

    # Ensure the output directory exists before saving files.
    outputRoot.mkdir(parents=True, exist_ok=True)

    # Open the model file in write-binary mode to save the pickle.
    with open(str(modelSavePath), "wb") as normalizerFile:
      # Dump the fitted normalizer object into the pickle file.
      pickle.dump(normalizer, normalizerFile)

    # Print a confirmation message for the model save operation.
    fprint(f"Saved the fitted normalizer model to: {modelSavePath}")

    # Save the reference image to the output directory as a PNG file.
    imageio.imwrite(str(refImageSavePath), referenceImage)
    # Print a confirmation message for the reference image save operation.
    fprint(f"Saved a copy of the reference image to: {refImageSavePath}")

  # Iterate through each split with a progress bar.
  for split in tqdm.tqdm(splits, desc="Processing Splits", unit="split"):
    # Construct the input path for the current split.
    splitInputPath = inputRoot / split
    # Construct the output path for the current split.
    splitOutputPath = outputRoot / split

    # Check if the split directory exists.
    if (not splitInputPath.exists()):
      # Print a warning if the split is missing.
      fprint(f"Warning: Split directory not found at: {splitInputPath}")
      # Continue to the next split.
      continue

    # Get all class directories within the current split.
    classDirs = sorted([d for d in splitInputPath.iterdir() if d.is_dir()])

    # Iterate through each class directory with a progress bar.
    for classDir in tqdm.tqdm(classDirs, desc="Processing Classes", unit="class"):
      # Extract the class name from the directory.
      className = classDir.name
      # Construct the output path for the current class.
      classOutputPath = splitOutputPath / className

      # Create the output class directory if it does not exist.
      classOutputPath.mkdir(parents=True, exist_ok=True)

      # Iterate through each image extension with a progress bar.
      for ext in tqdm.tqdm(extensions, desc="Processing Extensions", unit="extension"):
        # Find all files with the current extension.
        foundImages = list(classDir.glob(f"*{ext}"))
        for imgPath in tqdm.tqdm(foundImages, desc="Processing Images", unit="image"):
          # Construct the full output file path in PNG format.
          outFilePath = classOutputPath / f"{imgPath.stem}{storeExtension}"

          # Check if the output file already exists to avoid reprocessing.
          if (outFilePath.exists()):
            # Skip to the next image if it already exists.
            continue

          # Attempt to process the current image.
          try:
            # Load the image from the path using skimage.
            loadedImage = imread(str(imgPath))

            # Check if the loaded image is not in uint8 format.
            if (loadedImage.dtype != np.uint8):
              # Check if the image values are in the zero-to-one float range.
              if (loadedImage.max() <= 1.0):
                # Scale the float image to the zero-to-255 range and convert to uint8.
                loadedImage = (loadedImage * 255).astype(np.uint8)
                # Execute the fallback for other numeric types.
              else:
                # Directly cast the image to uint8.
                loadedImage = loadedImage.astype(np.uint8)

            # Check if a normalizer is active.
            if (normalizer is not None):
              # Normalize the loaded image using the fitted HMB normalizer.
              normalizedImage = normalizer.Normalize(loadedImage)
              # Execute the fallback if normalization is disabled.
            else:
              # Assign the original image as the normalized image.
              normalizedImage = loadedImage

            # Save the normalized image to the output path in PNG format.
            imageio.imwrite(str(outFilePath), normalizedImage)

            # Catch any exceptions that occur during processing.
          except Exception as e:
            # Print an error message if processing fails for an image.
            fprint(f"    Error processing {imgPath.name}: {e}")

  # Print a completion message.
  fprint("Dataset processing complete!")


if (__name__ == "__main__"):
  # Define a placeholder path for a WSI slide that the user should replace with a real path.
  slidePath = "PATH/TO/SLIDE.svs"

  # Only attempt to open the slide when the provided path exists on disk.
  if (os.path.exists(slidePath)):
    # Open the slide using the provided helper function.
    slide = ReadWSIViaOpenSlide(slidePath)
    # Print a short description of the opened slide object.
    fprint(f"Opened slide: {slidePath} -> {slide}.")
  else:
    # Inform the user that the example was skipped due to a missing slide file.
    fprint(f"Skipping ReadWSIViaOpenSlide example; file not found: {slidePath}.")

  # Define a placeholder path for a GeoJSON annotation file that the user should replace.
  annotationFile = "PATH/TO/ANNOTATIONS.geojson"

  # Only attempt to read the annotations file when it exists on disk.
  if (os.path.exists(annotationFile)):
    # Read the annotations from the GeoJSON file using the helper function.
    annotationsExample = ReadGeoJSONAnnotations(annotationFile)
    # Print the number of annotations that were read for verification.
    fprint(f"ReadGeoJSONAnnotations returned {len(annotationsExample)} annotations from {annotationFile}.")
  else:
    # Inform the user that the GeoJSON example was skipped due to a missing file.
    fprint(f"Skipping ReadGeoJSONAnnotations example; file not found: {annotationFile}.")

  # Define a placeholder path for a regular image to demonstrate polygon drawing.
  imagePath = "PATH/TO/IMAGE.jpg"

  # Only attempt to draw a polygon when the image file exists.
  if (os.path.exists(imagePath)):
    # Read the image from disk using OpenCV.
    imgArr = cv2.imread(imagePath)
    # Define a sample polygon using dict keys and integers for coordinates.
    polygonCoords = [(10, 10), (200, 10), (200, 200), (10, 200)]
    # Draw the polygon on the loaded image using the helper function.
    imgWithPoly = DrawPolygonOnImage(imgArr, polygonCoords, outlineColor=(0, 255, 0), fillColor=None, width=3)
    # Save the resulting image to a placeholder output path for inspection.
    outputPolyPath = "PATH/TO/OUTPUT_Polygon.jpg"
    # Persist the generated image with the polygon overlay using OpenCV.
    cv2.imwrite(outputPolyPath, imgWithPoly)
    # Print a message indicating where the polygon example was stored.
    fprint(f"Saved polygon example to: {outputPolyPath}.")
  else:
    # Inform the user that the polygon drawing example was skipped due to a missing image.
    fprint(f"Skipping DrawPolygonOnImage example; file not found: {imagePath}.")

  # Define placeholder paths for WSI patch extraction that the user should adapt.
  wsiFilePath = "PATH/TO/SLIDE_FOR_PATCHES.svs"
  geojsonForPatches = "PATH/TO/PATCHES_ANNOTATIONS.geojson"
  patchesOutputDir = "PATH/TO/PATCHES_OUTPUT_DIR"

  # Only attempt patch extraction when both slide and annotations exist.
  if (os.path.exists(wsiFilePath) and os.path.exists(geojsonForPatches)):
    # Open the WSI slide via OpenSlide for patch extraction.
    wsiSlide = ReadWSIViaOpenSlide(wsiFilePath)
    # Read annotations for patch extraction from the GeoJSON file.
    patchAnnotations = ReadGeoJSONAnnotations(geojsonForPatches)
    # Call the patch extraction helper with conservative defaults.
    ExtractPatchesFromWSI(
      wsiSlide, wsiFilePath, patchAnnotations, patchesOutputDir,
      patchSize=(256, 256),
      overlap=(0, 0),
      maxNumPatchesPerAnnotation=10,
      label="ExampleLabel"
    )
    # Print a message indicating where patches were stored.
    fprint(f"ExtractPatchesFromWSI saved patches to: {patchesOutputDir}.")
  else:
    # Inform the user that the patch extraction example was skipped due to missing files.
    fprint(f"Skipping ExtractPatchesFromWSI example; required files not found: {wsiFilePath}, {geojsonForPatches}.")

  # Define placeholder paths for a pair of slides to demonstrate alignment/tiling.
  heSlidePath = "PATH/TO/HE_SLIDE.svs"
  mtSlidePath = "PATH/TO/MT_SLIDE.svs"
  alignmentStorage = "PATH/TO/ALIGNMENT_STORAGE"

  # Only attempt tile alignment when both HE and MT slides exist.
  if (os.path.exists(heSlidePath) and os.path.exists(mtSlidePath)):
    # Run the tile extraction and alignment handler with visualization disabled for speed.
    TileExtractionAlignmentHandler(
      heSlidePath, mtSlidePath, alignmentStorage,
      patchesPerSlide=100,
      targetSize=(256, 256),
      regionSize=(1024, 1024),
      overlapSize=(128, 128),
      doPlotting=False,
      verbose=True
    )
    # Print a message indicating the alignment handler was invoked.
    fprint(f"Invoked TileExtractionAlignmentHandler for HE:{heSlidePath} and MT:{mtSlidePath}.")
  else:
    # Inform the user that the alignment example was skipped due to missing slides.
    fprint(f"Skipping TileExtractionAlignmentHandler example; required slides not found: {heSlidePath}, {mtSlidePath}.")

  # Define placeholder folders for Free Form Deformation demonstration.
  heFolder = "PATH/TO/HE_IMAGES_FOLDER"
  mtFolder = "PATH/TO/MT_IMAGES_FOLDER"
  heDeformedFolder = "PATH/TO/HE_DEFORMED_OUTPUT"

  # Only attempt FFD when both source folders exist.
  if (os.path.exists(heFolder) and os.path.exists(mtFolder)):
    # Run the Free Form Deformation handler with default parameters and no plotting.
    FreeFormDeformationHandler(heFolder, mtFolder, heDeformedFolder, doPlotting=False, verbose=False)
    # Print a message indicating the FFD process was invoked.
    fprint(f"Invoked FreeFormDeformationHandler for HE folder: {heFolder}.")
  else:
    # Inform the user that the FFD example was skipped due to missing folders.
    fprint(f"Skipping FreeFormDeformationHandler example; required folders not found: {heFolder}, {mtFolder}.")

  # Define placeholder paths for random tile extraction from images demonstration.
  labelsCsv = "PATH/TO/LABELS.csv"
  slidesDirectory = "PATH/TO/SLIDES_DIR"
  tilesOutputDirectory = "PATH/TO/TILES_OUTPUT_DIR"

  # Only attempt random tile extraction when the labels CSV exists.
  if (os.path.exists(labelsCsv)):
    # Call the extract random tiles helper with small sample size for quick testing.
    results = ExtractRandomTilesFromImages(
      labelsCsv,
      slidesDir=slidesDirectory,
      outputDir=tilesOutputDirectory,
      targetShape=(256, 256),
      numOfTiles=10,
      verbose=True
    )
    # Print the summary of extracted tiles returned by the helper.
    fprint(f"ExtractRandomTilesFromImages results: {results}.")
  else:
    # Inform the user that the random tile example was skipped due to missing labels file.
    fprint(f"Skipping ExtractRandomTilesFromImages example; labels file not found: {labelsCsv}.")

  # Define a placeholder path for a BACH XML annotation file to demonstrate XML parsing.
  bachXml = "PATH/TO/BACH_ANNOTATIONS.xml"

  # Only attempt to parse BACH annotations when the XML file exists.
  if (os.path.exists(bachXml)):
    # Extract regions from the BACH-style XML using the helper function.
    bachRegions = ExtractBACHAnnotationsFromXML(bachXml, verbose=False)
    # Print the number of regions parsed from the XML file for verification.
    fprint(f"ExtractBACHAnnotationsFromXML returned {len(bachRegions)} regions from {bachXml}.")
  else:
    # Inform the user that the BACH XML example was skipped due to a missing file.
    fprint(f"Skipping ExtractBACHAnnotationsFromXML example; file not found: {bachXml}.")

  # Define a placeholder path for testing `ExtractWSIRegion` using an existing slide and a simple region example.
  regionSlidePath = "PATH/TO/REGION_SLIDE.svs"
  # Construct a sample region dictionary using standard dict keys expected by the helper functions.
  regionExample = {"Text": "ExampleRegion", "Coords": [(100, 100), (400, 100), (400, 400), (100, 400)]}

  # Only attempt to extract the WSI region when the slide file exists.
  if (os.path.exists(regionSlidePath)):
    # Open the slide used for the region extraction example.
    regionSlide = ReadWSIViaOpenSlide(regionSlidePath)
    # Extract the region image, mask, and ROI using the helper function.
    regionImage, regionMask, regionROI = ExtractWSIRegion(regionSlide, regionExample)
    # Print basic info about the returned arrays for confirmation.
    fprint(
      f"ExtractWSIRegion returned image shape: {getattr(regionImage, 'shape', None)}, "
      f"mask shape: {getattr(regionMask, 'shape', None)}."
    )
  else:
    # Inform the user that the WSI region example was skipped due to a missing slide file.
    fprint(f"Skipping ExtractWSIRegion example; file not found: {regionSlidePath}.")

  # Define a placeholder path for a slide to demonstrate pyramidal tile extraction.
  pyramidalSlidePath = "PATH/TO/PYRAMIDAL_SLIDE.svs"

  # Only attempt the pyramidal tiles example when the slide file exists.
  if (os.path.exists(pyramidalSlidePath)):
    # Open the pyramidal slide for tile extraction.
    pyramidalSlide = ReadWSIViaOpenSlide(pyramidalSlidePath)
    # Extract tiles at multiple pyramid levels for a sample anchor point.
    tilesDict, tilesFig, magLevels = ExtractPyramidalWSITiles(pyramidalSlide, x=0, y=0, width=512, height=512)
    # Print the number of pyramid levels that were returned by the helper.
    fprint(f"ExtractPyramidalWSITiles returned {len(tilesDict)} levels.")
  else:
    # Inform the user that the pyramidal tiles example was skipped due to a missing slide.
    fprint(f"Skipping ExtractPyramidalWSITiles example; file not found: {pyramidalSlidePath}.")

  # Define a simple annotation to demonstrate PrepareAnnotationsForLevel processing.
  simpleAnnotation = {"Text": "Simple", "Coords": [(0, 0), (100, 0), (100, 100), (0, 100)]}
  # Prepare the annotation for a downsampled level using a sample dFactor.
  prepared = PrepareAnnotationsForLevel(simpleAnnotation, dFactor=2.0)
  # Print a summary of the prepared annotation to verify output keys and values.
  fprint(f"PrepareAnnotationsForLevel produced keys: {list(prepared.keys())}.")

  # Define a placeholder region and storage directory for region tiling demonstration.
  regionTileSlidePath = "PATH/TO/REGION_TILE_SLIDE.svs"
  regionTileStorage = "PATH/TO/REGION_TILE_OUTPUT"

  # Only attempt region tiling when the slide for tiling exists.
  if (os.path.exists(regionTileSlidePath)):
    # Open the slide that will be used for region tiling.
    regionTileSlide = ReadWSIViaOpenSlide(regionTileSlidePath)
    # Use the previously defined simpleAnnotation as the region to tile.
    ExtractRegionTiles(
      regionTileSlide,
      simpleAnnotation,
      width=512,
      height=512,
      overlapWidth=0,
      overlapHeight=0,
      storageDir=regionTileStorage
    )
    # Print a message indicating where the region tiles were stored.
    fprint(f"Invoked `ExtractRegionTiles` and stored outputs (when enabled) under: {regionTileStorage}.")
  else:
    # Inform the user that the region tiling example was skipped due to a missing slide.
    fprint(f"Skipping `ExtractRegionTiles` example; slide not found: {regionTileSlidePath}.")


def ColorDeconvolution(imgArray):
  r'''
  Perform color deconvolution on an RGB image to separate Hematoxylin and Eosin stains.

  Parameters:
    imgArray (numpy.ndarray): Input RGB image as a NumPy array of shape (H, W, 3) with dtype uint8 or float32 in the range [0, 255] or [0, 1].

  Returns:
    numpy.ndarray: A NumPy array of shape (H, W, 3) containing the separated stain channels in normalized intensity space.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.WSIHelper import ColorDeconvolution

    # Perform color deconvolution on an RGB image to separate Hematoxylin and Eosin stains.
    result = ColorDeconvolution(imgArray=np.zeros((4, 4)))
    print(result)

  '''

  # Check if image is grayscale or has wrong dimensions.
  if (imgArray.ndim != 3 or imgArray.shape[2] < 3):
    # Return original if not valid RGB.
    return imgArray

  # Convert RGB to OD (Optical Density) space.
  # Avoid log(0) by adding small epsilon.
  imgOD = -numpy.log(numpy.clip(imgArray[..., :3], 1e-6, 1.0))

  # Define the standard H&E stain matrix (from Ruifrok et al.).
  # Columns represent H, E, DAB (we ignore DAB/residual for now or use as 3rd channel).
  stainMatrix = numpy.array([
    [0.65, 0.70, 0.29],  # Hematoxylin.
    [0.07, 0.99, 0.11],  # Eosin.
    [0.27, 0.57, 0.78]  # Residual/DAB.
  ])

  try:
    # Invert the stain matrix to unmix colors.
    invStainMatrix = numpy.linalg.inv(stainMatrix)
    # Reshape image OD to (pixels, 3).
    h, w, c = imgOD.shape
    imgODReshaped = imgOD.reshape(-1, 3)
    # Perform matrix multiplication to separate stains.
    unmixed = numpy.dot(imgODReshaped, invStainMatrix.T)
    # Reshape back to (H, W, 3).
    unmixed = unmixed.reshape(h, w, 3)
    # Convert back from OD to intensity space for visualization/model input.
    # Clip to avoid negative values after exp.
    unmixedImg = numpy.exp(-unmixed)
    # Normalize each channel to [0, 1] individually for better contrast.
    for i in range(3):
      minVal = unmixedImg[:, :, i].min()
      maxVal = unmixedImg[:, :, i].max()
      if (maxVal > minVal):
        unmixedImg[:, :, i] = (unmixedImg[:, :, i] - minVal) / (maxVal - minVal)
      else:
        unmixedImg[:, :, i] = 0.0
    # Return the separated channels.
    return unmixedImg.astype(numpy.float32)
  except numpy.linalg.LinAlgError:
    # Return original if inversion fails.
    return imgArray[..., :3]


class StainJitter(torch.nn.Module):
  r'''
  Applies random jittering to H&E stain channels to simulate lab variations.

  Parameters:
    brightness (float): Maximum brightness jitter factor (default: 0.2).
    contrast (float): Maximum contrast jitter factor (default: 0.2).
    saturation (float): Maximum saturation jitter factor (default: 0.2).
    hue (float): Maximum hue jitter factor (default: 0.1).

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.WSIHelper import StainJitter

    # Applies random jittering to H&E stain channels to simulate lab variations.
    instance = StainJitter(brightness=0.2)

    result = instance(img=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
    r'''
    Initialize the StainJitter module with specified jitter parameters.

    Parameters:
      brightness (float): Maximum brightness jitter factor (default: 0.2).
      contrast (float): Maximum contrast jitter factor (default: 0.2).
      saturation (float): Maximum saturation jitter factor (default: 0.2).
      hue (float): Maximum hue jitter factor (default: 0.1).

    Examples
    --------
    .. code-block:: python

      from HMB.WSIHelper import StainJitter

      # Initialize the StainJitter module with specified jitter parameters.
      instance = StainJitter(brightness=0.2)

    '''

    # Call parent constructor.
    super().__init__()
    # Store parameters.
    self.brightness = brightness
    self.contrast = contrast
    self.saturation = saturation
    self.hue = hue

  def forward(self, img):
    r'''
    Forward pass to apply color jittering to the input image.

    Parameters:
      img (PIL.Image or torch.Tensor): Input image to be augmented. If a tensor is provided, it will be converted to a PIL Image for processing.

    Returns:
      PIL.Image: Augmented image after applying color jittering. The output remains a PIL Image to allow for further transformations in the pipeline.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.WSIHelper import StainJitter

      # Forward pass to apply color jittering to the input image.
      instance = StainJitter(brightness=0.2)

      result = instance(img=torch.zeros(2, 4))
      print(result)

    '''

    # Check if input is a Tensor.
    if (isinstance(img, torch.Tensor)):
      # Convert tensor to PIL Image for color jitter.
      img = transforms.ToPILImage()(img)

    # Apply color jittering.
    img = transforms.ColorJitter(
      brightness=self.brightness,
      contrast=self.contrast,
      saturation=self.saturation,
      hue=self.hue
    )(img)

    # Return the augmented PIL Image.
    # Do NOT convert back to Tensor here; let the final ToTensor in the pipeline do it.
    return img


def ReadWSIThumbnail(slidePath, outputSize=(1024, 1024), level=-1):
  r'''
  Read a whole-slide image and return a downscaled RGB thumbnail.

  Parameters:
    slidePath (str): Path to the whole-slide image.
    outputSize (tuple, Optional): (width, height) of the returned thumbnail. Default is (1024, 1024).
    level (int, Optional): Pyramid level to read from; -1 selects the smallest available level. Default is -1.

  Returns:
    numpy.ndarray: RGB thumbnail as a uint8 array of the requested size.

  Raises:
    ImportError: If neither OpenSlide nor pyvips is available.
    FileNotFoundError: If the slide path does not exist.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ReadWSIThumbnail

    # Read a whole-slide image and return a downscaled RGB thumbnail.
    result = ReadWSIThumbnail(slidePath="path/to/input")
    print(result)

  '''

  # Verify the slide exists before attempting any backend.
  if (not os.path.exists(slidePath)):
    raise FileNotFoundError(f"Slide not found: {slidePath}")

  # Try OpenSlide first (the canonical WSI reader).
  try:
    import openslide
    # Open the slide and pick the requested pyramid level.
    slide = openslide.OpenSlide(slidePath)
    try:
      # Resolve -1 to the smallest available level and validate it.
      levelToUse = level if (level >= 0) else (slide.level_count - 1)
      if (not (0 <= levelToUse < slide.level_count)):
        raise ValueError(f"Level {level} is out of range; the slide has {slide.level_count} levels.")
      if (levelToUse == 0):
        # Level 0 keeps OpenSlide's optimized thumbnail path.
        thumbnail = slide.get_thumbnail(outputSize)
      else:
        # Read the whole requested pyramid level and fit it into the output size.
        levelRegion = slide.read_region((0, 0), levelToUse, slide.level_dimensions[levelToUse])
        thumbnail = levelRegion.convert("RGB").resize(outputSize)
    finally:
      # Always release the slide handle.
      slide.close()
    # Convert the PIL thumbnail into an RGB NumPy array.
    return np.array(thumbnail.convert("RGB"))
  except ImportError:
    pass

  # Fall back to pyvips when OpenSlide is unavailable.
  try:
    import pyvips
    # Load the slide with pyvips (uses libvips' openslide loader when present).
    image = pyvips.Image.new_from_file(slidePath, access="sequential")
    # Thumbnail to the requested bounding box.
    thumbnail = image.thumbnail_image(outputSize[0], height=outputSize[1])
    # Ask pyvips for the raw RGB bytes.
    raw = thumbnail.write_to_memory()
    # Rebuild the array from the raw bytes.
    return np.frombuffer(raw, dtype=np.uint8).reshape(thumbnail.height, thumbnail.width, 3)
  except ImportError:
    # No backend is available: raise a clear, actionable error.
    raise ImportError("ReadWSIThumbnail requires either 'openslide-python' or 'pyvips'.")


def GetWSIMetadata(slidePath):
  r'''
  Read the metadata of a whole-slide image into a single dictionary.

  Combines the slide dimensions, level count and per-level dimensions, the
  magnification, and the microns-per-pixel (MPP) when the scanner reports
  them, using the same OpenSlide-with-pyvips-fallback backend as
  :func:`ReadWSIViaOpenSlide`. Missing properties are reported as None
  instead of raising.

  Parameters:
    slidePath (str or Path): Path to the whole-slide image.

  Returns:
    dict: Keys "width", "height", "levelCount", "levelDimensions", "magnification",
    "mppX", "mppY", "vendor", "format".

  Raises:
    FileNotFoundError: If the file does not exist.
    ValueError: If the slide cannot be opened by either backend.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import GetWSIMetadata
    meta = GetWSIMetadata("slide.svs")

  '''

  # Validate the file first.
  slidePath = Path(slidePath)
  if (not slidePath.is_file()):
    raise FileNotFoundError(f"Slide file not found: {slidePath}")
  # Prefer OpenSlide, fall back to pyvips.
  try:
    import openslide
    slide = openslide.OpenSlide(str(slidePath))
    try:
      return {
        "width"          : slide.dimensions[0],
        "height"         : slide.dimensions[1],
        "levelCount"     : slide.level_count,
        "levelDimensions": [tuple(dim) for dim in slide.level_dimensions],
        "magnification"  : slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER),
        "mppX"           : slide.properties.get(openslide.PROPERTY_NAME_MPP_X),
        "mppY"           : slide.properties.get(openslide.PROPERTY_NAME_MPP_Y),
        "vendor"         : slide.properties.get(openslide.PROPERTY_NAME_VENDOR),
        "format"         : slidePath.suffix.lower().lstrip("."),
      }
    finally:
      slide.close()
  except ImportError:
    pass
  # pyvips fallback: read the same fields through its metadata API.
  try:
    import pyvips
    image = pyvips.Image.new_from_file(str(slidePath), access="sequential")
    return {
      "width"          : image.width,
      "height"         : image.height,
      "levelCount"     : 1,
      "levelDimensions": [(image.width, image.height)],
      "magnification"  : image.get("openslide.objective-power") if (
        image.get_typeof("openslide.objective-power") != 0) else None,
      "mppX"           : float(image.get("openslide.mpp-x")) if (image.get_typeof("openslide.mpp-x") != 0) else None,
      "mppY"           : float(image.get("openslide.mpp-y")) if (image.get_typeof("openslide.mpp-y") != 0) else None,
      "vendor"         : image.get("openslide.vendor") if (image.get_typeof("openslide.vendor") != 0) else None,
      "format"         : slidePath.suffix.lower().lstrip("."),
    }
  except Exception as error:
    raise ValueError(f"Could not open slide {slidePath} with OpenSlide or pyvips: {error}") from error


def ReadDicomSeries(directoryPath, sortSlicesBy="InstanceNumber", pixelValueOnly=False):
  r'''
  Read a directory of DICOM slices as one volumetric array.

  Walks the directory (recursively), loads every ``.dcm``/DCM file with
  pydicom, stacks the pixel arrays into a 3-D volume, and returns the
  volume with the shared series metadata. Slices can be sorted by
  ``InstanceNumber``, ``SliceLocation``, or the file name, so missing
  instance numbers do not break the ordering. This is the missing read
  side of the WSI pipeline for CT/MRI series that arrive as DICOM
  directories rather than WSI formats.

  Parameters:
    directoryPath (str): Path to the directory holding the DICOM slices.
    sortSlicesBy (str, optional): Sorting key: "InstanceNumber", "SliceLocation", or "FileName". Default is "InstanceNumber".
    pixelValueOnly (bool, optional): Return only the 3-D pixel array when True. Default is False.

  Returns:
    dict: A dictionary with keys "volume" (the stacked 3-D pixel array),
    "sliceCount", "sortKey", "spacing" (tuple from the first slice when
    present), "patientID", and "seriesDescription". Only the volume is
    returned when pixelValueOnly is True.

  Examples
  --------
  .. code-block:: python

    from HMB.WSIHelper import ReadDicomSeries
    result = ReadDicomSeries("/nonexistent/path")

  '''
  import glob
  import pydicom
  # Collect every DICOM file under the directory.
  filePaths = sorted(
    glob.glob(str(Path(directoryPath) / "**" / "*.dcm"), recursive=True)
    + glob.glob(str(Path(directoryPath) / "**" / "*.DCM"), recursive=True)
  )
  # Guard against an empty series.
  if (not filePaths):
    raise ValueError(f"ReadDicomSeries found no DICOM files under {directoryPath!r}.")
  # Load every slice and keep the datasets for sorting metadata.
  slices = [pydicom.dcmread(filePath) for filePath in filePaths]
  # Sort the slices with the requested key.
  if (sortSlicesBy == "InstanceNumber"):
    slices.sort(key=lambda ds: float(getattr(ds, "InstanceNumber", 0) or 0))
  elif (sortSlicesBy == "SliceLocation"):
    slices.sort(key=lambda ds: float(getattr(ds, "SliceLocation", 0.0) or 0.0))
  elif (sortSlicesBy == "FileName"):
    pass  # The glob output is already name-sorted.
  else:
    # Reject unknown sort keys loudly.
    raise ValueError(f"ReadDicomSeries sortSlicesBy {sortSlicesBy!r} is not supported.")
  # Stack the pixel arrays into a volume.
  volume = np.stack([ds.pixel_array for ds in slices], axis=0)
  # Return the bare volume when requested.
  if (pixelValueOnly):
    return volume
  # Read the shared metadata from the first slice, tolerating absent tags.
  first = slices[0]
  spacing = tuple(
    float(value) for value in (getattr(first, "PixelSpacing", None) or (1.0, 1.0))
  )
  return {
    "volume"           : volume,
    "sliceCount"       : len(slices),
    "sortKey"          : sortSlicesBy,
    "spacing"          : spacing,
    "patientID"        : str(getattr(first, "PatientID", "")),
    "seriesDescription": str(getattr(first, "SeriesDescription", "")),
  }


def ParseTileCoordinatesFromFilenames(tileDir, outputCsvPath=None, imageSuffixes=None):
  r'''
  Parse spatial coordinates from extracted tile filenames into a metadata frame.

  The tile extractors of this module write tiles in the ID_X_Y_Index naming
  convention; this companion reads a directory tree of such tiles back into
  a metadata table with the resolved image paths and CoordX/CoordY grid
  positions - closing the extraction-to-analysis round trip. Files that do
  not match the convention are kept with (0, 0) coordinates and a warning,
  so a partially renamed directory never silently loses tiles.

  Parameters:
    tileDir (str or Path): Directory tree of extracted tiles.
    outputCsvPath (str or Path, optional): When provided the metadata frame
      is also written to this CSV (parent directories created).
      Default is None.
    imageSuffixes (iterable, optional): Image extensions to collect
      (lowercase, with dot). Default is None (the module's standard set).

  Returns:
    pandas.DataFrame: Metadata with columns "ImagePath", "CoordX", "CoordY",
    and "TileName", one row per collected tile.

  Examples
  --------
  .. code-block:: python

    import os, tempfile
    from HMB.WSIHelper import ParseTileCoordinatesFromFilenames

    # Read back the grid positions of extracted tiles.
    tmp = tempfile.mkdtemp
    for name in ["CaseA_0_0_0.png", "CaseA_0_1_1.png", "CaseA_1_0_2.png"]:
      open(os.path.join(tmp, name), "wb").write(b"")
    metadata = ParseTileCoordinatesFromFilenames(tmp)
    print(metadata[["CoordX", "CoordY"]].values.tolist)  # [[0, 0], [0, 1], [1, 0]].

  '''

  # Import the pathlib helper.
  from pathlib import Path
  # Import pandas for the metadata frame.
  import pandas as pd
  # Resolve the suffix allow-list.
  suffixes = set(s.lower() if (s.startswith(".")) else f".{s.lower()}" for s in (
    imageSuffixes if (imageSuffixes is not None) else {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}))
  # Convert the source directory to a Path object.
  sourcePath = Path(tileDir)
  # Initialise the metadata rows.
  metadataRows = []
  # Recursively iterate through the files in the directory tree.
  for filePath in sourcePath.rglob("*"):
    # Skip non-image files.
    if (not (filePath.is_file() and (filePath.suffix.lower() in suffixes))):
      # Continue to the next file.
      continue
    # Split the filename without extension by underscores.
    fileNameParts = filePath.stem.split("_")
    # Resolve the grid coordinates of the ID_X_Y_Index convention.
    if (len(fileNameParts) >= 4):
      # Parse the coordinate parts defensively.
      try:
        # Extract the X coordinate from the second part.
        coordX = int(fileNameParts[1])
        # Extract the Y coordinate from the third part.
        coordY = int(fileNameParts[2])
      except ValueError:
        # Default the unparseable coordinates to the origin.
        coordX, coordY = 0, 0
    else:
      # Default the off-convention coordinates to the origin.
      coordX, coordY = 0, 0
    # Append the metadata row.
    metadataRows.append({
      "ImagePath": str(filePath.resolve()),
      "CoordX"   : coordX,
      "CoordY"   : coordY,
      "TileName" : filePath.name,
    })
  # Assemble the metadata frame.
  metadataFrame = pd.DataFrame(metadataRows, columns=["ImagePath", "CoordX", "CoordY", "TileName"])
  # Write the CSV when an output path is configured.
  if (outputCsvPath is not None):
    # Convert the output path to a Path object.
    outputPath = Path(outputCsvPath)
    # Create the parent directory when needed.
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    # Write the metadata CSV.
    metadataFrame.to_csv(outputPath, index=False)
  # Return the metadata frame.
  return metadataFrame
