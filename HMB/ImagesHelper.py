r'''
Helper module of the HMB Helpers Package covering images helper.

'''

# Import the required libraries.
import PIL  # Import OpenCV and PIL for image processing.
import cv2
import math
import matplotlib.pyplot as plt  # Import matplotlib for plotting.
import numpy as np  # Import numpy for numerical operations.
import os
# Import specific modules from PIL for image handling, enhancements, and drawing.
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
from typing import Any, Iterable, Optional

from HMB.LoggingHelper import fprint  # Import custom print function from HMB utilities.


def ReadImage(path, newSize=(256, 256)):
  r'''
  Read and preprocess an image from a given path.

  Parameters:
    path (str): The file path to the image.
    newSize (tuple): The desired size to resize the image to (default is (256, 256)).

  Returns:
    numpy.ndarray: The preprocessed image as a NumPy array.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ReadImage

    # Read and preprocess an image from a given path.
    result = ReadImage(path="path/to/input")
    print(result)

  '''

  # Decode the path.
  path = path.decode()

  # Read the image.
  img = cv2.imread(path, cv2.IMREAD_COLOR)

  # Resize the image.
  img = cv2.resize(img, newSize)

  # Normalize the image.
  img = img / 255.0

  # Return the image.
  return img


def ReadMask(path, newSize=(256, 256)):
  r'''
  Read and preprocess a mask from a given path.

  Parameters:
    path (str): The file path to the mask.
    newSize (tuple): The desired size to resize the mask to (default is (256, 256)).

  Returns:
    numpy.ndarray: The preprocessed mask as a NumPy array.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ReadMask

    # Read and preprocess a mask from a given path.
    result = ReadMask(path="path/to/input")
    print(result)

  '''

  # Decode the path.
  path = path.decode()

  # Read the mask.
  mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

  # Resize the mask.
  mask = cv2.resize(mask, newSize)

  # Normalize the mask.
  mask = mask / 255.0

  # Expand the mask dimensions.
  mask = np.expand_dims(mask, axis=-1)

  # Return the mask.
  return mask


def ReadVolume(caseImgPaths, caseSegPaths, raiseErrors=True):
  r'''
  Read and preprocess a 3D volume from a set of 2D slices and their corresponding segmentation masks.

  Parameters:
    caseImgPaths (list): List of paths to the 2D slices of the volume.
    caseSegPaths (list): List of paths to the segmentation masks of the slices.

  Returns:
    numpy.ndarray: A 3D NumPy array representing the preprocessed volume.

  Raises:
    FileNotFoundError: If any of the image or segmentation files are not found.
    ValueError: If a cropped image is empty and raiseErrors is set to True.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ReadVolume

    # Read and preprocess a 3D volume from a set of 2D slices and their corresponding segmentation mas...
    result = ReadVolume(
      caseImgPaths=[1, 2, 3],
      caseSegPaths=[1, 2, 3],
    )
    print(result)

  '''

  # Initialize a list to store the cropped slices.
  volumeCropped = []

  # Loop through each slice and its corresponding segmentation mask.
  for i in range(len(caseImgPaths)):
    # Check if the files exist.
    if (not os.path.exists(caseImgPaths[i])) or (not os.path.exists(caseSegPaths[i])):
      raise FileNotFoundError("One or more files were not found. Please check the file paths.")

    # Load the slice and segmentation mask in grayscale mode.
    caseImg = cv2.imread(caseImgPaths[i], cv2.IMREAD_GRAYSCALE)  # Load the slice.
    caseSeg = cv2.imread(caseSegPaths[i], cv2.IMREAD_GRAYSCALE)  # Load the segmentation mask.

    # Extract the Region of Interest (ROI) using the segmentation mask.
    roi = cv2.bitwise_and(caseImg, caseSeg)  # Apply bitwise AND operation to extract the ROI.

    # Crop the ROI to remove unnecessary background.
    x, y, w, h = cv2.boundingRect(roi)  # Get the bounding box coordinates of the ROI.
    cropped = roi[y:y + h, x:x + w]  # Crop the ROI using the bounding box coordinates.

    if (np.sum(cropped) <= 0):
      # Raise an error if the cropped image is empty and raiseErrors is True.
      if (raiseErrors):
        raise ValueError("The cropped image is empty. Please check the segmentation mask.")
      else:
        # If raiseErrors is False, skip the empty slice and continue processing.
        continue

    # Append the cropped slice to the list.
    volumeCropped.append(cropped)

  # Determine the maximum width and height across all cropped slices.
  maxWidth = np.max([cropped.shape[1] for cropped in volumeCropped])  # Maximum width.
  maxHeight = np.max([cropped.shape[0] for cropped in volumeCropped])  # Maximum height.

  # Pad each cropped slice to match the maximum width and height.
  for i in range(len(volumeCropped)):
    # Calculate the padding size.
    deltaWidth = maxWidth - volumeCropped[i].shape[1]  # Horizontal padding.
    deltaHeight = maxHeight - volumeCropped[i].shape[0]  # Vertical padding.

    # Add padding to the cropped image and place the image in the center.
    padded = cv2.copyMakeBorder(
      volumeCropped[i],  # Image to pad.
      deltaHeight // 2,  # Top padding.
      deltaHeight - deltaHeight // 2,  # Bottom padding.
      deltaWidth // 2,  # Left padding.
      deltaWidth - deltaWidth // 2,  # Right padding.
      cv2.BORDER_CONSTANT,  # Padding type.
      value=0  # Padding value.
    )

    # Replace the cropped slice with the padded slice.
    volumeCropped[i] = padded.copy()

  # Convert the list of slices to a 3D NumPy array.
  volumeCropped = np.array(volumeCropped)

  return volumeCropped  # Return the preprocessed 3D volume.


def ReadVolumeSpecificClasses(caseImgPaths, caseSegPaths, specificClasses=None):
  r'''
  Read and preprocess a 3D volume from a set of 2D slices and their corresponding segmentation masks.

  Parameters:
    caseImgPaths (list): List of file paths to medical image slices in BMP format.
    caseSegPaths (list): List of file paths to segmentation masks matching the slices.
    specificClasses (list): List of specific classes to include in the segmentation. If empty, all classes are included.

  Returns:
    numpy.ndarray: 3D array of preprocessed and aligned medical imaging data.

  Raises:
    FileNotFoundError: If any of the image or segmentation files are not found.
    ValueError: If no slices were successfully processed.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ReadVolumeSpecificClasses

    # Read and preprocess a 3D volume from a set of 2D slices and their corresponding segmentation mas...
    result = ReadVolumeSpecificClasses(
      caseImgPaths=[1, 2, 3],
      caseSegPaths=[1, 2, 3],
    )
    print(result)

  '''
  # Avoid a shared mutable default; copy per call.
  specificClasses = list(specificClasses) if (specificClasses is not None) else []

  # Initialize empty list to store processed slices.
  volumeCropped = []

  # Process each image-segmentation pair in the input lists.
  for i in range(len(caseImgPaths)):
    # Verify both image and segmentation files exist before processing.
    if (not os.path.exists(caseImgPaths[i])) or (not os.path.exists(caseSegPaths[i])):
      raise FileNotFoundError("One or more files were not found. Please check the file paths.")

    # Load grayscale medical image slice (8-bit depth).
    caseImg = cv2.imread(caseImgPaths[i], cv2.IMREAD_GRAYSCALE)
    # Load corresponding binary segmentation mask.
    caseSeg = cv2.imread(caseSegPaths[i], cv2.IMREAD_GRAYSCALE)

    # Check if specific classes are provided for segmentation.
    if (specificClasses):
      # Create a mask for the specific classes.
      mask = np.zeros_like(caseSeg)
      for classId in specificClasses:
        mask[caseSeg == classId] = 255
      caseSeg = mask

    # Extract region of interest using bitwise AND operation between image and mask.
    roi = cv2.bitwise_and(caseImg, caseSeg)

    # Calculate bounding box coordinates of non-zero region in ROI.
    x, y, w, h = cv2.boundingRect(roi)
    # Crop image to tight bounding box around segmented area.
    cropped = roi[y:y + h, x:x + w]

    # Validate cropped slice contains actual data (not just background).
    if (np.sum(cropped) <= 0):
      continue  # Skip empty slices.

    # Add processed slice to volume list.
    volumeCropped.append(cropped)

  # Check if any slices were successfully processed.
  if (len(volumeCropped) == 0):
    raise ValueError("No slices were successfully processed. Please check the input data.")

  # Determine maximum dimensions across all slices for padding alignment.
  maxWidth = np.max([cropped.shape[1] for cropped in volumeCropped])
  maxHeight = np.max([cropped.shape[0] for cropped in volumeCropped])

  # Standardize slice dimensions through symmetric padding.
  for i in range(len(volumeCropped)):
    # Calculate required padding for width and height dimensions.
    deltaWidth = maxWidth - volumeCropped[i].shape[1]
    deltaHeight = maxHeight - volumeCropped[i].shape[0]

    # Apply padding to create uniform slice dimensions.
    padded = cv2.copyMakeBorder(
      volumeCropped[i],
      deltaHeight // 2,  # Top padding (integer division).
      deltaHeight - deltaHeight // 2,  # Bottom padding (remainder).
      deltaWidth // 2,  # Left padding.
      deltaWidth - deltaWidth // 2,  # Right padding.
      cv2.BORDER_CONSTANT,  # Padding style (constant zero values).
      value=0
    )

    # Update volume with padded slice.
    volumeCropped[i] = padded.copy()

  # Convert list of 2D slices into 3D numpy array (z, y, x).
  volumeCropped = np.array(volumeCropped)

  return volumeCropped


def ExtractMultipleObjectsFromROI(
  caseImg,
  caseSeg,
  targetSize=(256, 256),
  cntAreaThreshold=0,
  sortByX=True,
):
  r'''
  Extracts multiple objects from a region of interest (ROI) in a medical image.

  Parameters:
    caseImg (numpy.ndarray): The input medical image.
    caseSeg (numpy.ndarray): The segmentation mask indicating regions of interest.
    targetSize (tuple): The target size for resizing images.
    cntAreaThreshold (int): Minimum contour area to consider for extraction.
    sortByX (bool): Whether to sort extracted regions by their x-coordinate.

  Returns:
    list: A list of extracted regions from the image.

  Raises:
    ValueError: If the segmentation mask is completely black/empty.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ExtractMultipleObjectsFromROI

    # Extracts multiple objects from a region of interest (ROI) in a medical image.
    result = ExtractMultipleObjectsFromROI(
      caseImg=np.zeros((4, 4)),
      caseSeg=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Resize images to standard dimensions using cubic interpolation for quality.
  caseImg = cv2.resize(caseImg, targetSize, interpolation=cv2.INTER_CUBIC)  # Resize scan image.
  caseSeg = cv2.resize(caseSeg, targetSize, interpolation=cv2.INTER_CUBIC)  # Resize mask image.

  # Binarize segmentation mask by thresholding to ensure only 0/255 values.
  caseSeg[caseSeg > 0] = 255  # Convert any positive values to pure white.

  # or you can apply:
  # caseSeg = cv2.threshold(caseSeg, 127, 255, cv2.THRESH_BINARY)[1] # Binarize mask.

  # Perform sanity check on the segmentation mask to ensure valid content.
  if (np.sum(caseSeg) <= 0):  # Calculate sum of all pixel values in mask.
    # Raise error if mask contains no white pixels to prevent empty processing.
    raise ValueError("The mask is completely black/empty. Please check the segmentation mask.")

  # Detect contours in the segmentation mask using simple approximation method.
  contours = cv2.findContours(caseSeg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if (sortByX):  # Check if sorting by x-coordinate is requested.
    # Sort detected contours from left-to-right based on their x-coordinate.
    contours = sorted(contours[0], key=lambda x: cv2.boundingRect(x)[0], reverse=False)
  else:
    # If not sorting, just extract contours without sorting.
    contours = contours[0] if (len(contours) == 2) else contours[1]

  # Initialize empty list to store extracted region-of-interest (ROI) images.
  regions = []

  # Process each detected contour to extract individual anatomical structures.
  for i in range(len(contours)):
    # Calculate the area of the current contour for size filtering.
    cntArea = cv2.contourArea(contours[i])
    # Skip contours smaller than threshold to ignore noise/artifacts.
    if (cntArea <= cntAreaThreshold):
      continue

    # Create blank mask matching image dimensions for current ROI.
    regionMask = np.zeros_like(caseSeg)
    # Select current contour from the list of detected contours.
    regionCnt = contours[i]
    # Fill contour area in the mask to create binary ROI representation.
    cv2.fillPoly(regionMask, [regionCnt], 255)
    # Apply mask to original image to isolate the anatomical structure.
    roi = cv2.bitwise_and(caseImg, regionMask)
    # Calculate bounding box coordinates around the masked region.
    x, y, w, h = cv2.boundingRect(roi)
    # Crop the region from the original image using bounding box coordinates.
    cropped = roi[y:y + h, x:x + w]
    # Add cropped ROI to the collection of extracted regions.
    regions.append(cropped)

  # After collecting regions, resize each to targetSize.
  resized = [cv2.resize(r, targetSize, interpolation=cv2.INTER_CUBIC) for r in regions]
  if (sortByX):
    resized = sorted(resized, key=lambda x: cv2.boundingRect(x)[0] if x.ndim == 2 else 0, reverse=False)
  return resized


def GetEmptyPercentage(img, shape=(256, 256), inverse=False):
  r'''
  Calculate the percentage of empty (black or white) regions in an image.

  The implementation binarizes the image (Otsu) and computes:

  .. math::

    \mathrm{empty\_ratio}(I) = \frac{\#\{p:\; B(p) = 255\}}{H \times W} \times 100\%

  where :math:`B` is the binarized image and :math:`H, W` are the height and width used
  for the area calculation.

  Parameters:
    img (numpy.ndarray): Input RGB image.
    shape (tuple): Desired shape for calculating the percentage.
    inverse (bool): If True, calculates the percentage of non-empty regions instead.

  Returns:
    float: Ratio of empty regions to the total area.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import GetEmptyPercentage

    # Calculate the percentage of empty (black or white) regions in an image.
    result = GetEmptyPercentage(img=np.zeros((4, 4)))
    print(result)

  '''

  # If the image of type Image.Image, convert it to a NumPy array.
  if (isinstance(img, Image.Image)):
    img = np.array(img.copy())

  # Convert the input image to grayscale.
  if (len(img.shape) == 2):
    imgGray = img.copy()
  else:
    imgGray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
  # Convert float images to uint8 range [0,255] for thresholding.
  if (imgGray.dtype == np.float32 or imgGray.dtype == np.float64):
    # Assume image is in [0,1] range; scale to [0,255].
    imgGray = (imgGray * 255.0).clip(0, 255).astype(np.uint8)
  # Resize the grayscale image to the specified shape if needed.
  if ((shape is not None) and (imgGray.shape[0] != shape[0]) or (imgGray.shape[1] != shape[1])):
    imgGray = cv2.resize(imgGray, shape, interpolation=cv2.INTER_CUBIC)

  # If inverse is True, calculate non-empty regions instead.
  if (inverse):
    imgGray = 255 - imgGray

  # Apply Otsu's thresholding to binarize the image.
  # THRESH_BINARY_INV means background will be white (255) and foreground black (0).
  _, thresh = cv2.threshold(imgGray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)

  # Count non-zero pixels (which represent the background in this case).
  backgroundPixels = cv2.countNonZero(thresh)

  # Calculate the ratio of empty (black or white) regions to the total area.
  ratio = backgroundPixels * 100.0 / (shape[0] * shape[1])

  # Ensure the ratio is within the range [0, 100].
  return ratio


def GetEmptyPercentageHistogram(img, shape=(256, 256), inverse=False, thresholdLow=10, thresholdHigh=245):
  r'''
  Calculate the percentage of empty (black or white) regions in an image using histogram analysis.

  The method counts near-black and near-white bins and reports their fraction:

  .. math::

    \mathrm{ratio} = \frac{\sum_{i \in \mathrm{black\_bins}} H(i) + \sum_{i \in \mathrm{white\_bins}} H(i)}{H \times W} \times 100\%

  where :math:`H(i)` is the histogram count for bin :math:`i` and :math:`H, W` are the image dimensions.

  Parameters:
    img (numpy.ndarray): Input RGB image.
    shape (tuple): Desired shape for calculating the percentage.
    inverse (bool): If True, calculates the percentage of non-empty regions instead.
    thresholdLow (int): Threshold for detecting dark regions (default: 10).
    thresholdHigh (int): Threshold for detecting bright regions (default: 245).

  Returns:
    float: Ratio of empty regions to the total area.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import GetEmptyPercentageHistogram

    # Calculate the percentage of empty (black or white) regions in an image using histogram analysis.
    result = GetEmptyPercentageHistogram(img=np.zeros((4, 4)))
    print(result)

  '''

  # Convert the input image to grayscale.
  if (len(np.array(img).shape) == 2):
    imgGray = np.array(img).copy()
  else:
    imgGray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)

  # Resize the grayscale image to the specified shape if needed.
  if ((shape is not None) and (imgGray.shape[0] != shape[0]) or (imgGray.shape[1] != shape[1])):
    imgGray = cv2.resize(imgGray, shape, interpolation=cv2.INTER_CUBIC)

  # If inverse is True, invert the grayscale image.
  if (inverse):
    imgGray = 255 - imgGray  # Invert the grayscale image if inverse is True.

  # Calculate histogram.
  hist = cv2.calcHist([imgGray], [0], None, [256], [0, 256])

  # Calculate empty pixels (near black and near white).
  # Near black pixels (0-10).
  emptyBlack = np.sum(hist[:thresholdLow + 1])

  # Near white pixels (245-255).
  emptyWhite = np.sum(hist[thresholdHigh:])

  # Total empty pixels.
  totalEmpty = emptyBlack + emptyWhite

  # Calculate the ratio of empty regions to the total area.
  totalPixels = shape[0] * shape[1]
  ratio = (totalEmpty * 100.0) / totalPixels

  # Ensure the ratio is within the range [0, 100].
  return min(max(ratio, 0), 100)


def ExtractLargestContour(img):
  r'''
  Extract the largest contour from an image and create a mask.

  Parameters:
    img (numpy.ndarray): Input RGB image.

  Returns:
    tuple: Masked image, contour, mask, and visualization.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ExtractLargestContour

    # Extract the largest contour from an image and create a mask.
    result = ExtractLargestContour(img=np.zeros((4, 4)))
    print(result)

  '''

  # Support grayscale images directly.
  if (len(img.shape) == 2):
    imgGray = img.copy()
    imgColor = cv2.cvtColor(imgGray, cv2.COLOR_GRAY2RGB)
  else:
    imgColor = img.copy()
    imgGray = cv2.cvtColor(imgColor, cv2.COLOR_RGB2GRAY)
  # If the image is completely black, there is no meaningful contour.
  if (np.count_nonzero(imgGray) == 0):
    mask = np.zeros(imgGray.shape, np.uint8)
    draw = imgColor.copy()
    return imgColor, None, mask, draw
  # Apply Gaussian blur to reduce noise using a 5x5 kernel.
  imgGray = cv2.GaussianBlur(imgGray, (5, 5), 0)
  # Apply Otsu's thresholding to create a binary image.
  imgThresh = cv2.threshold(imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
  # Find contours in the binary image using external retrieval mode and simple chain approximation.
  contours, _ = cv2.findContours(
    imgThresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  if (len(contours) == 0):
    mask = np.zeros(imgGray.shape, np.uint8)
    draw = imgColor.copy()
    return imgColor, None, mask, draw
  # Sort the contours by area in descending order.
  contours = sorted(contours, key=cv2.contourArea, reverse=True)[:]
  # Select the largest contour.
  contour = contours[0]
  # Create a mask for the largest contour.
  mask = np.zeros(imgGray.shape, np.uint8)
  # Draw the contour on the mask.
  cv2.drawContours(mask, [contour], -1, 255, -1)
  # Apply the mask to the original image.
  img = cv2.bitwise_and(imgColor, imgColor, mask=mask)
  # Fill any black regions in the masked image with white.
  img[img == 0] = 255
  # Draw the contour on a copy of the image for visualization.
  draw = cv2.drawContours(
    img.copy(), [contour], -1, (0, 255, 0), 2
  )
  # Return the masked image, the contour, the mask, and the visualization.
  return img, contour, mask, draw


def MatchTwoImagesViaSIFT(
  img1,  # First input RGB image.
  img2,  # Second input RGB image.
  shape=(1024, 1024),  # Desired output shape for the aligned images.
  tolerance=0.50,  # Ratio threshold for filtering good matches (default is 0.50).
):
  r'''
  Match two images using SIFT (Scale-Invariant Feature Transform) feature detection.
  This function detects keypoints and computes descriptors for both images,
  then matches them using a brute-force matcher with a ratio test to filter good matches.
  The function returns the aligned images, matches, homography matrix, and output shape.
  This is useful for aligning images that may have different perspectives or scales.

  .. math::

     H = \begin{bmatrix}
         h_{11} & h_{12} & h_{13} \\
         h_{21} & h_{22} & h_{23} \\
         h_{31} & h_{32} & h_{33}
     \end{bmatrix}

  where:
    - :math:`H` is the homography matrix.
    - :math:`h_{ij}` are the elements of the homography matrix.

  Parameters:
    img1 (numpy.ndarray): First input RGB image.
    img2 (numpy.ndarray): Second input RGB image.
    shape (tuple): Desired output shape for the aligned images.
    tolerance (float): Ratio threshold for filtering good matches.

  Returns:
    tuple: Aligned images, matches, homography matrix, and output shape.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import MatchTwoImagesViaSIFT

    # Match two images using SIFT (Scale-Invariant Feature Transform) feature detection.
    result = MatchTwoImagesViaSIFT(
      img1=np.zeros((4, 4)),
      img2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # If no shape is provided, use the maximum dimensions of the input images.
  if (shape is None):
    shape = (
      max(img1.shape[1], img2.shape[1]),
      max(img1.shape[0], img2.shape[0]),
    )
  # Create a SIFT detector.
  sift = cv2.SIFT_create()
  # Detect keypoints and compute descriptors for the first image.
  kp1, des1 = sift.detectAndCompute(img1, None)
  # Detect keypoints and compute descriptors for the second image.
  kp2, des2 = sift.detectAndCompute(img2, None)
  # Create a Brute-Force Matcher.
  bf = cv2.BFMatcher()
  # Match the descriptors using k-nearest neighbors (k=2). k \in {1, 2, 3, ...}.
  # Why k=2 not k=1,3,4,etc.?
  # Because we want to apply the ratio test to filter out poor matches.
  # The ratio test compares the distance of the best match (k=1) to the distance of the second-best match (k=2).
  # If the best match is significantly better than the second-best match, it is considered a good match.
  # This helps to reduce false positives in matching.
  # In short: k=2 is used to apply the ratio test for better match quality.
  # In short: k!=3 because we only need the best and second-best matches for the ratio test.
  matches = bf.knnMatch(des1, des2, k=2)
  # Initialize a list to store good matches.
  good = []
  # Apply the ratio test to filter out poor matches.
  for (m, n) in matches:
    if (m.distance < tolerance * n.distance):
      good.append([m])
  # Extract the coordinates of the matched keypoints in the first image.
  srcPoints = np.float32([kp1[match[0].queryIdx].pt for match in good]).reshape(-1, 1, 2)
  # Extract the coordinates of the matched keypoints in the second image.
  dstPoints = np.float32([kp2[match[0].trainIdx].pt for match in good]).reshape(-1, 1, 2)
  # Compute the homography matrix using RANSAC.
  homography, _ = cv2.findHomography(srcPoints, dstPoints, cv2.RANSAC, 5.0)
  # Warp the first image to align with the second image using the homography.
  img1Trans = cv2.warpPerspective(img1, homography, shape)
  # Fill any black regions in the warped image with white.
  img1Trans[img1Trans == 0] = 255
  # Draw the matches on a new image.
  imgMatches = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good, None, flags=2)
  # Crop the images to the minimum dimensions to ensure they are the same size.
  minShape = (min(img1.shape[1], img2.shape[1]), min(img1.shape[0], img2.shape[0]))
  # Crop the warped image.
  img1Trans = img1Trans[:minShape[1], :minShape[0], :]
  # Crop the second image.
  img2 = img2[:minShape[1], :minShape[0], :]
  # Return the aligned images, the matches, the homography, and the shape.
  return img1Trans, img2, imgMatches, homography, shape


# Match two images using ORB feature detection and alignment.
def MatchTwoImagesViaORB(
  img1,  # First input RGB image.
  img2,  # Second input RGB image.
  shape=(1024, 1024),  # Desired output shape for the aligned images.
  maxNumFeatures=5000,  # Maximum number of features to detect.
  maxGoodMatches=50,  # Maximum number of good matches to consider for alignment.
):
  r'''
  Match two images using ORB (Oriented FAST and Rotated BRIEF) feature detection.
  This function detects keypoints and computes descriptors for both images using ORB,
  then matches them using a brute-force matcher. The function filters the matches to retain
  the best ones and computes a homography matrix to align the images.
  The function returns the aligned images, matches, homography matrix, and output shape.

  .. math::

     H = \begin{bmatrix}
         h_{11} & h_{12} & h_{13} \\
         h_{21} & h_{22} & h_{23} \\
         h_{31} & h_{32} & h_{33}
     \end{bmatrix}

  where:
    - :math:`H` is the homography matrix.
    - :math:`h_{ij}` are the elements of the homography matrix.

  Parameters:
    img1 (numpy.ndarray): First input RGB image.
    img2 (numpy.ndarray): Second input RGB image.
    shape (tuple): Desired output shape for the aligned images.
    maxNumFeatures (int): Maximum number of features to detect.
    maxGoodMatches (int): Maximum number of good matches to use.

  Returns:
    tuple: Aligned images, matches, homography matrix, and output shape.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import MatchTwoImagesViaORB

    # Match two images using ORB (Oriented FAST and Rotated BRIEF) feature detection.
    result = MatchTwoImagesViaORB(
      img1=np.zeros((4, 4)),
      img2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # If no shape is provided, use the maximum dimensions of the input images.
  if (shape is None):
    shape = (
      max(img1.shape[1], img2.shape[1]),
      max(img1.shape[0], img2.shape[0]),
    )
  # Create an ORB detector with the specified maximum number of features.
  orbDetector = cv2.ORB_create(maxNumFeatures)
  # Detect keypoints and compute descriptors for the first image.
  kp1, d1 = orbDetector.detectAndCompute(cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY), None)
  # Detect keypoints and compute descriptors for the second image.
  kp2, d2 = orbDetector.detectAndCompute(cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY), None)
  # Create a Brute-Force Matcher using Hamming distance.
  matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
  # Match the descriptors of the two images.
  matches = list(matcher.match(d1, d2))
  # Sort the matches by distance (best matches first).
  matches = sorted(matches, key=lambda x: x.distance)
  # Select the top N good matches.
  good = matches[:maxGoodMatches]
  # Draw the matches on a new image.
  imgMatches = cv2.drawMatches(img1, kp1, img2, kp2, good, None, flags=2)
  # Extract the coordinates of the matched keypoints in the first image.
  srcPoints = np.float32([kp1[match.queryIdx].pt for match in good]).reshape(-1, 1, 2)
  # Extract the coordinates of the matched keypoints in the second image.
  dstPoints = np.float32([kp2[match.trainIdx].pt for match in good]).reshape(-1, 1, 2)
  # Compute the homography matrix using RANSAC.
  homography, _ = cv2.findHomography(srcPoints, dstPoints, cv2.RANSAC, 5.0)
  # Warp the first image to align with the second image using the homography.
  img1Trans = cv2.warpPerspective(img1, homography, shape)
  # Fill any black regions in the warped image with white.
  img1Trans[img1Trans == 0] = 255
  # Crop the images to the minimum dimensions to ensure they are the same size.
  minShape = (min(img1.shape[1], img2.shape[1]), min(img1.shape[0], img2.shape[0]))
  # Crop the warped image.
  img1Trans = img1Trans[:minShape[1], :minShape[0], :]
  # Crop the second image.
  img2 = img2[:minShape[1], :minShape[0], :]
  # Return the aligned images, the matches, the homography, and the shape.
  return img1Trans, img2, imgMatches, homography, shape


# Perform Free Form Deformation (FFD) using B-spline transformation to align two images.
def FreeFormDeformationImproved(
  imagePath1,  # Path to the source image.
  imagePath2,  # Path to the target image.
  gridSize=None,  # Grid size for the B-spline transform.
  numberOfHistogramBins=50,  # Number of histogram bins for the metric.
  samplingPercentage=0.1,  # Percentage of pixels to sample for the metric.
  learningRate=0.01,  # Learning rate for the optimizer.
  numberOfIterations=500,  # Maximum number of iterations.
  convergenceMinimumValue=1e-6,  # Convergence threshold.
  convergenceWindowSize=10,  # Window size for convergence determination.
):
  r'''
  Perform Free Form Deformation (FFD) using B-spline transformation to align two images.

  Parameters:
    imagePath1 (str): Path to the source image.
    imagePath2 (str): Path to the target image.
    gridSize (list): Grid size for the B-spline transform (default is [10, 10]).
    numberOfHistogramBins (int): Number of histogram bins for the metric (default is 50).
    samplingPercentage (float): Percentage of pixels to sample for the metric (default is 0.1).
    learningRate (float): Learning rate for the optimizer (default is 0.01).
    numberOfIterations (int): Maximum number of iterations for the optimizer (default is 500).
    convergenceMinimumValue (float): Convergence threshold for the optimizer (default is 1e-6).
    convergenceWindowSize (int): Window size for convergence determination (default is 10).

  Returns:
    tuple: A tuple containing the original source image, target image, and deformed image.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import FreeFormDeformationImproved

    # Perform Free Form Deformation (FFD) using B-spline transformation to align two images.
    result = FreeFormDeformationImproved(
      imagePath1="example",
      imagePath2="example",
    )
    print(result)

  '''
  # Avoid a shared mutable default; copy per call.
  gridSize = list(gridSize) if (gridSize is not None) else [10, 10]

  import SimpleITK as sitk  # Import SimpleITK for image registration and transformation.

  # Load the source and target images using PIL.
  image1 = PIL.Image.open(imagePath1)  # Open the source image from the given file path.
  image2 = PIL.Image.open(imagePath2)  # Open the target image from the given file path.

  # Convert the images to grayscale for easier processing.
  sourceGray = np.array(image1.convert("L"))  # Convert the source image to grayscale.
  targetGray = np.array(image2.convert("L"))  # Convert the target image to grayscale.

  # Convert the grayscale images to float32 for numerical processing.
  sourceChannel = sourceGray.astype(np.float32)  # Ensure the source image is in float32 format.
  targetChannel = targetGray.copy().astype(np.float32)  # Ensure the target image is in float32 format.

  # Convert the NumPy arrays to SimpleITK images for registration.
  sourceChannel = sitk.GetImageFromArray(sourceChannel)  # Convert the source image to a SimpleITK image.
  targetChannel = sitk.GetImageFromArray(targetChannel)  # Convert the target image to a SimpleITK image.

  # Define the B-spline transform for the grid (Free Form Deformation).
  initialTransform = sitk.BSplineTransformInitializer(targetChannel, gridSize)  # Initialize the B-spline transform.

  # Define the registration method for aligning the images.
  registrationMethod = sitk.ImageRegistrationMethod()  # Create an instance of the registration method.
  # Use Mattes Mutual Information as the similarity metric for registration.
  registrationMethod.SetMetricAsMattesMutualInformation(numberOfHistogramBins=numberOfHistogramBins)
  # Use regular sampling for the metric to reduce computation time.
  registrationMethod.SetMetricSamplingStrategy(registrationMethod.REGULAR)  # Set the sampling strategy.
  # Set the sampling percentage for the metric to balance accuracy and speed.
  registrationMethod.SetMetricSamplingPercentage(samplingPercentage)  # Set the sampling percentage.
  # Use linear interpolation for resampling during registration.
  registrationMethod.SetInterpolator(sitk.sitkLinear)  # Set the interpolation method.
  # Use gradient descent as the optimizer for minimizing the registration error.
  registrationMethod.SetOptimizerAsGradientDescent(
    learningRate=learningRate,  # Learning rate for the optimizer.
    numberOfIterations=numberOfIterations,  # Maximum number of iterations.
    convergenceMinimumValue=convergenceMinimumValue,  # Convergence threshold.
    convergenceWindowSize=convergenceWindowSize,  # Window size for convergence determination.
  )
  # Set the optimizer scales based on physical shifts to improve optimization stability.
  registrationMethod.SetOptimizerScalesFromPhysicalShift()  # Adjust optimizer scales dynamically.
  # Set the initial transform for the registration process.
  registrationMethod.SetInitialTransform(initialTransform)  # Provide the initial B-spline transform.

  # Execute the registration to compute the optimal transform.
  transform = registrationMethod.Execute(targetChannel, sourceChannel)  # Perform the registration.

  # Initialize the deformed image with the same size as the source image.
  deformed = np.zeros_like(np.array(image1)).astype(np.float32)  # Pre-allocate memory for the deformed image.
  source = np.array(image1)  # Convert the source image to a NumPy array for processing.

  # Apply the transform to each channel (RGB) of the source image.
  for i in range(deformed.shape[2]):  # Loop through each channel (e.g., Red, Green, Blue).

    # Extract the current channel from the source image.
    sourceChannel = source[:, :, i].copy().astype(np.float32)  # Extract and convert the channel to float32.
    sourceChannel = sitk.GetImageFromArray(sourceChannel)  # Convert the channel to a SimpleITK image.

    # Define the resampler for applying the computed transform.
    resampler = sitk.ResampleImageFilter()  # Create a resampler object.
    resampler.SetTransform(transform)  # Set the computed transform for resampling.
    resampler.SetDefaultPixelValue(0)  # Set the default pixel value for areas outside the source image.
    resampler.SetReferenceImage(targetChannel)  # Set the target image as the reference for resampling.
    resampler.SetOutputSpacing(targetChannel.GetSpacing())  # Set the output spacing to match the target image.
    resampler.SetSize(targetChannel.GetSize())  # Set the output size to match the target image.
    resampler.SetOutputOrigin(targetChannel.GetOrigin())  # Set the output origin to match the target image.

    # Resample the source channel using the computed transform.
    deformedChannel = resampler.Execute(sourceChannel)  # Apply the transform to the current channel.

    # Update the deformed image with the resampled channel.
    deformed[:, :, i] = sitk.GetArrayFromImage(deformedChannel)  # Convert back to NumPy array and update.

  # Compute the deformation field.
  deformationField = sitk.TransformToDisplacementField(
    transform,
    outputPixelType=sitk.sitkVectorFloat64,  # Set the output pixel type to vector of float64 for the deformation field.
    size=targetChannel.GetSize(),  # Set the size of the deformation field to match the target image.
    outputOrigin=targetChannel.GetOrigin(),  # Set the output origin to match the target image.
    outputSpacing=targetChannel.GetSpacing(),  # Set the output spacing to match the target image.
    outputDirection=targetChannel.GetDirection(),  # Set the output direction to match the target image.
  )

  # Convert the deformation field to a NumPy array for further processing.
  deformationFieldArray = sitk.GetArrayFromImage(deformationField)  # Shape: (Height, Width, 2).

  # Return the original source image, target image, deformed image, and deformation field array.
  return image1, image2, deformed.astype(np.uint8), deformationFieldArray


# Reads an image file and ignores ICC profile information.
def IgnoreICCFile(imgPath):
  r'''
  Reads an image file and ignores ICC profile information.
  This is useful for ensuring consistent color representation across different platforms.

  Parameters:
    imgPath (str): Path to the image file.


  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import IgnoreICCFile

    # Reads an image file and ignores ICC profile information.
    IgnoreICCFile(imgPath="path/to/input")

  '''

  # Open the image using PIL.
  img = PIL.Image.open(imgPath)
  # Remove ICC profile if it exists.
  img.info.pop("icc_profile", None)
  # Save the image without ICC profile.
  img.save(imgPath, quality=100)


# Check if a PNG image is not truncated by reading its header.
def CheckIfPNGImageIsNotTruncated(imgPath):
  r'''
  Check if a PNG image is not truncated by reading its header.
  This is useful for validating the integrity of PNG files.
  Returns True if the image is a valid PNG, False otherwise.
  If the file cannot be read, it returns False and prints an error message.

  Parameters:
    imgPath (str): Path to the PNG image file.

  Returns:
    bool: True if the image is a valid PNG, False otherwise.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CheckIfPNGImageIsNotTruncated

    # Check if a PNG image is not truncated by reading its header.
    result = CheckIfPNGImageIsNotTruncated(imgPath="path/to/input")
    print(result)

  '''

  try:
    # Open the file in binary read mode.
    with open(imgPath, "rb") as f:
      # Read the first 8 bytes of the PNG file.
      header = f.read(8)
      # Check if the header matches the PNG signature.
      if (header != b"\x89PNG\r\n\x1a\n"):
        return False
      return True
  except Exception as e:
    fprint(f"Error reading PNG file: {e}")
    return False


# Fix a truncated PNG image by appending a valid PNG end chunk.
def FixTruncatedPNGImage(imgPath):
  r'''
  Fix a truncated PNG image by appending a valid PNG end chunk.
  This is useful for recovering partially downloaded or corrupted PNG files.

  Parameters:
    imgPath (str): Path to the PNG image file to be fixed.


  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import FixTruncatedPNGImage

    # Fix a truncated PNG image by appending a valid PNG end chunk.
    FixTruncatedPNGImage(imgPath="path/to/input")

  '''

  try:
    # Open the file in append mode.
    with open(imgPath, "ab") as f:
      # Append the PNG end chunk.
      f.write(b"\x00\x00\x00\x00IEND\xaeB`\x82")
      fprint(f"Fixed truncated PNG image: {imgPath}")
  except Exception as e:
    fprint(f"Error fixing truncated PNG image: {e}")


def LoadDicom(filePath, useVOILUT=True):
  r'''
  Load a DICOM file and extract its pixel array.

  Parameters:
    filePath (str): Path to the DICOM file.

  Returns:
    numpy.ndarray: The pixel data extracted from the DICOM file.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import LoadDicom

    # Load a DICOM file and extract its pixel array.
    result = LoadDicom(filePath="path/to/input")
    print(result)

  '''

  import pydicom  # Import pydicom for handling DICOM files.
  from pydicom.pixels.processing import apply_voi_lut

  # Read the DICOM file.
  ds = pydicom.dcmread(filePath)

  # Extract the pixel array source the DICOM file.
  if (useVOILUT):
    # Apply VOI LUT if available for better visualization.
    image2D = apply_voi_lut(ds.pixel_array, ds)
  else:
    image2D = ds.pixel_array

  return image2D


def MinMaxNormalization(image, mapToUint8=True):
  r'''
  Normalize an image using min-max normalization.
  The pixel values are scaled to the range [0, 255] if mapToUint8 is True,
  otherwise they are scaled to the range [0, 1].

  The normalization performed is:

  .. math::

    x' = \frac{x - \min(x)}{\max(x) - \min(x)}

  and optionally

  .. math::

    x'' = 255 \times x'

  Parameters:
    image (numpy.ndarray): Input image.
    mapToUint8 (bool): If True, the output image will be converted to uint8.

  Returns:
    numpy.ndarray: The normalized image. If mapToUint8 is True, the output will be of type uint8.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import MinMaxNormalization

    # Normalize an image using min-max normalization.
    result = MinMaxNormalization(image=np.zeros((4, 4)))
    print(result)

  '''

  # If a TensorFlow tensor is provided, perform normalization using TF ops so.
  # this function can be used inside TF graphs (e.g., losses or metrics).
  try:
    import tensorflow as tf
  except Exception:
    tf = None

  # Handle TensorFlow tensors separately to avoid converting symbolic tensors to NumPy.
  if ((tf is not None) and (isinstance(image, (tf.Tensor, tf.Variable)) or tf.is_tensor(image))):
    # Cast to float32 for safe numeric ops.
    arrTf = tf.cast(image, tf.float32)
    # Ensure the tensor has at least 2 dimensions.
    # Use TF ops to compute min/max and avoid numpy conversion during graph execution.
    minv = tf.reduce_min(arrTf)
    maxv = tf.reduce_max(arrTf)
    delta = maxv - minv

    def _zero():
      r'''
      Fallback: NumPy/array path for non-TF inputs (original behaviour) (called inside its enclosing scope).

      Examples
      --------
      .. code-block:: python

        # Fallback: NumPy/array path for non-TF inputs (original behaviour) (called inside its enclosing scope) (called inside its enclosing scope).
        result = _zero()
        print(result)

      '''
      return tf.zeros_like(arrTf, dtype=tf.float32)

    def _norm():
      r'''
      Fallback: NumPy/array path for non-TF inputs (original behaviour).

      Examples
      --------
      .. code-block:: python

        # Fallback: NumPy/array path for non-TF inputs (original behaviour) (called inside its enclosing scope).
        result = _norm()
        print(result)

      '''
      return (arrTf - minv) / delta

    normSim = tf.cond(tf.equal(delta, 0.0), _zero, _norm)

    if (not mapToUint8):
      return tf.cast(normSim, tf.float32)

    normSim = normSim * 255.0
    return tf.cast(tf.clip_by_value(normSim, 0.0, 255.0), tf.uint8)

  # Fallback: NumPy/array path for non-TF inputs (original behaviour).
  arr = np.array(image)
  if (arr.ndim < 2):
    raise ValueError("Invalid image input for MinMaxNormalization: expected 2D/3D array.")
  # Calculate the delta between the maximum and minimum pixel intensities.
  delta = arr.max() - arr.min()
  if (delta == 0):
    # Degenerate constant image, return safe mapping.
    normSim = np.zeros_like(arr, dtype=np.float32)
  else:
    # Normalize the image to range 0 to 1.
    normSim = (arr - arr.min()) / float(delta)

  if (not mapToUint8):
    return normSim.astype(np.float32)

  # Scale the image to range 0 to 255.
  normSim = normSim * 255.0
  return normSim.astype(np.uint8)


def CalculateCDF(image):
  r'''
  Calculate the cumulative distribution function (CDF) of an image.

  Let :math:`H(i)` be the histogram counts for intensity bin :math:`i`. The CDF is

  .. math::

    CDF(k) = \sum_{i=0}^k H(i)

  and the normalized CDF is :math:`CDF(k) / CDF(\max)`.

  Parameters:
    image (numpy.ndarray): Input image.

  Returns:
    tuple: A tuple containing:
      - cdfNormalized (numpy.ndarray): The normalized CDF of the image.
      - bins (numpy.ndarray): The bin values as integers.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import CalculateCDF

    # Calculate the cumulative distribution function (CDF) of an image.
    result = CalculateCDF(image=np.zeros((4, 4)))
    print(result)

  '''

  # Validate input shape: expect 2D or 3D image arrays.
  arr = np.array(image)
  if (arr.ndim < 2 or arr.size == 0):
    raise ValueError("Invalid image input for CDF: expected non-empty 2D/3D array.")
  # Flatten the image to a 1D array.
  flattened = arr.flatten()

  # Get the maximum and minimum pixel intensities.
  maxInt = int(flattened.max())
  minInt = int(flattened.min())

  # Compute the histogram and bin values using numpy's histogram function.
  # The number of bins is determined by the maximum value in the image.
  histogram, bins = np.histogram(
    flattened,  # Source image.
    bins=max(1, maxInt),  # Number of bins.
    range=[minInt, maxInt],  # Range of values.
  )

  # Calculate the cumulative sum of the histogram values.
  cdf = histogram.cumsum()

  # Normalize the cumulative sum to range source 0 to 1.
  cdfNormalized = cdf / cdf.max() if (cdf.max() != 0) else cdf

  # Return the normalized CDF and the bins as integers.
  return cdfNormalized, bins.astype(int)


def CalculateAverageCDFs(
  sourceFolder,  # The folder containing the source images.
  applyThresholding=False,  # If True, the source images will be thresholded.
  applyNormalization=False,  # If True, the source images will be normalized.
  isDicom=True,  # If True, the source files are DICOM files.
  specialIndex=None,  # If not None, only the files with the indices in this list will be used.
):
  r'''
  Calculate the average cumulative distribution functions (CDFs) for a set of images in a folder.

  Parameters:
    sourceFolder (str): Path to the folder containing the images.
    applyThresholding (bool): Whether to apply thresholding to the images.
    applyNormalization (bool): Whether to normalize the images.
    isDicom (bool): Whether the images are DICOM files.
    specialIndex (list or None): List of indices to process, or None to process all.

  Returns:
    tuple: A tuple containing:
      - avgCDFs (numpy.ndarray): The average CDFs across all images.
      - counts (numpy.ndarray): The counts of occurrences for each bin.
      - maxBins (int): The maximum number of bins used.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CalculateAverageCDFs

    # Calculate the average cumulative distribution functions (CDFs) for a set of images in a folder.
    result = CalculateAverageCDFs(sourceFolder="path/to/input")
    print(result)

  '''

  # Get a sorted list of files in the "source" folder.
  sourceFiles = sorted(os.listdir(sourceFolder))

  # Check if the special index is inside the range of the "source" files range.
  if ((specialIndex is not None) and (max(specialIndex) >= len(sourceFiles))):
    return None

  # Initialize lists to store CDFs and bins.
  cdfs, bins = [], []

  # Initialize variables to keep track of maximum number of bins.
  maxBins = 0

  # Define the working range.
  workingRange = range(len(sourceFiles)) if specialIndex is None else specialIndex

  # Loop through each file in the "source" folder.
  for i in workingRange:
    # Get the file path.
    filePath = os.path.join(sourceFolder, sourceFiles[i])

    if (isDicom):  # If the file is a DICOM file.
      image2D = LoadDicom(filePath)
    else:
      # Read the image file.
      image2D = cv2.imread(filePath)

    # Normalize the image if the applyNormalization flag is True.
    if (applyNormalization):
      image2D = MinMaxNormalization(image2D)

    # Convert the image to grayscale if it is not already.
    if (len(image2D.shape) > 2):
      # Convert the image to grayscale.
      image2D = cv2.cvtColor(image2D, cv2.COLOR_BGR2GRAY)

    # Apply thresholding to the image if the applyThresholding flag is True.
    if (applyThresholding):
      # Apply thresholding to the image.
      _, image2D = cv2.threshold(
        image2D,  # Source image.
        0,  # Threshold value.
        255,  # Maximum value.
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,  # Thresholding type.
      )

    # Calculate the CDF and bins for the image.
    cdf_, bins_ = CalculateCDF(image2D)

    # Append the CDF and bins to the respective lists.
    cdfs.append(cdf_)
    bins.append(bins_[:-1])

    # Update the maximum number of bins if necessary.
    if (np.max(bins_) > maxBins):
      maxBins = int(np.max(bins_))

  # Initialize arrays to store cumulative CDFs and counts.
  cumCDFs = np.zeros(maxBins)
  counts = np.zeros(maxBins)

  # Loop through each CDF and its corresponding bins.
  for i in range(len(cdfs)):
    # Accumulate the CDF values based on the corresponding bins.
    cumCDFs[bins[i]] += cdfs[i]

    # Increment the counts for the corresponding bins.
    counts[bins[i]] += 1

  # Calculate the average CDFs by dividing cumulative CDFs by counts.
  avgCDFs = cumCDFs / counts

  # Return the average CDFs, counts, and maximum number of bins.
  return avgCDFs, counts, maxBins


def PriorInformationTrainingGeneric(
  image,  # The grayscale image.
  mask,  # The mask of the included region.
  startingRadius=5,  # The starting radius for drawing circles.
  stepRadius=5,  # The step size for increasing the radius.
  maxValue=255,  # The maximum intensity value.
):
  r'''
  Generate histograms for included and non-included regions at multiple radii for prior information training.

  Parameters:
    image (numpy.ndarray): Grayscale image.
    mask (numpy.ndarray): Mask of the included region.
    startingRadius (int): Starting radius for drawing circles.
    stepRadius (int): Step size for increasing the radius.
    maxValue (int): Maximum intensity value.

  Returns:
    list: List of dictionaries containing histograms and related information for each radius.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import PriorInformationTrainingGeneric

    # Generate histograms for included and non-included regions at multiple radii for prior informatio...
    result = PriorInformationTrainingGeneric(
      image=np.zeros((4, 4)),
      mask=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Calculate the moments of the included region mask to find the centroid.
  moments = cv2.moments(mask)
  centroidX = int(moments["m10"] / moments["m00"])  # Calculate the x coordinate of the centroid.
  centroidY = int(moments["m01"] / moments["m00"])  # Calculate the y coordinate of the centroid.

  # Find the maximum radius that can be drawn from the centroid to the image borders.
  maxRadius = np.min(
    [
      centroidX,  # Distance from centroid to the left border.
      centroidY,  # Distance from centroid to the top border.
      image.shape[0] - centroidX,  # Distance from centroid to the right border.
      image.shape[1] - centroidY,  # Distance from centroid to the bottom border.
    ]
  )

  # Create an empty list to store histograms.
  listOfHistograms = []

  # Iterate through different radii.
  for radius in range(startingRadius, maxRadius + 1, stepRadius):
    # Create an empty image to draw a white circle.
    circleImage = np.zeros_like(mask).astype(np.uint8)

    # Draw a white circle at the centroid with the specified radius.
    cv2.circle(circleImage, (centroidX, centroidY), radius, (255, 255, 255), -1)

    # Separate included and non-included pixels based on the circle mask.
    includedPixels = image[circleImage > 0]
    nonIncludedPixels = image[circleImage <= 0]

    # Calculate histograms for the included and non-included regions.
    histIncluded, binIncluded = np.histogram(
      includedPixels,  # Pixels from the included region.
      bins=np.max(image),  # Number of bins.
      range=(0, np.max(image)),  # Range of histogram bins.
    )

    histNonIncluded, binNonIncluded = np.histogram(
      nonIncludedPixels,  # Pixels from the non-included region.
      bins=np.max(image),  # Number of bins.
      range=(0, np.max(image)),  # Range of histogram bins.
    )

    # Add the histograms and relevant information to the list of histograms.
    listOfHistograms.append(
      {
        "included"       : histIncluded,
        "nonIncluded"    : histNonIncluded,
        "radius"         : radius,
        "includedBins"   : binIncluded,
        "nonIncludedBins": binNonIncluded,
        "maxIntensity"   : np.max(image),
        "centroidX"      : centroidX,
        "centroidY"      : centroidY,
      }
    )

  # Return the list of histograms for different radii.
  return listOfHistograms


def PriorInformationTestingGeneric(image, histogramsDict, startingSigma=1, stepSigma=1, position=0):
  r'''
  Generate probability maps for included and non-included regions using prior histograms.

  Parameters:
    image (numpy.ndarray): Grayscale image.
    histogramsDict (dict): Dictionary of histograms for different radii.
    startingSigma (int): Initial sigma for intensity range.
    stepSigma (int): Step size for increasing sigma.
    position (int): Progress bar position for tqdm.

  Returns:
    tuple: A tuple containing:
      - sumIncludedMaps (numpy.ndarray): The summed included probability map.
      - sumNonIncludedMaps (numpy.ndarray): The summed non-included probability map.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import PriorInformationTestingGeneric

    # Generate probability maps for included and non-included regions using prior histograms.
    result = PriorInformationTestingGeneric(
      image=np.zeros((4, 4)),
      histogramsDict={"key": "value"},
    )
    print(result)

  '''

  import tqdm  # Import tqdm for progress bar.

  # Calculate the centroids of the image in the X and Y dimensions.
  centroidX, centroidY = image.shape[0] // 2, image.shape[1] // 2

  # Initialize two lists to store included and non-included probability maps.
  listOfIncludedMaps = []
  listOfNonIncludedMaps = []

  # Iterate through the radii in the histograms dictionary.
  for radius in tqdm.tqdm(
    list(histogramsDict.keys()),  # Get the list of radii from the histograms dictionary.
    desc=f"Prior Information ({position + 1})",  # Set a description for the progress bar.
    leave=(position == 0),  # Specify if the progress bar should leave (clear) when done.
    position=position,  # Set the position of the progress bar.
  ):
    # Get the included and non-included histograms for the current radius.
    histIncluded = histogramsDict[radius]["included"]
    histNonIncluded = histogramsDict[radius]["nonIncluded"]

    # Create an empty image to draw a white circle.
    circleImage = np.zeros_like(image)

    # Draw a white circle at the centroid with the specified radius.
    cv2.circle(circleImage, (centroidX, centroidY), radius, (255, 255, 255), -1)

    # Create empty probability maps for included and non-included.
    includedProbabilityMap = np.zeros_like(image, dtype=np.float32)
    nonIncludedProbabilityMap = np.zeros_like(image, dtype=np.float32)

    # Find the locations where the circle mask is not zero.
    locations = np.argwhere(circleImage > 0).tolist()

    # Iterate through the contour points.
    for point in locations:
      # Get the X and Y coordinates of the current point.
      x = point[1]
      y = point[0]

      # Get the intensity of the current point in the image.
      intensity = image[y, x]

      # Set the starting sigma for intensity range calculation.
      sigma = startingSigma

      # Initialize the starting histogram included range.
      histIncludedRange = 0
      # Ensure rangeIntensity is defined for static analysis (will be set in the loop).
      rangeIntensity = np.array([])

      # Calculate the intensity range for included probability while ensuring it's not zero.
      while (histIncludedRange == 0):
        # Create a range of intensities based on the current intensity and sigma value.
        rangeIntensity = np.arange(intensity - sigma, intensity + sigma + 1)

        # Filter out negative and out-of-range intensity values.
        rangeIntensity = rangeIntensity[(rangeIntensity >= 0) & (rangeIntensity < np.max(image))]

        # Calculate the included probability within the current intensity range.
        histIncludedRange = np.sum(histIncluded[rangeIntensity])

        # Increment sigma for the next iteration.
        sigma += stepSigma

      # Calculate the non-included probability within the same intensity range.
      if (rangeIntensity.size == 0):
        histNonIncludedRange = 0
      else:
        histNonIncludedRange = np.sum(histNonIncluded[rangeIntensity])

      # Calculate the denominator of the probability map.
      den = histIncludedRange + histNonIncludedRange

      # Calculate the probability of being included at the current point.
      probIncluded = histIncludedRange / den

      # Calculate the probability of being non-included at the current point.
      probNonIncluded = histNonIncludedRange / den

      # Update the included and non-included probability maps with the calculated probabilities.
      includedProbabilityMap[y, x] = probIncluded
      nonIncludedProbabilityMap[y, x] = probNonIncluded

    # Normalize the included and non-included probability maps to the range [0, 1].
    includedProbabilityMap = MinMaxNormalization(includedProbabilityMap)
    nonIncludedProbabilityMap = MinMaxNormalization(nonIncludedProbabilityMap)

    # Add the probability maps to their respective lists.
    listOfIncludedMaps.append(includedProbabilityMap)
    listOfNonIncludedMaps.append(nonIncludedProbabilityMap)

  # Normalize the sum of included and non-included probability maps to the range [0, 1].
  sumIncludedMaps = np.zeros_like(image, dtype=np.float32)
  sumNonIncludedMaps = np.zeros_like(image, dtype=np.float32)

  # Calculate the sum of included maps.
  for includedMap in listOfIncludedMaps:
    sumIncludedMaps += includedMap

  # Calculate the sum of non-included maps.
  for nonIncludedMap in listOfNonIncludedMaps:
    sumNonIncludedMaps += nonIncludedMap

  # Normalize the sum of included and non-included probability maps.
  sumIncludedMaps = MinMaxNormalization(sumIncludedMaps)
  sumNonIncludedMaps = MinMaxNormalization(sumNonIncludedMaps)

  # Return the sum of included and non-included probability maps.
  return sumIncludedMaps, sumNonIncludedMaps


def PriorInformationGeneric(image, mask, startingRadius=10, stepRadius=10, startingSigma=1, stepSigma=1):
  r'''
  Generate lists of probability maps for included and non-included regions at multiple radii.

  Parameters:
    image (numpy.ndarray): Grayscale image.
    mask (numpy.ndarray): Mask of the included region.
    startingRadius (int): Starting radius for drawing circles.
    stepRadius (int): Step size for increasing the radius.
    startingSigma (int): Initial sigma for intensity range.
    stepSigma (int): Step size for increasing sigma.

  Returns:
    tuple: A tuple containing:
      - listOfIncludedMaps (list): List of included probability maps.
      - listOfNonIncludedMaps (list): List of non-included probability maps.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import PriorInformationGeneric

    # Generate lists of probability maps for included and non-included regions at multiple radii.
    result = PriorInformationGeneric(
      image=np.zeros((4, 4)),
      mask=np.zeros((4, 4)),
    )
    print(result)

  '''

  listOfIncludedMaps = []
  listOfNonIncludedMaps = []

  # Find the centroid of the included region.
  moments = cv2.moments(mask)
  centroidX = int(moments["m10"] / moments["m00"])
  centroidY = int(moments["m01"] / moments["m00"])

  # Find the maximum radius that can be drawn from the centroid to the image borders.
  maxRadius = np.min(
    [
      centroidX,  # Distance from centroid to the left border.
      centroidY,  # Distance from centroid to the top border.
      image.shape[0] - centroidX,  # Distance from centroid to the right border.
      image.shape[1] - centroidY,  # Distance from centroid to the bottom border.
    ]
  )

  # Iterate through different radii.
  for radius in range(startingRadius, maxRadius + 1, stepRadius):
    # Create an empty image to draw a white circle.
    circleImage = np.zeros_like(mask)

    # Draw a white circle at the centroid with the specified radius.
    cv2.circle(circleImage, (centroidX, centroidY), radius, (255, 255, 255), -1)

    # Separate included and non-included pixels based on the circle mask.
    includedPixels = image[circleImage > 0]
    nonIncludedPixels = image[circleImage <= 0]

    # Calculate histograms for the included and non-included regions.
    histIncluded, binIncluded = np.histogram(
      includedPixels,  # Pixels from the included region.
      bins=np.max(image),  # Number of bins.
      range=(0, np.max(image)),  # Range of histogram bins.
    )

    histNonIncluded, binNonIncluded = np.histogram(
      nonIncludedPixels,  # Pixels from the non-included region.
      bins=np.max(image),  # Number of bins.
      range=(0, np.max(image)),  # Range of histogram bins.
    )

    # Create empty probability maps for included and non-included.
    includedProbabilityMap = np.zeros_like(image, dtype=np.float32)
    nonIncludedProbabilityMap = np.zeros_like(image, dtype=np.float32)

    # Find the locations where the circle mask is not zero.
    locations = np.argwhere(circleImage > 0).tolist()

    # Iterate through the contour points.
    for point in locations:
      # Get the X and Y coordinates of the current point.
      x = point[1]
      y = point[0]

      # Get the intensity of the current point in the image.
      intensity = image[y, x]

      # Set the starting sigma for intensity range calculation.
      sigma = startingSigma

      # Initialize the starting histogram included range.
      histIncludedRange = 0
      # Ensure rangeIntensity is defined for static analysis (will be set in the loop).
      rangeIntensity = np.array([])

      # Calculate the intensity range for included probability while ensuring it's not zero.
      while (histIncludedRange == 0):
        # Create a range of intensities based on the current intensity and sigma value.
        rangeIntensity = np.arange(intensity - sigma, intensity + sigma + 1)

        # Filter out negative and out-of-range intensity values.
        rangeIntensity = rangeIntensity[(rangeIntensity >= 0) & (rangeIntensity < np.max(image))]

        # Calculate the included probability within the current intensity range.
        histIncludedRange = np.sum(histIncluded[rangeIntensity])

        # Increment sigma for the next iteration.
        sigma += stepSigma

      # Calculate the non-included probability within the same intensity range.
      if (rangeIntensity.size == 0):
        histNonIncludedRange = 0
      else:
        histNonIncludedRange = np.sum(histNonIncluded[rangeIntensity])

      # Calculate the denominator of the probability map.
      den = histIncludedRange + histNonIncludedRange

      # Calculate the probability of being included at the current point.
      probIncluded = histIncludedRange / den

      # Calculate the probability of being non-included at the current point.
      probNonIncluded = histNonIncludedRange / den

      # Update the included and non-included probability maps with the calculated probabilities.
      includedProbabilityMap[y, x] = probIncluded
      nonIncludedProbabilityMap[y, x] = probNonIncluded

    # Normalize the included and non-included probability maps to the range [0, 1].
    includedProbabilityMap = (
      (includedProbabilityMap - np.min(includedProbabilityMap)) /
      (np.max(includedProbabilityMap) - np.min(includedProbabilityMap))
    )
    nonIncludedProbabilityMap = (
      (nonIncludedProbabilityMap - np.min(nonIncludedProbabilityMap)) /
      (np.max(nonIncludedProbabilityMap) - np.min(nonIncludedProbabilityMap))
    )
    listOfIncludedMaps.append(includedProbabilityMap)
    listOfNonIncludedMaps.append(nonIncludedProbabilityMap)

  return listOfIncludedMaps, listOfNonIncludedMaps


def ReadRGBA(imgPath):
  r'''
  Read an image from a file and convert it to RGBA format.

  Parameters:
    imgPath (str): Path to the image file.

  Returns:
    numpy.ndarray: The image in RGBA format.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ReadRGBA

    # Read an image from a file and convert it to RGBA format.
    result = ReadRGBA(imgPath="path/to/input")
    print(result)

  '''

  img = cv2.imread(imgPath, cv2.IMREAD_UNCHANGED)  # returns BGR or BGRA.
  if (img is None):
    raise FileNotFoundError(f"Image not found: `{imgPath}`")
  # If grayscale convert to RGBA.
  if (img.ndim == 2):
    rgba = cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
  elif (img.shape[2] == 4):
    rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
  else:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    alpha = np.full((rgb.shape[0], rgb.shape[1], 1), 255, dtype=np.uint8)
    rgba = np.concatenate((rgb, alpha), axis=2)
  return rgba


def SaveFigureRGBA(fig, savePath, dpi=720):
  r'''
  Save a Matplotlib figure as a PNG image with RGBA format.

  Parameters:
    fig (matplotlib.figure.Figure): The Matplotlib figure to save.
    savePath (str): Path to save the PNG image.
    dpi (int): Dots per inch for the saved image.


  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import SaveFigureRGBA

    # Save a Matplotlib figure as a PNG image with RGBA format.
    SaveFigureRGBA(
      fig=None,
      savePath="output",
    )

  '''

  from PIL import Image

  fig.canvas.draw()
  w, h = fig.canvas.get_width_height()
  # Get ARGB buffer and convert to RGBA.
  argb = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
  rgba = argb[:, :, [1, 2, 3, 0]]  # ARGB -> RGBA.
  im = Image.fromarray(rgba)
  im.save(savePath, format="PNG", dpi=(dpi, dpi))


def ComputeAndPlotDeformationFieldViaFarneback(
  img1,  # Path to the source image.
  img2,  # Path to the target image.
  step=10,  # Subsampling step for stream plot visualization.
  pyrScale=0.5,  # Pyramid scale for Farneback optical flow.
  levels=3,  # Number of pyramid levels for Farneback optical flow.
  winsize=15,  # Window size for Farneback optical flow.
  iterations=3,  # Number of iterations for Farneback optical flow.
  polyN=5,  # Size of the pixel neighborhood for polynomial expansion in Farneback optical flow.
  polySigma=1.2,  # Standard deviation of the Gaussian used to smooth derivatives in Farneback optical flow.
  flags=0,  # Flags for Farneback optical flow computation.
  backgroundAlpha=0.7,  # Alpha blending for the background image in the plot.
  density=1.5,  # Density parameter for plt.streamplot.
  addGradientBar=False,  # If True, adds a gradient color bar to the plot.
  sourceTitle="Source Image",  # Title for the source image subplot.
  targetTitle="Target Image",  # Title for the target image subplot.
  optFlowTitle="Deformation Field via Farneback Optical Flow",  # Title of the plot.
  showPlot=True,  # If True, displays the plot.
  savePlotPath=None,  # If provided, saves the plot to the specified path.
  cmap=plt.cm.viridis,  # Colormap for the plot.
  fontSize=12,  # Font size for plot labels.
  returnFigure=False,  # If True, returns the figure object.
):
  r'''
  Compute a dense deformation field between two images using Farneback optical flow
  and display a stream plot of the displacement vectors over the source image.

  The computed dense optical flow field ``flow`` has two channels per-pixel:

  .. math::

    flow(x,y) = [u(x,y), v(x,y)]

  where :math:`u` and :math:`v` are horizontal and vertical displacement components.
  The displacement magnitude is

  .. math::

    \mathrm{mag}(x,y) = \sqrt{u(x,y)^2 + v(x,y)^2}.

  Parameters:
    img1 (numpy.ndarray): Source image as a NumPy array.
    img2 (numpy.ndarray): Target image as a NumPy array.
    step (int): Subsampling step for plotting vectors to improve readability.
    pyrScale (float): Pyramid scale parameter for Farneback optical flow.
    levels (int): Number of pyramid levels for Farneback optical flow.
    winsize (int): Window size for Farneback optical flow.
    iterations (int): Number of iterations for Farneback optical flow.
    polyN (int): Size of the pixel neighborhood for polynomial expansion in Farneback optical flow.
    polySigma (float): Standard deviation of the Gaussian used to smooth derivatives in Farneback optical flow.
    flags (int): Flags for Farneback optical flow computation.
    backgroundAlpha (float): Alpha blending for the background image in the plot.
    density (float): Density parameter passed to plt.streamplot for vector density.
    addGradientBar (bool): If True, adds a gradient color bar to the plot.
    sourceTitle (str): Title for the source image subplot.
    targetTitle (str): Title for the target image subplot.
    optFlowTitle (str): Title of the optical flow plot.
    showPlot (bool): If True, displays the plot.
    savePlotPath (str or None): If provided, saves the plot to the specified path.
    cmap (matplotlib.colors.Colormap): Colormap for the plot.
    fontSize (int): Font size for plot labels.
    returnFigure (bool): If True, returns the figure object.

  Returns:
    numpy.ndarray: Deformation field \(`H x W x 2`\) where channels are horizontal and vertical displacements.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ComputeAndPlotDeformationFieldViaFarneback

    # Compute a dense deformation field between two images using Farneback optical flow and display a ...
    result = ComputeAndPlotDeformationFieldViaFarneback(
      img1=np.zeros((4, 4)),
      img2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Local import to avoid adding module at file top.
  import matplotlib.pyplot as plt

  if ((img1 is None) or (img2 is None)):
    raise ValueError("Failed to read one or both images. Ensure the files are valid image files.")

  # If sizes differ, resize target to match source for optical flow computation.
  if ((img1.shape[:2] != img2.shape[:2])):
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_CUBIC)

  # Convert to grayscale for optical flow calculation.
  if (img1.shape[2] == 3):
    img1Gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
  elif (img1.shape[2] == 4):
    img1Gray = cv2.cvtColor(img1[..., :3], cv2.COLOR_RGB2GRAY)
  elif (img1.ndim == 2):
    img1Gray = img1
  else:
    raise ValueError("Source image must have 2 (grayscale), 3 (BGR) or 4 (BGRA) channels.")
  if (img2.shape[2] == 3):
    img2Gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
  elif (img2.shape[2] == 4):
    img2Gray = cv2.cvtColor(img2[..., :3], cv2.COLOR_RGB2GRAY)
  elif (img2.ndim == 2):
    img2Gray = img2
  else:
    raise ValueError("Target image must have 2 (grayscale), 3 (BGR) or 4 (BGRA) channels.")

  # Compute dense optical flow (Farneback).
  flow = cv2.calcOpticalFlowFarneback(
    img1Gray,  # Source image (grayscale).
    img2Gray,  # Target image (grayscale).
    None,  # Output flow (None to allocate new).
    pyr_scale=pyrScale,  # Pyramid scale.
    levels=levels,  # Number of pyramid levels.
    winsize=winsize,  # Window size.
    iterations=iterations,  # Number of iterations.
    poly_n=polyN,  # Size of pixel neighborhood.
    poly_sigma=polySigma,  # Standard deviation of Gaussian.
    flags=flags,  # Operation flags.
  )

  # Split into horizontal (u) and vertical (v) components.
  u = flow[..., 0]
  v = flow[..., 1]

  # Prepare downsampled grid for stream plot.
  step = max(1, int(step))
  x = np.arange(0, u.shape[1], step)
  y = np.arange(0, u.shape[0], step)
  X, Y = np.meshgrid(x, y)

  # Downsample the flow vectors for plotting.
  U = u[::step, ::step]
  V = v[::step, ::step]

  # Use default colormap if none provided.
  if (cmap is None):
    cmap = plt.cm.viridis

  # Create 1x3 subplots: original source, original target, streamplot.
  fig, axes = plt.subplots(1, 3, figsize=(18, 6))
  ax0, ax1, ax2 = axes.ravel()

  # Left: source image.
  ax0.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
  ax0.set_title(sourceTitle, fontsize=fontSize * 1.2)
  ax0.axis("off")

  # Middle: target image.
  ax1.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
  ax1.set_title(targetTitle, fontsize=fontSize * 1.2)
  ax1.axis("off")

  # Right: streamplot overlaid on source.
  ax2.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), alpha=backgroundAlpha)

  # When gradient bar requested, color streamlines by magnitude; otherwise use a fixed color.
  if (addGradientBar):
    import matplotlib as mpl
    # Magnitude for downsampled vectors and full-field for normalization.
    mag = np.sqrt(U ** 2 + V ** 2)
    fullMagMax = float(np.max(np.sqrt(u ** 2 + v ** 2)))
    vmax = fullMagMax if (fullMagMax > 0) else 1e-8
    norm = mpl.colors.Normalize(vmin=0.0, vmax=vmax)
    # Draw streamlines colored by magnitude.
    ax2.streamplot(
      X, Y, U, V,  # Flow field components.
      color=mag,  # Color by magnitude.
      cmap=cmap,  # Colormap for streamlines.
      norm=norm,  # Normalize colors to full-field magnitude.
      density=density,  # Density of the streamlines.
      linewidth=1,  # Line width of the streamlines.
      arrowsize=1.2,  # Arrow size scaling factor.
    )
    # Create scalar mappable for colorbar and attach to the same axes.
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # required for colorbar.
    cbar = fig.colorbar(
      sm,  # mappable for colorbar.
      ax=ax2,  # Axes to attach colorbar to.
      orientation="vertical",  # Vertical colorbar.
      fraction=0.046,  # Fraction of original axes size.
      pad=0.04,  # Padding between axes and colorbar.
    )
    cbar.set_label(
      "Displacement Magnitude",  # Colorbar label.
      rotation=270,  # Rotate label vertically.
      labelpad=15,  # Padding for label.
      fontsize=fontSize,  # Font size for label.
    )
  else:
    # Fixed-color streamplot (no colorbar).
    ax2.streamplot(
      X, Y, U, V,  # Flow field components.
      color="blue",  # Fixed color for streamlines.
      density=density,  # Density of the streamlines.
      linewidth=1,  # Line width of the streamlines.
      arrowsize=1.2,  # Arrow size scaling factor.
    )

  # Set title and remove axes for cleaner look.
  ax2.set_title(optFlowTitle, fontsize=fontSize * 1.2)
  ax2.axis("off")

  # Tight layout for better spacing.
  plt.tight_layout()

  if (savePlotPath is not None):
    fig.savefig(savePlotPath, bbox_inches="tight", dpi=720)
  if (showPlot):
    plt.show()
  plt.close(fig)

  # Return figure if requested.
  if (returnFigure):
    return flow, fig

  # Return the computed deformation field.
  return flow


# Overlay a heatmap on a PIL image and return the overlay image.
def OverlayHeatmapOnImage(origPIL, heatmap, alpha=0.4, cmap=plt.cm.jet):
  r'''
  Overlay heatmap (2D array) over a PIL Image and return a PIL Image.

  Parameters:
    origPIL (PIL.Image): original RGB image.
    heatmap (numpy.ndarray): heatmap 2D array.
    alpha (float): overlay alpha.
    cmap (matplotlib.colors.Colormap): colormap to map heatmap values to colors.

  Returns.
    overlayPIL (PIL.Image): image with heatmap overlay.


  Returns:
    Any: The computed result (type depends on the inputs).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from PIL import Image
    from HMB.ImagesHelper import OverlayHeatmapOnImage

    # Overlay heatmap (2D array) over a PIL Image and return a PIL Image.
    result = OverlayHeatmapOnImage(
      origPIL=Image.new("RGB", (8, 8)),
      heatmap=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Resize heatmap to image size and map to colors.
  heatmapImg = Image.fromarray(np.uint8(cmap(heatmap) * 255))
  heatmapImg = heatmapImg.resize(origPIL.size, resample=Image.BILINEAR)
  heatmapRGB = heatmapImg.convert("RGBA")

  base = origPIL.convert("RGBA")
  blended = Image.blend(base, heatmapRGB, alpha=alpha)
  return blended.convert("RGB")


def AddGaussianNoise(img: Image.Image, sigma: float = 10.0, seed: int | None = None) -> Image.Image:
  r'''
  Add additive Gaussian noise to an image. sigma is the standard deviation of the noise (e.g., 10.0).
  Deterministic when seed is provided.

  The model is:

  .. math::

    I_{noisy} = I + \mathcal{N}(0, \sigma^2)

  applied per-pixel and per-channel.

  Parameters:
    img (PIL.Image): Input image.
    sigma (float): Standard deviation of the Gaussian noise.
    seed (int or None): Seed for random number generator for reproducibility.

  Returns:
    PIL.Image: Noisy image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import AddGaussianNoise

    # Add additive Gaussian noise to an image.
    result = AddGaussianNoise(img=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize random number generator with optional seed for reproducibility.
  rng = np.random.default_rng(seed)
  # Convert PIL image to floating-point NumPy array.
  arr = np.array(img).astype("float32")
  # Generate zero-mean Gaussian noise with specified standard deviation.
  noise = rng.normal(0.0, float(sigma), arr.shape).astype("float32")
  # Add noise to the image array.
  arr = arr + noise
  # Clip values to valid pixel range [0, 255] and convert to unsigned 8-bit integers.
  arr = arr.clip(0, 255).astype("uint8")
  # Convert back to PIL Image and return.
  return Image.fromarray(arr)


def ApplyJPEGCompression(img: Image.Image, quality: int = 75) -> Image.Image:
  r'''
  Apply JPEG compression artifact simulation at given quality level. Quality ranges from 1 (worst) to 95 (best).

  Parameters:
    img (PIL.Image): Input image.
    quality (int): JPEG quality level (1 to 95).

  Returns:
    PIL.Image: Compressed image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ApplyJPEGCompression

    # Apply JPEG compression artifact simulation at given quality level.
    result = ApplyJPEGCompression(img=np.zeros((4, 4)))
    print(result)

  '''

  from io import BytesIO  # Import BytesIO for in-memory byte streams.

  # Create an in-memory binary buffer to simulate file saving.
  buf = BytesIO()
  # Clamp quality to valid JPEG range [1, 95] and save image to buffer.
  img.save(buf, format="JPEG", quality=int(max(1, min(95, quality))))
  # Reset buffer pointer to start for reading.
  buf.seek(0)
  # Reopen compressed image from buffer and ensure RGB mode.
  return Image.open(buf).convert("RGB")


def AddSpeckleNoise(img: Image.Image, var: float = 0.01, seed: int | None = None) -> Image.Image:
  r'''
  Apply multiplicative speckle noise. var is the variance (e.g., 0.01). Deterministic when seed provided.

  The model is multiplicative noise:

  .. math::

    I_{noisy} = I \times (1 + N), \quad N \sim \mathcal{N}(0, \mathrm{var})

  Parameters:
    img (PIL.Image): Input image.
    var (float): Variance of the speckle noise.
    seed (int or None): Seed for random number generator for reproducibility.

  Returns:
    PIL.Image: Noisy image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import AddSpeckleNoise

    # Apply multiplicative speckle noise.
    result = AddSpeckleNoise(img=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize random number generator with optional seed.
  rng = np.random.default_rng(seed)
  # Normalize image to [0, 1] range as float32.
  arr = np.array(img).astype("float32") / 255.0
  # Compute standard deviation from variance, ensuring non-negative.
  scale = float(np.sqrt(max(0.0, var)))
  # Generate zero-mean Gaussian noise scaled by computed standard deviation.
  noise = rng.normal(loc=0.0, scale=scale, size=arr.shape).astype("float32")
  # Apply multiplicative speckle noise: I_noisy = I * (1 + noise).
  arr = arr + arr * noise
  # Rescale to [0, 255], clip, and convert to uint8.
  arr = (arr * 255.0).clip(0, 255).astype("uint8")
  # Return as PIL Image.
  return Image.fromarray(arr)


def AddSaltPepperNoise(
  img: Image.Image,
  amount: float = 0.05,
  saltVsPepper: float = 0.5,
  seed: int | None = None
) -> Image.Image:
  r'''
  Apply salt & pepper noise. amount is fraction of pixels to alter (0..1).
  saltVsPepper is fraction of salt vs pepper (0..1). Deterministic when seed provided.

  Fractional model:

  .. math::

    \mathrm{salt} = \mathrm{round}(amount \times saltVsPepper \times H \times W)\\
    \mathrm{pepper} = \mathrm{round}(amount \times (1 - saltVsPepper) \times H \times W)

  where :math:`H,W` are image height and width.

  Parameters:
    img (PIL.Image): Input image.
    amount (float): Fraction of pixels to alter with noise.
    saltVsPepper (float): Fraction of salt vs pepper noise.
    seed (int or None): Seed for random number generator for reproducibility.

  Returns:
    PIL.Image: Noisy image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import AddSaltPepperNoise

    # Apply salt & pepper noise.
    result = AddSaltPepperNoise(img=np.zeros((4, 4)))
    print(result)

  '''

  # Validate that noise amount is positive.
  if (amount <= 0):
    # Return original image if no noise requested.
    return img
  # Clamp amount to maximum of 1.0 to avoid over-corruption.
  amount = min(amount, 1.0)
  # Initialize random number generator with optional seed.
  rng = np.random.default_rng(seed)
  # Convert image to uint8 NumPy array.
  arr = np.array(img).astype("uint8")
  # Extract height and width of image.
  h, w = arr.shape[0], arr.shape[1]
  # Compute total number of pixels to corrupt.
  numPixels = int(amount * h * w)
  # Generate random integer coordinates for corrupted pixels.
  coords = (
    rng.integers(0, h, size=numPixels),
    rng.integers(0, w, size=numPixels),
  )
  # Generate boolean mask to decide salt (True) vs pepper (False).
  mask = rng.random(size=numPixels) < saltVsPepper
  # Determine number of channels (handles grayscale and RGB).
  # Apply salt (255) or pepper (0) to selected pixels across all channels.
  for i in range(numPixels):
    r, c = coords[0][i], coords[1][i]
    if (arr.ndim == 3):
      # Set all channels to 255 or 0.
      arr[r, c, :] = 255 if (mask[i]) else 0
    else:
      # Grayscale case.
      arr[r, c] = 255 if (mask[i]) else 0
  # Convert back to PIL Image and return.
  return Image.fromarray(arr)


def ChangeBrightness(img: Image.Image, factor: float = 1.2) -> Image.Image:
  r'''
  Adjust image brightness by multiplicative factor.

  Parameters:
    img (PIL.Image): Input image.
    factor (float): Brightness adjustment factor.

  Returns:
    PIL.Image: Brightness-adjusted image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ChangeBrightness

    # Adjust image brightness by multiplicative factor.
    result = ChangeBrightness(img=np.zeros((4, 4)))
    print(result)

  '''

  # Create brightness enhancer object.
  enhancer = ImageEnhance.Brightness(img)
  # Apply enhancement and return result.
  return enhancer.enhance(factor)


def ChangeContrast(img: Image.Image, factor: float = 1.2) -> Image.Image:
  r'''
  Adjust image contrast by multiplicative factor.

  Parameters:
    img (PIL.Image): Input image.
    factor (float): Contrast adjustment factor.

  Returns:
    PIL.Image: Contrast-adjusted image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ChangeContrast

    # Adjust image contrast by multiplicative factor.
    result = ChangeContrast(img=np.zeros((4, 4)))
    print(result)

  '''

  # Create contrast enhancer object.
  enhancer = ImageEnhance.Contrast(img)
  # Apply enhancement and return result.
  return enhancer.enhance(factor)


def AddShotNoise(img: Image.Image, scale: float = 1.0, seed: int | None = None) -> Image.Image:
  r'''
  Simulate shot (Poisson) noise. Higher scale means more photons and less relative noise.

  Model (per-pixel Poisson sampling):

  .. math::

    C \sim \mathrm{Poisson}(I \times s),\quad I_{noisy} = \frac{C}{s}

  where :math:`s` is the scale factor controlling photon counts.

  Parameters:
    img (PIL.Image): Input image.
    scale (float): Scale factor for photon counts.
    seed (int or None): Seed for random number generator for reproducibility.

  Returns:
    PIL.Image: Noisy image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import AddShotNoise

    # Simulate shot (Poisson) noise.
    result = AddShotNoise(img=np.zeros((4, 4)))
    print(result)

  '''

  # Ensure scale is at least a small positive value to avoid division by zero.
  effectiveScale = max(1e-6, float(scale))
  # Initialize random number generator with optional seed.
  rng = np.random.default_rng(seed)
  # Convert image to float32 array.
  arr = np.array(img).astype("float32")
  # Scale image to represent photon counts (higher scale = more photons).
  photonCounts = arr * effectiveScale
  # Apply Poisson noise to photon counts.
  noisyPhotonCounts = rng.poisson(photonCounts).astype("float32")
  # Rescale back to original intensity range.
  noisy = noisyPhotonCounts / effectiveScale
  # Clip to valid pixel range and convert to uint8.
  noisy = np.clip(noisy, 0, 255).astype("uint8")
  # Return as PIL Image.
  return Image.fromarray(noisy)


def DownscaleImage(img: Image.Image, level: float) -> Image.Image:
  r'''
  Downscale image to simulate lossy resolution reduction. Level > 1.0 indicates downscale factor;
  level between 0 and 1.0 indicates inverse scale (e.g., 0.5 means downscale by 2x).

  Parameters:
    img (PIL.Image): Input image.
    level (float): Downscaling severity.

  Returns:
    PIL.Image: Downscaled image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import DownscaleImage

    # Downscale image to simulate lossy resolution reduction.
    result = DownscaleImage(
      img=np.zeros((4, 4)),
      level=0.5,
    )
    print(result)

  '''

  # Interpret level as downscaling severity; ensure it is at least 1.0.
  factor = max(1.0, float(level))
  # If level is between 0 and 1, treat it as inverse scale.
  if (0.0 < level <= 1.0):
    # Invert level to get downscale factor.
    factor = 1.0 / float(level)
  # Get original image dimensions.
  w, h = img.size
  # Compute new smaller dimensions.
  newW = max(1, int(w / factor))
  newH = max(1, int(h / factor))
  # Resize down using bilinear interpolation.
  downscaled = img.resize((newW, newH), resample=Image.BILINEAR)
  # Resize back up using nearest neighbor to preserve blockiness.
  return downscaled.resize((w, h), resample=Image.NEAREST)


def OccludeImage(img: Image.Image, level: float) -> Image.Image:
  r'''
  Occlude center of image with black square proportional to level.
  Level is fraction of image area to occlude (0.0 to 0.9).

  Parameters:
    img (PIL.Image): Input image.
    level (float): Fraction of image area to occlude.

  Returns:
    PIL.Image: Occluded image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import OccludeImage

    # Occlude center of image with black square proportional to level.
    result = OccludeImage(
      img=np.zeros((4, 4)),
      level=0.5,
    )
    print(result)

  '''

  # Create a copy of the input image to avoid mutation.
  out = img.copy()
  # Get image dimensions.
  w, h = out.size
  # Clamp occlusion area fraction to [0, 0.9].
  areaFraction = min(0.9, max(0.0, float(level)))
  # Compute desired occlusion area in pixels.
  rectArea = int(w * h * areaFraction)
  # Compute side length of square with equivalent area.
  side = int(np.sqrt(rectArea))
  # Ensure side is at least 1 and does not exceed image bounds.
  side = max(1, min(side, w, h))
  # Compute top-left corner of centered square.
  x0 = (w - side) // 2
  y0 = (h - side) // 2
  # Compute bottom-right corner.
  x1 = x0 + side
  y1 = y0 + side
  # Create drawing context.
  draw = ImageDraw.Draw(out)
  # Draw black rectangle over center.
  draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
  # Return occluded image.
  return out


def ColorJitter(img: Image.Image, level: float) -> Image.Image:
  r'''
  Apply deterministic color jitter based on level. Level controls brightness, contrast, and saturation.

  Parameters:
    img (PIL.Image): Input image.
    level (float): Jitter severity.

  Returns:
    PIL.Image: Jittered image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ColorJitter

    # Apply deterministic color jitter based on level.
    result = ColorJitter(
      img=np.zeros((4, 4)),
      level=0.5,
    )
    print(result)

  '''

  # Clamp level to reasonable range to avoid extreme effects.
  clampedLevel = min(0.5, max(0.0, float(level)))
  # Compute brightness adjustment factor (1.0 = no change).
  bFactor = 1.0 + clampedLevel
  # Compute contrast adjustment factor.
  cFactor = 1.0 + clampedLevel
  # Compute saturation adjustment factor.
  sFactor = 1.0 + clampedLevel
  # Apply brightness enhancement.
  img2 = ImageEnhance.Brightness(img).enhance(bFactor)
  # Apply contrast enhancement.
  img2 = ImageEnhance.Contrast(img2).enhance(cFactor)
  # Apply saturation enhancement.
  img2 = ImageEnhance.Color(img2).enhance(sFactor)
  # Return jittered image.
  return img2


def FogImage(img: Image.Image, level: float) -> Image.Image:
  r'''
  Simulate fog by blending image with white translucent layer. Level controls fog density.

  Parameters:
    img (PIL.Image): Input image.
    level (float): Fog density level.

  Returns:
    PIL.Image: Foggy image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import FogImage

    # Simulate fog by blending image with white translucent layer.
    result = FogImage(
      img=np.zeros((4, 4)),
      level=0.5,
    )
    print(result)

  '''

  # Get image dimensions.
  w, h = img.size
  try:
    # Generate random noise pattern with fixed seed for consistency.
    noise = (np.random.RandomState(0).rand(h, w) * 255).astype("uint8")
    # Convert noise to grayscale PIL image.
    noiseImg = Image.fromarray(noise).convert("L").resize((w, h))
    # Apply Gaussian blur to noise to simulate atmospheric diffusion.
    noiseImg = noiseImg.filter(ImageFilter.GaussianBlur(radius=max(1, int(level))))
    # Compute blend alpha from level (max 0.7 for visibility).
    alpha = min(0.7, float(level) * 0.02)
    # Create pure white overlay image.
    whiteOverlay = Image.new("RGB", img.size, (255, 255, 255))
    # Blend original image with white using noise as opacity mask.
    combined = Image.composite(whiteOverlay, img, noiseImg.convert("L"))
    # Final blend between original and foggy version.
    return Image.blend(img, combined, alpha)
  except Exception:
    # Fallback to original image on error.
    return img


def PixelateImage(img: Image.Image, level: float) -> Image.Image:
  r'''
  Pixelate image by downscaling and upscaling with nearest neighbor. Level controls pixelation block size.

  Parameters:
    img (PIL.Image): Input image.
    level (float): Pixelation severity.

  Returns:
    PIL.Image: Pixelated image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import PixelateImage

    # Pixelate image by downscaling and upscaling with nearest neighbor.
    result = PixelateImage(
      img=np.zeros((4, 4)),
      level=0.5,
    )
    print(result)

  '''

  # Get original image dimensions.
  w, h = img.size
  # Interpret level as pixelation block size, clamped to [1, 32].
  factor = int(max(1, min(32, float(level))))
  # Compute downscaled dimensions.
  smallW = max(1, w // factor)
  smallH = max(1, h // factor)
  # Downscale using bilinear interpolation.
  small = img.resize((smallW, smallH), resample=Image.BILINEAR)
  # Upscale using nearest neighbor to create blocky effect.
  return small.resize((w, h), resample=Image.NEAREST)


def SaturateImage(img: Image.Image, level: float) -> Image.Image:
  r'''
  Adjust image saturation by multiplicative factor. Level controls saturation change.

  Parameters:
    img (PIL.Image): Input image.
    level (float): Saturation adjustment level.

  Returns:
    PIL.Image: Saturation-adjusted image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import SaturateImage

    # Adjust image saturation by multiplicative factor.
    result = SaturateImage(
      img=np.zeros((4, 4)),
      level=0.5,
    )
    print(result)

  '''

  # Compute saturation factor (1.0 = no change).
  factor = 1.0 + float(level)
  # Create color enhancer and apply saturation change.
  return ImageEnhance.Color(img).enhance(factor)


def ClusteringImageKMeans(sample, kmeans, noChannels=4):
  r'''
  Use a pre-fitted KMeans model to cluster an image.

  Parameters:
    sample (numpy.ndarray): Input image to be clustered.
    kmeans (KMeans): Pre-fitted KMeans model.
    noChannels (int): Number of channels in the image. Default is 4.

  Returns:
    numpy.ndarray: Grayscale image where each pixel value corresponds to its cluster label.

  .. note::
    The function reshapes the input image into a 2D array of pixels, predicts cluster labels using the provided
    KMeans model, and then maps these labels to grayscale values for visualization. The output image has the
    same height and width as the input sample, with pixel values representing cluster assignments.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ClusteringImageKMeans
    from sklearn.cluster import KMeans

    # Assuming "sample" is a NumPy array representing an image and "kmeans" is a pre-fitted KMeans model.
    sample = ... # Load or define your image as a NumPy array (e.g., shape (H, W, 4) for RGBA).

    kmeans = KMeans(n_clusters=3, random_state=42).fit(sample.reshape(-1, 3))  # Fit KMeans on the image data.
    clusteredImage = ClusteringImageKMeans(sample, kmeans, noChannels=3)

  '''

  # Reshape the image to a 2D array of pixels and their color values, then predict cluster labels.
  pixelValues = np.array(sample.copy())
  pixelValues = pixelValues.reshape((-1, noChannels))  # Reshape to (numPixels, numChannels).
  # Sort pixel values to ensure consistent ordering for KMeans prediction.
  pixelValues.sort()
  # Predict cluster labels for each pixel using the pre-fitted KMeans model.
  labels = kmeans.predict(pixelValues)
  # Get the original image dimensions to reshape the clustered labels back to image format.
  height, width = sample.shape[:2]
  # Create an array of grayscale values corresponding to each cluster label.
  grayscaleValues = np.linspace(0, 255, kmeans.n_clusters, dtype=np.uint8)
  # Assign grayscale values to each pixel based on its cluster label and reshape to image dimensions.
  grayscaleImage = grayscaleValues[labels].reshape((height, width))
  return grayscaleImage


def FitGlobalKMeans(
  heDeformedFolderPath,
  targetSize=(256, 256),
  numClusters=3,
  noChannels=4,
  sampleSize=None,
  modelPath="Global_KMeans_Model.p",
  nInit=10,
  batchSize=1000,
  randomState=42,
  verbose=False,
):
  r'''
  Fit a global KMeans model on all image pixels and save it.

  Parameters:
    heDeformedFolderPath (str): Path to the folder containing deformed HE images.
    targetSize (tuple): Target size to resize images for fitting. Default is (256, 256).
    numClusters (int): Number of clusters for KMeans. Default is 3.
    noChannels (int): Number of channels in the images. Default is 4.
    sampleSize (int or None): Number of pixels to sample from each image. If None, use all pixels. Default is None.
    modelPath (str): Path to save the fitted KMeans model. Default is "Global_KMeans_Model.p".
    nInit (int): Number of time the k-means algorithm will be run with different centroid seeds. Default is 10.
    batchSize (int): Size of the mini-batches for MiniBatchKMeans. Default is 1000.
    randomState (int): Random seed for reproducibility. Default is 42.

  Returns:
    sklearn.cluster.KMeans: Fitted KMeans model.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import FitGlobalKMeans

    # Fit a global KMeans model on all image pixels and save it.
    result = FitGlobalKMeans(heDeformedFolderPath="path/to/input")
    print(result)

  '''

  import tqdm  # Import tqdm for progress bar.
  from sklearn.cluster import MiniBatchKMeans
  from HMB.SerializationHelper import WritePickleFile

  allPixels = []
  # List all image files in the specified folder containing deformed HE images.
  files = os.listdir(heDeformedFolderPath)
  # Iterate over each image file in the specified folder, read and resize the image,
  # and collect pixel data for KMeans fitting.
  for file in tqdm.tqdm(files, desc="Collecting pixels for global KMeans"):
    try:
      img = Image.open(os.path.join(heDeformedFolderPath, file))
      img = img.resize(targetSize)
      imgNp = np.array(img)
      if (noChannels is not None):
        if (imgNp.shape[2] < noChannels):
          raise ValueError(f"Image {file} has fewer channels ({imgNp.shape[2]}) than expected ({noChannels}).")
        pixels = imgNp[:, :, :noChannels].reshape(-1, noChannels)
      else:
        pixels = imgNp.reshape(-1, imgNp.shape[2])
      if (sampleSize and pixels.shape[0] > sampleSize):
        idx = np.random.choice(pixels.shape[0], sampleSize, replace=False)
        pixels = pixels[idx]
      allPixels.append(pixels)
    except Exception as e:
      if (verbose):
        fprint(f"Error processing file {file}: {e}")
      continue
  # Stack all collected pixel data into a single array for KMeans fitting.
  allPixels = np.vstack(allPixels)
  if (verbose):
    fprint(f"Collected {allPixels.shape[0]} pixels for KMeans fitting.")
  # Initialize the MiniBatchKMeans model with specified parameters for efficient clustering on large datasets.
  kmeans = MiniBatchKMeans(
    n_clusters=numClusters,  # Number of clusters.
    random_state=randomState,  # For reproducibility.
    n_init=nInit,  # Number of initializations to run.
    batch_size=batchSize,  # Use mini-batches for efficiency.
  )  # Initialize MiniBatchKMeans.
  if (verbose):
    fprint(f"Fitting KMeans on {allPixels.shape[0]} pixels...")
  # Fit the KMeans model on the collected pixel data.
  kmeans.fit(allPixels)
  if (verbose):
    fprint("KMeans fitting completed.")
  # Save the fitted KMeans model to a file.
  WritePickleFile(modelPath, kmeans)
  return kmeans


# Define the main class to handle feature extraction and visualization.
class MultiChannelFeatureExtractor():
  r'''
  Class for extracting various image features such as HOG, K-Means clustering, Sobel edges, and Local Binary Patterns (LBP).
  The class allows configuration of feature extraction parameters and provides methods to compute each feature layer from an input RGB image.

  Parameters:
    featureConfig (dict, optional): A dictionary containing configuration parameters for feature extraction. If None, default parameters will be used.

  Features:
    - HOG (Histogram of Oriented Gradients): Extracts gradient orientation histograms from the image.
    - K-Means Clustering: Segments the image into clusters based on color similarity.
    - Sobel Edge Detection: Computes edge magnitude using the Sobel operator.
    - Local Binary Patterns (LBP): Captures texture information by comparing pixel intensities.
    - Hematoxylin Stain Separation (HED): Separates stains using the Hematoxylin-Eosin-DAB color space conversion matrix.
    - Hematoxylin Stain: Extracts the Hematoxylin channel using color deconvolution.
    - Gabor Filter: Extracts frequency and orientation information from the image.
    - Canny Edge Detection: Detects edges using the Canny algorithm.
    - Local Entropy: Measures the randomness or complexity of pixel intensities in local regions.
    - Difference of Gaussians (DoG): Enhances edges by subtracting two Gaussian blurred versions of the image.
    - Multi-Orientation Gabor Filter: Applies Gabor filters at multiple orientations to capture texture information.
    - Eosin Stain: Extracts the Eosin channel using color deconvolution.
    - Laplacian Edge and Blob Detection: Computes the Laplacian of the image to detect edges and blobs.
    - Frangi Vesselness: Enhances vessel-like and tube-like structures using the Frangi filter.
    - Sato Tube-like Structure: Enhances tube-like structures using the Sato filter.
    - Local Variance: Computes the variance of pixel intensities in local neighborhoods.
    - Hue: Extracts the Hue channel from the HSV color space.
    - Saturation: Extracts the Saturation channel from the HSV color space.
    - Lightness: Extracts the Lightness channel from the CIELAB color space.
    - Green-Red (A Channel): Extracts the Green-Red channel from the CIELAB color space.
    - Blue-Yellow (B Channel): Extracts the Blue-Yellow channel from the CIELAB color space.

  Examples
  --------
  .. code-block:: python

    from skimage.io import imread
    from HMB.ImagesHelper import MultiChannelFeatureExtractor

    # Define the file path for the input histopathology image.
    imgPath = r"path/to/your/input/image.png"
    # Define the output file paths for the multi-channel TIFF and visualization PNG.
    outputPath = r"path/to/your/output/image.tiff"
    visualizationPath = r"path/to/your/output/image.png"
    # Instantiate the feature extractor class.
    extractorInstance = MultiChannelFeatureExtractor
    # Load the test image from the specified file path.
    loadedImage = extractorInstance.LoadImageFromPath(imgPath)
    # Define the optimal three-channel feature list for breast cancer histopathology.
    optimalFeatureList = ["Frangi", "MultiGabor", "LocalVariance"]
    # Generate the custom multi-channel image using the recommended optimal feature list.
    optimalStackedImage = extractorInstance.GenerateCustomFeatureImage(loadedImage, optimalFeatureList)
    # Save the full three-channel data as a scientific TIFF file.
    extractorInstance.SaveMultiChannelImage(optimalStackedImage, outputPath)
    # Save the first three channels as a standard PNG for visual inspection.
    extractorInstance.SaveVisualizationImage(optimalStackedImage, visualizationPath)
    # Extract and visualize the specific feature layers from the loaded image.
    featureLayerDict = extractorInstance.ExtractSpecificFeatureLayers(loadedImage, optimalFeatureList)
    extractorInstance.PlotFeatureLayers(loadedImage, featureLayerDict)

    # Read the saved TIFF file to verify the integrity of the saved data.
    loadedTiffImage = tifffile.imread(outputPath)
    # Print the shape of the loaded TIFF image to confirm it matches the expected dimensions.
    print("The shape of the loaded TIFF image is:", loadedTiffImage.shape)

  '''

  # Define the constructor to initialize the feature extractor.
  def __init__(self, featureConfig=None):
    r'''
    Initialize the `MultiChannelFeatureExtractor` with optional feature configuration.

    Parameters:
      featureConfig (dict, optional): A dictionary containing configuration parameters for feature extraction. If None, default parameters will be used.

    Feature configuration parameters include:
      - "PixelsPerCell": Tuple[int, int], default (8, 8). # Default value for HOG feature extraction.
      - "CellsPerBlock": Tuple[int, int], default (3, 3). # Default value for HOG feature extraction.
      - "Orientations": int, default 9. # Default value for HOG feature extraction.
      - "KMeansClusters": int, default 5. # Default number of clusters for K-Means clustering.
      - "LbpRadius": int, default 3. # Default radius for Local Binary Patterns (LBP) feature extraction.
      - "LbpPoints": int, default 24. # Default number of points for Local Binary Patterns (LBP) feature extraction.
      - "GaborFrequency": float, default 0.1. # Default frequency for Gabor filter feature extraction.
      - "GaborTheta": float, default 0.0. # Default orientation for Gabor filter feature extraction.
      - "CannySigma": float, default 1.0. # Default sigma value for Canny edge detection.
      - "EntropyRadius": int, default 5. # Default radius for local entropy feature extraction.
      - "DoGLowSigma": float, default 1. # Default low sigma value for Difference of Gaussians (DoG) feature extraction.
      - "DoGHighSigma": float, default 3. # Default high sigma value for Difference of Gaussians (DoG) feature extraction.
      - "GaborThetaList": List[float], default [0.0, 0.785, 1.57, 2.355]. # Default list of orientations for multi-orientation Gabor filter feature extraction.
      - "LocalVarianceSize": int, default 15. # Default size for local variance feature extraction.

    Examples
    --------
    .. code-block:: python

      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Initialize the `MultiChannelFeatureExtractor` with optional feature configuration.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

    '''

    # Check if the feature configuration is not provided.
    if (featureConfig is None):
      # Set the default feature configuration dictionary.
      self.featureConfig = {
        "PixelsPerCell"    : (8, 8),  # Default value for HOG feature extraction.
        "CellsPerBlock"    : (3, 3),  # Default value for HOG feature extraction.
        "Orientations"     : 9,  # Default value for HOG feature extraction.
        "KMeansClusters"   : 4,  # Default number of clusters for K-Means clustering.
        "LbpRadius"        : 5,  # Default radius for Local Binary Patterns (LBP) feature extraction.
        "LbpPoints"        : 24,  # Default number of points for Local Binary Patterns (LBP) feature extraction.
        "GaborFrequency"   : 0.1,  # Default frequency for Gabor filter feature extraction.
        "GaborTheta"       : 0.0,  # Default orientation for Gabor filter feature extraction.
        "CannySigma"       : 1.0,  # Default sigma value for Canny edge detection.
        "EntropyRadius"    : 5,  # Default radius for local entropy feature extraction.
        "DoGLowSigma"      : 1,  # Default low sigma value for Difference of Gaussians (DoG) feature extraction.
        "DoGHighSigma"     : 3,  # Default high sigma value for Difference of Gaussians (DoG) feature extraction.
        # Default list of orientations for multi-orientation Gabor filter feature extraction.
        "GaborThetaList"   : [0.0, 0.785, 1.57, 2.355],
        "LocalVarianceSize": 15,  # Default size for local variance feature extraction.
      }
    else:
      # Assign the provided feature configuration dictionary.
      self.featureConfig = featureConfig

    # Initialize the K-Means clustering model attribute to None.
    self.kmeansModel = None

  # Define the method to load an image from a given file path.
  def LoadImageFromPath(self, inputImagePath):
    r'''
    Load an RGB image from the specified file path and return it as a NumPy array.

    Parameters:
      inputImagePath (str): The file path to the input RGB image.

    Returns:
      numpy.ndarray: The loaded RGB image as a NumPy array.

    Examples
    --------
    .. code-block:: python

      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Load an RGB image from the specified file path and return it as a NumPy array.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.LoadImageFromPath(inputImagePath="path/to/input")
      print(result)

    '''

    # Import the image reading function from the skimage library.
    from skimage.io import imread

    # Load the RGB image using the provided file path.
    loadedRgbImage = imread(inputImagePath)
    # Return the loaded image array to the caller.
    return loadedRgbImage

  # Define the method to compute the Histogram of Oriented Gradients layer.
  def ComputeHogLayer(self, inputRgbImage):
    r'''
    Compute the Histogram of Oriented Gradients (HOG) layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized HOG feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Histogram of Oriented Gradients (HOG) layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeHogLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the HOG feature extraction function.
    from skimage.feature import hog
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for gradient computation.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the HOG features and retrieve the visualization image.
    hogResult = hog(
      grayscaleImage,
      orientations=self.featureConfig["Orientations"],
      pixels_per_cell=self.featureConfig["PixelsPerCell"],
      cells_per_block=self.featureConfig["CellsPerBlock"],
      visualize=True,
    )
    # Extract the visualization array from the returned tuple.
    hogLayer = hogResult[1]
    # Normalize the HOG layer to a zero-to-one range.
    normalizedLayer = (
      (hogLayer - np.min(hogLayer)) /
      (np.max(hogLayer) - np.min(hogLayer) + 1e-8)
    )
    # Return the normalized HOG layer.
    return normalizedLayer

  # Define the method to fit the K-Means clustering model on a reference image.
  def FitClusteringModel(self, referenceImage):
    r'''
    Fit the K-Means clustering model on a reference image to establish consistent cluster centers for the dataset.

    Parameters:
      referenceImage (numpy.ndarray or str): The reference RGB image array or file path to the image.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Fit the K-Means clustering model on a reference image to establish consistent cluster centers fo...
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      instance.FitClusteringModel(referenceImage=np.zeros((4, 4)))

    '''

    # Import the K-Means clustering model.
    from sklearn.cluster import KMeans

    # Check if the reference image is a file path.
    if isinstance(referenceImage, str):
      # Load the reference image from the file path.
      referenceImage = self.LoadImageFromPath(referenceImage)

    # Reshape the reference image into a two-dimensional array of pixels.
    referencePixelArray = referenceImage.reshape(-1, 3)
    # Initialize the K-Means clustering model with the configured parameters.
    self.kmeansModel = KMeans(
      n_clusters=self.featureConfig["KMeansClusters"],
      random_state=42,
      # Number of times the k-means algorithm will be run with different centroid seeds.
      n_init=25,
    )
    # Fit the model to the reference pixel array to find consistent cluster centers.
    self.kmeansModel.fit(referencePixelArray)
    # Print a confirmation message to the standard output.
    print("The K-Means clustering model has been successfully fitted on the reference image.")

  # Define the method to compute the K-Means clustering layer.
  def ComputeClusteringLayer(self, inputRgbImage):
    r'''
    Compute the K-Means clustering layer from the input RGB image using the fitted model.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized clustering feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the K-Means clustering layer from the input RGB image using the fitted model.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeClusteringLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''
    # Check if the K-Means model has been fitted on a reference image.
    if (self.kmeansModel is None):
      # Raise an error if the model has not been fitted yet.
      raise RuntimeError(
        "The K-Means model must be fitted on a reference image using "
        "`FitClusteringModel` before computing the clustering layer."
      )
    # Reshape the image into a two-dimensional array of pixels.
    pixelArray = inputRgbImage.reshape(-1, 3)
    # Predict the cluster labels for each pixel using the fitted model.
    clusterLabels = self.kmeansModel.predict(pixelArray)
    # Reshape the labels back to the original image dimensions.
    clusterImage = clusterLabels.reshape(inputRgbImage.shape[0], inputRgbImage.shape[1])
    # Normalize the cluster labels to a zero-to-one range.
    normalizedLayer = clusterImage / (self.featureConfig["KMeansClusters"] - 1)
    # Return the normalized clustering layer.
    return normalizedLayer

  # Define the method to compute the Sobel edge detection layer.
  def ComputeEdgeLayer(self, inputRgbImage):
    r'''
    Compute the Sobel edge detection layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Sobel edge feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Sobel edge detection layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeEdgeLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray
    # Import the Sobel edge detection filter.
    from skimage.filters import sobel

    # Convert the RGB image to grayscale for edge detection.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the Sobel edge magnitude for the grayscale image.
    edgeLayer = sobel(grayscaleImage)
    # Normalize the edge layer to a zero-to-one range.
    normalizedLayer = (
      (edgeLayer - np.min(edgeLayer)) /
      (np.max(edgeLayer) - np.min(edgeLayer) + 1e-8)
    )
    # Return the normalized edge layer.
    return normalizedLayer

  # Define the method to compute the Local Binary Patterns texture layer.
  def ComputeTextureLayer(self, inputRgbImage):
    r'''
    Compute the Local Binary Patterns (LBP) texture layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized LBP texture feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Local Binary Patterns (LBP) texture layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeTextureLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    import cv2
    from skimage.feature import local_binary_pattern

    # Convert the RGB image to grayscale for texture analysis.
    grayscaleImage = cv2.cvtColor(inputRgbImage, cv2.COLOR_RGB2GRAY)
    # Compute the Local Binary Patterns for the grayscale image.
    lbpImage = local_binary_pattern(
      grayscaleImage,
      self.featureConfig["LbpPoints"],
      self.featureConfig["LbpRadius"],
      method="uniform"
    )
    # Normalize the LBP image to a zero-to-one range.
    normalizedLayer = (
      (lbpImage - np.min(lbpImage)) /
      (np.max(lbpImage) - np.min(lbpImage) + 1e-8)
    )
    # Return the normalized texture layer.
    return normalizedLayer

  # Define the method to compute the Hematoxylin stain separation layer.
  def ComputeStainLayer(self, inputRgbImage):
    r'''
    Compute the Hematoxylin stain separation layer using the HED color space.
    Suitable with Hematoxylin-Eosin-DAB stained images in digital pathology.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized stain separation feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Hematoxylin stain separation layer using the HED color space.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeStainLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the stain separation function.
    from skimage.color import separate_stains
    # Import the HED to RGB conversion matrix.
    from skimage.color import hed_from_rgb

    # Check if the input image requires normalization to float.
    if (inputRgbImage.dtype == np.uint8):
      # Convert the input image to float64 and normalize by dividing by 255.
      floatImage = inputRgbImage.astype(np.float64) / 255.0
    else:
      # Assign the input image directly if it is already a float type.
      floatImage = inputRgbImage
    # Separate the stains using the HED color space conversion matrix.
    separatedStains = separate_stains(floatImage, hed_from_rgb)
    # Extract the first channel which corresponds to Hematoxylin.
    hematoxylinChannel = separatedStains[:, :, 0]
    # Normalize the Hematoxylin channel to a zero-to-one range.
    normalizedLayer = (
      (hematoxylinChannel - np.min(hematoxylinChannel)) /
      (np.max(hematoxylinChannel) - np.min(hematoxylinChannel) + 1e-8)
    )
    # Return the normalized stain separation layer.
    return normalizedLayer

  # Define the method to compute the Hematoxylin stain layer using color deconvolution.
  def ComputeHematoxylinLayer(self, inputRgbImage):
    r'''
    Compute the Hematoxylin stain layer using color deconvolution.
    Suitable with Hematoxylin-Eosin-DAB stained images in digital pathology.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Hematoxylin feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Hematoxylin stain layer using color deconvolution.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeHematoxylinLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to HED conversion function.
    from skimage.color import rgb2hed

    # Separate the stains using the Hematoxylin-Eosin-DAB color space matrix.
    stainSeparatedImage = rgb2hed(inputRgbImage)
    # Extract the first channel which corresponds to the Hematoxylin stain.
    hematoxylinChannel = stainSeparatedImage[:, :, 0]
    # Normalize the Hematoxylin channel to a zero-to-one range.
    normalizedLayer = (
      (hematoxylinChannel - np.min(hematoxylinChannel)) /
      (np.max(hematoxylinChannel) - np.min(hematoxylinChannel) + 1e-8)
    )
    # Return the normalized Hematoxylin layer.
    return normalizedLayer

  # Define the method to compute the Gabor filter texture layer.
  def ComputeGaborLayer(self, inputRgbImage):
    r'''
    Compute the Gabor filter texture layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Gabor filter feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Gabor filter texture layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeGaborLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Gabor filter function.
    from skimage.filters import gabor
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for frequency analysis.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Apply the Gabor filter to the grayscale image.
    gaborFilterResult = gabor(
      grayscaleImage,
      frequency=self.featureConfig["GaborFrequency"],
      theta=self.featureConfig["GaborTheta"]
    )
    # Extract the real part of the complex Gabor filter response.
    gaborRealPart = gaborFilterResult[0]
    # Normalize the Gabor response to a zero-to-one range.
    normalizedLayer = (
      (gaborRealPart - np.min(gaborRealPart)) /
      (np.max(gaborRealPart) - np.min(gaborRealPart) + 1e-8)
    )
    # Return the normalized Gabor filter layer.
    return normalizedLayer

  # Define the method to compute the Canny edge detection layer.
  def ComputeCannyLayer(self, inputRgbImage):
    r'''
    Compute the Canny edge detection layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The Canny edge feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Canny edge detection layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeCannyLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Canny edge detection function.
    from skimage.feature import canny
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for advanced edge detection.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the Canny edges using the configured sigma parameter.
    cannyEdges = canny(grayscaleImage, sigma=self.featureConfig["CannySigma"])
    # Convert the boolean edge map to a floating-point array.
    floatEdgeLayer = cannyEdges.astype(np.float32)
    # Return the Canny edge layer which is already in a zero-to-one range.
    return floatEdgeLayer

  # Define the method to compute the local entropy texture layer.
  def ComputeEntropyLayer(self, inputRgbImage):
    r'''
    Compute the local entropy texture layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized local entropy feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the local entropy texture layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeEntropyLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the disk structuring element.
    from skimage.morphology import disk
    # Import the rank filters module.
    from skimage.filters import rank
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for entropy computation.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Scale the grayscale image to eight-bit unsigned integer format.
    uint8Image = (grayscaleImage * 255).astype(np.uint8)
    # Create a disk structuring element for the local entropy filter.
    diskElement = disk(self.featureConfig["EntropyRadius"])
    # Compute the local entropy of the image using the disk element.
    entropyLayer = rank.entropy(uint8Image, diskElement)
    # Normalize the entropy layer to a zero-to-one range.
    normalizedLayer = (
      (entropyLayer - np.min(entropyLayer)) /
      (np.max(entropyLayer) - np.min(entropyLayer) + 1e-8)
    )
    # Return the normalized entropy layer.
    return normalizedLayer

  # Define the method to compute the Difference of Gaussians blob detection layer.
  def ComputeDoGLayer(self, inputRgbImage):
    r'''
    Compute the Difference of Gaussians (DoG) blob detection layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized DoG feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Difference of Gaussians (DoG) blob detection layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeDoGLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Difference of Gaussians filter.
    from skimage.filters import difference_of_gaussians
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for blob detection.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the Difference of Gaussians using the configured sigma values.
    dogLayer = difference_of_gaussians(
      grayscaleImage, self.featureConfig["DoGLowSigma"],
      self.featureConfig["DoGHighSigma"]
    )
    # Normalize the DoG layer to a zero-to-one range.
    normalizedLayer = (
      (dogLayer - np.min(dogLayer)) /
      (np.max(dogLayer) - np.min(dogLayer) + 1e-8)
    )
    # Return the normalized DoG layer.
    return normalizedLayer

  # Define the method to compute the multi-orientation Gabor texture layer.
  def ComputeMultiGaborLayer(self, inputRgbImage):
    r'''
    Compute the multi-orientation Gabor texture layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized multi-orientation Gabor feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the multi-orientation Gabor texture layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeMultiGaborLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Gabor filter function.
    from skimage.filters import gabor
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for frequency analysis.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Initialize an empty list to store the Gabor responses for each orientation.
    gaborResponseList = []
    # Iterate through each theta value in the configured list.
    for currentTheta in self.featureConfig["GaborThetaList"]:
      # Apply the Gabor filter for the current orientation.
      gaborFilterResult = gabor(
        grayscaleImage,
        frequency=self.featureConfig["GaborFrequency"],
        theta=currentTheta
      )
      # Extract the real part of the complex Gabor filter response.
      gaborRealPart = gaborFilterResult[0]
      # Append the real part to the response list.
      gaborResponseList.append(gaborRealPart)
    # Stack the Gabor responses into a three-dimensional array to compute the maximum across orientations.
    stackedGaborResponses = np.stack(gaborResponseList, axis=-1)
    # Compute the maximum response across all orientations for each pixel.
    maxGaborResponse = np.max(stackedGaborResponses, axis=-1)
    # Normalize the maximum Gabor response to a zero-to-one range.
    normalizedLayer = (
      (maxGaborResponse - np.min(maxGaborResponse)) /
      (np.max(maxGaborResponse) - np.min(maxGaborResponse) + 1e-8)
    )
    # Return the normalized multi-orientation Gabor layer.
    return normalizedLayer

  # Define the method to compute the Eosin stain layer using color deconvolution.
  def ComputeEosinLayer(self, inputRgbImage):
    r'''
    Compute the Eosin stain layer using color deconvolution.
    Suitable with Hematoxylin-Eosin-DAB stained images in digital pathology.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Eosin feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Eosin stain layer using color deconvolution.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeEosinLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to HED conversion function.
    from skimage.color import rgb2hed

    # Separate the stains using the Hematoxylin-Eosin-DAB color space matrix.
    stainSeparatedImage = rgb2hed(inputRgbImage)
    # Extract the second channel which corresponds to the Eosin stain.
    eosinChannel = stainSeparatedImage[:, :, 1]
    # Normalize the Eosin channel to a zero-to-one range.
    normalizedLayer = (
      (eosinChannel - np.min(eosinChannel)) /
      (np.max(eosinChannel) - np.min(eosinChannel) + 1e-8)
    )
    # Return the normalized Eosin layer.
    return normalizedLayer

  # Define the method to compute the Laplacian edge and blob detection layer.
  def ComputeLaplacianLayer(self, inputRgbImage):
    r'''
    Compute the Laplacian edge and blob detection layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Laplacian feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Laplacian edge and blob detection layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeLaplacianLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Laplacian filter function.
    from skimage.filters import laplace
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for Laplacian computation.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the Laplacian of the grayscale image.
    laplacianLayer = laplace(grayscaleImage)
    # Take the absolute value to capture both positive and negative edges.
    absoluteLaplacian = np.abs(laplacianLayer)
    # Normalize the Laplacian layer to a zero-to-one range.
    normalizedLayer = (
      (absoluteLaplacian - np.min(absoluteLaplacian)) /
      (np.max(absoluteLaplacian) - np.min(absoluteLaplacian) + 1e-8)
    )
    # Return the normalized Laplacian layer.
    return normalizedLayer

  # Define the method to compute the Frangi vesselness and tube-like structure layer.
  def ComputeFrangiLayer(self, inputRgbImage):
    r'''
    Compute the Frangi vesselness and tube-like structure layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Frangi feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Frangi vesselness and tube-like structure layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeFrangiLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Frangi filter function.
    from skimage.filters import frangi
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for Frangi computation.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the Frangi filter response for the grayscale image.
    frangiLayer = frangi(grayscaleImage)
    # Normalize the Frangi layer to a zero-to-one range.
    normalizedLayer = (
      (frangiLayer - np.min(frangiLayer)) /
      (np.max(frangiLayer) - np.min(frangiLayer) + 1e-8)
    )
    # Return the normalized Frangi layer.
    return normalizedLayer

  # Define the method to compute the Sato tube-like structure layer.
  def ComputeSatoLayer(self, inputRgbImage):
    r'''
    Compute the Sato tube-like structure layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Sato feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Sato tube-like structure layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeSatoLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the Sato filter function.
    from skimage.filters import sato
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for Sato computation.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the Sato filter response for the grayscale image.
    satoLayer = sato(grayscaleImage)
    # Normalize the Sato layer to a zero-to-one range.
    normalizedLayer = (
      (satoLayer - np.min(satoLayer)) /
      (np.max(satoLayer) - np.min(satoLayer) + 1e-8)
    )
    # Return the normalized Sato layer.
    return normalizedLayer

  # Define the method to compute the local variance texture layer.
  def ComputeLocalVarianceLayer(self, inputRgbImage):
    r'''
    Compute the local variance texture layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized local variance feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the local variance texture layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeLocalVarianceLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the uniform filter function.
    from scipy.ndimage import uniform_filter
    # Import the RGB to grayscale conversion function.
    from skimage.color import rgb2gray

    # Convert the RGB image to grayscale for variance computation.
    grayscaleImage = rgb2gray(inputRgbImage)
    # Compute the local mean using a uniform filter.
    localMean = uniform_filter(grayscaleImage, size=self.featureConfig["LocalVarianceSize"])
    # Compute the local mean of the squared image.
    localMeanSq = uniform_filter(grayscaleImage ** 2, size=self.featureConfig["LocalVarianceSize"])
    # Compute the local variance using the mean and mean of squares.
    localVariance = localMeanSq - localMean ** 2
    # Ensure no negative values due to floating point inaccuracies.
    localVariance = np.maximum(localVariance, 0)
    # Normalize the local variance layer to a zero-to-one range.
    normalizedLayer = (
      (localVariance - np.min(localVariance)) /
      (np.max(localVariance) - np.min(localVariance) + 1e-8)
    )
    # Return the normalized local variance layer.
    return normalizedLayer

  # Define the method to compute the Hue color space layer.
  def ComputeHueLayer(self, inputRgbImage):
    r'''
    Compute the Hue color space layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Hue feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Hue color space layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeHueLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to HSV conversion function.
    from skimage.color import rgb2hsv

    # Convert the RGB image to the HSV color space.
    hsvImage = rgb2hsv(inputRgbImage)
    # Extract the Hue channel from the HSV image.
    hueChannel = hsvImage[:, :, 0]
    # Normalize the Hue channel to a zero-to-one range.
    normalizedLayer = (
      (hueChannel - np.min(hueChannel)) /
      (np.max(hueChannel) - np.min(hueChannel) + 1e-8)
    )
    # Return the normalized Hue layer.
    return normalizedLayer

  # Define the method to compute the Saturation color space layer.
  def ComputeSaturationLayer(self, inputRgbImage):
    r'''
    Compute the Saturation color space layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Saturation feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Saturation color space layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeSaturationLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to HSV conversion function.
    from skimage.color import rgb2hsv

    # Convert the RGB image to the HSV color space.
    hsvImage = rgb2hsv(inputRgbImage)
    # Extract the Saturation channel from the HSV image.
    saturationChannel = hsvImage[:, :, 1]
    # Normalize the Saturation channel to a zero-to-one range.
    normalizedLayer = (
      (saturationChannel - np.min(saturationChannel)) /
      (np.max(saturationChannel) - np.min(saturationChannel) + 1e-8)
    )
    # Return the normalized Saturation layer.
    return normalizedLayer

  # Define the method to compute the Lightness color space layer.
  def ComputeLightnessLayer(self, inputRgbImage):
    r'''
    Compute the Lightness color space layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized Lightness feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Lightness color space layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeLightnessLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to LAB conversion function.
    from skimage.color import rgb2lab

    # Convert the RGB image to the CIELAB color space.
    labImage = rgb2lab(inputRgbImage)
    # Extract the Lightness channel from the LAB image.
    lightnessChannel = labImage[:, :, 0]
    # Normalize the Lightness channel to a zero-to-one range.
    normalizedLayer = (
      (lightnessChannel - np.min(lightnessChannel)) /
      (np.max(lightnessChannel) - np.min(lightnessChannel) + 1e-8)
    )
    # Return the normalized Lightness layer.
    return normalizedLayer

  # Define the method to compute the Green-Red color space layer.
  def ComputeAChannelLayer(self, inputRgbImage):
    r'''
    Compute the Green-Red (A) color space layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized A channel feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Green-Red (A) color space layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeAChannelLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to LAB conversion function.
    from skimage.color import rgb2lab

    # Convert the RGB image to the CIELAB color space.
    labImage = rgb2lab(inputRgbImage)
    # Extract the Green-Red channel from the LAB image.
    aChannel = labImage[:, :, 1]
    # Normalize the A channel to a zero-to-one range.
    normalizedLayer = (
      (aChannel - np.min(aChannel)) /
      (np.max(aChannel) - np.min(aChannel) + 1e-8)
    )
    # Return the normalized A channel layer.
    return normalizedLayer

  # Define the method to compute the Blue-Yellow color space layer.
  def ComputeBChannelLayer(self, inputRgbImage):
    r'''
    Compute the Blue-Yellow (B) color space layer from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.

    Returns:
      numpy.ndarray: The normalized B channel feature layer.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Compute the Blue-Yellow (B) color space layer from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ComputeBChannelLayer(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Import the RGB to LAB conversion function.
    from skimage.color import rgb2lab

    # Convert the RGB image to the CIELAB color space.
    labImage = rgb2lab(inputRgbImage)
    # Extract the Blue-Yellow channel from the LAB image.
    bChannel = labImage[:, :, 2]
    # Normalize the B channel to a zero-to-one range.
    normalizedLayer = (
      (bChannel - np.min(bChannel)) /
      (np.max(bChannel) - np.min(bChannel) + 1e-8)
    )
    # Return the normalized B channel layer.
    return normalizedLayer

  # Define the method to generate a custom multi-channel image based on a list of features.
  def GenerateCustomFeatureImage(self, inputRgbImage, featureList):
    r'''
    Generate a custom multi-channel image based on a list of requested features.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.
      featureList (list): A list of feature names to extract and stack.

    Feature names can include:
      - "R", "G", "B": Individual RGB channels.
      - "Hog": Histogram of Oriented Gradients.
      - "Clustering": K-Means clustering.
      - "Edge": Sobel edge detection.
      - "Texture": Local Binary Patterns.
      - "Stain": Hematoxylin stain separation.
      - "Hematoxylin": Hematoxylin stain layer.
      - "Gabor": Gabor filter texture.
      - "Canny": Canny edge detection.
      - "Entropy": Local entropy texture.
      - "DoG": Difference of Gaussians blob detection.
      - "MultiGabor": Multi-orientation Gabor texture.
      - "Eosin": Eosin stain layer.
      - "Laplacian": Laplacian edge and blob detection.
      - "Frangi": Frangi vesselness and tube-like structure.
      - "Sato": Sato tube-like structure.
      - "LocalVariance": Local variance texture.
      - "Hue": Hue color space.
      - "Saturation": Saturation color space.
      - "Lightness": Lightness color space.
      - "AChannel": Green-Red (A) color space.
      - "BChannel": Blue-Yellow (B) color space.

    Returns:
      numpy.ndarray: The generated custom multi-channel image array.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Generate a custom multi-channel image based on a list of requested features.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.GenerateCustomFeatureImage(
      inputRgbImage=np.zeros((4, 4)),
      featureList=[1, 2, 3],
      )
      print(result)

    '''

    # Initialize an empty list to store the selected channels.
    channelList = []
    # Check if the input image requires normalization to float.
    if (inputRgbImage.dtype == np.uint8):
      # Convert the input image to float32 and normalize by dividing by 255.
      normalizedRgb = inputRgbImage.astype(np.float32) / 255.0
    else:
      # Assign the input image directly if it is already a float type.
      normalizedRgb = inputRgbImage
    # Define the mapping dictionary for feature names to their respective computation methods.
    featureMethodMap = {
      "Hog"          : self.ComputeHogLayer,
      "Clustering"   : self.ComputeClusteringLayer,
      "Edge"         : self.ComputeEdgeLayer,
      "Texture"      : self.ComputeTextureLayer,
      "Stain"        : self.ComputeStainLayer,
      "Hematoxylin"  : self.ComputeHematoxylinLayer,
      "Gabor"        : self.ComputeGaborLayer,
      "Canny"        : self.ComputeCannyLayer,
      "Entropy"      : self.ComputeEntropyLayer,
      "DoG"          : self.ComputeDoGLayer,
      "MultiGabor"   : self.ComputeMultiGaborLayer,
      "Eosin"        : self.ComputeEosinLayer,
      "Laplacian"    : self.ComputeLaplacianLayer,
      "Frangi"       : self.ComputeFrangiLayer,
      "Sato"         : self.ComputeSatoLayer,
      "LocalVariance": self.ComputeLocalVarianceLayer,
      "Hue"          : self.ComputeHueLayer,
      "Saturation"   : self.ComputeSaturationLayer,
      "Lightness"    : self.ComputeLightnessLayer,
      "AChannel"     : self.ComputeAChannelLayer,
      "BChannel"     : self.ComputeBChannelLayer
    }
    # Iterate through each requested feature or channel name.
    for featureName in featureList:
      # Check if the requested feature is the Red channel.
      if (featureName == "R"):
        # Extract the Red channel from the normalized RGB image.
        channelList.append(normalizedRgb[:, :, 0])
      # Check if the requested feature is the Green channel.
      elif (featureName == "G"):
        # Extract the Green channel from the normalized RGB image.
        channelList.append(normalizedRgb[:, :, 1])
      # Check if the requested feature is the Blue channel.
      elif (featureName == "B"):
        # Extract the Blue channel from the normalized RGB image.
        channelList.append(normalizedRgb[:, :, 2])
      # Check if the requested feature exists in the method mapping dictionary.
      elif (featureName in featureMethodMap):
        # Compute the feature layer using the mapped method.
        computedLayer = featureMethodMap[featureName](inputRgbImage)
        # Append the computed layer to the channel list.
        channelList.append(computedLayer)
      else:
        # Raise a value error for unrecognized feature names.
        raise ValueError("Unrecognized feature name provided: " + featureName)
    # Stack the collected channels along the last axis to form the custom image.
    customImage = np.stack(channelList, axis=-1)
    # Return the generated custom multi-channel image array.
    return customImage

  # Define the method to extract all configured feature layers.
  def ExtractAllFeatureLayers(self, inputRgbImage, isDigitalPathologyImage=False):
    r'''
    Extract all configured feature layers from the input RGB image.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.
      isDigitalPathologyImage (bool): Flag indicating if the image is a digital pathology image.

    Returns:
      dict: A dictionary containing all extracted feature layers.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Extract all configured feature layers from the input RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ExtractAllFeatureLayers(inputRgbImage=np.zeros((4, 4)))
      print(result)

    '''

    # Initialize an empty dictionary to store the feature layers.
    featureLayerDict = {}
    # Compute and store the Histogram of Oriented Gradients layer.
    featureLayerDict["HogLayer"] = self.ComputeHogLayer(inputRgbImage)
    # Compute and store the K-Means clustering layer.
    featureLayerDict["ClusteringLayer"] = self.ComputeClusteringLayer(inputRgbImage)
    # Compute and store the Sobel edge detection layer.
    featureLayerDict["EdgeLayer"] = self.ComputeEdgeLayer(inputRgbImage)
    # Compute and store the Local Binary Patterns texture layer.
    featureLayerDict["TextureLayer"] = self.ComputeTextureLayer(inputRgbImage)
    # Compute and store the Gabor filter texture layer.
    featureLayerDict["GaborLayer"] = self.ComputeGaborLayer(inputRgbImage)
    # Compute and store the Canny edge detection layer.
    featureLayerDict["CannyLayer"] = self.ComputeCannyLayer(inputRgbImage)
    # Compute and store the local entropy texture layer.
    featureLayerDict["EntropyLayer"] = self.ComputeEntropyLayer(inputRgbImage)
    # Compute and store the Difference of Gaussians blob detection layer.
    featureLayerDict["DoGLayer"] = self.ComputeDoGLayer(inputRgbImage)
    # Compute and store the multi-orientation Gabor texture layer.
    featureLayerDict["MultiGaborLayer"] = self.ComputeMultiGaborLayer(inputRgbImage)
    # Compute and store the Laplacian edge and blob detection layer.
    featureLayerDict["LaplacianLayer"] = self.ComputeLaplacianLayer(inputRgbImage)
    # Compute and store the Frangi vesselness layer.
    featureLayerDict["FrangiLayer"] = self.ComputeFrangiLayer(inputRgbImage)
    # Compute and store the Sato tube-like structure layer.
    featureLayerDict["SatoLayer"] = self.ComputeSatoLayer(inputRgbImage)
    # Compute and store the local variance texture layer.
    featureLayerDict["LocalVarianceLayer"] = self.ComputeLocalVarianceLayer(inputRgbImage)
    # Compute and store the Hue color space layer.
    featureLayerDict["HueLayer"] = self.ComputeHueLayer(inputRgbImage)
    # Compute and store the Saturation color space layer.
    featureLayerDict["SaturationLayer"] = self.ComputeSaturationLayer(inputRgbImage)
    # Compute and store the Lightness color space layer.
    featureLayerDict["LightnessLayer"] = self.ComputeLightnessLayer(inputRgbImage)
    # Compute and store the Green-Red color space layer.
    featureLayerDict["AChannelLayer"] = self.ComputeAChannelLayer(inputRgbImage)
    # Compute and store the Blue-Yellow color space layer.
    featureLayerDict["BChannelLayer"] = self.ComputeBChannelLayer(inputRgbImage)

    if (isDigitalPathologyImage):
      # Compute and store the Eosin stain layer.
      featureLayerDict["EosinLayer"] = self.ComputeEosinLayer(inputRgbImage)
      # Compute and store the Hematoxylin stain separation layer.
      featureLayerDict["StainLayer"] = self.ComputeStainLayer(inputRgbImage)
      # Compute and store the Hematoxylin stain layer using color deconvolution.
      featureLayerDict["HematoxylinLayer"] = self.ComputeHematoxylinLayer(inputRgbImage)

    # Return the dictionary containing all extracted feature layers.
    return featureLayerDict

  def ExtractSpecificFeatureLayers(self, inputRgbImage, featureList):
    r'''
    Extract specific feature layers from the input RGB image based on a provided list of features.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.
      featureList (list): A list of feature names to extract.

    Feature names can include:
      - "R", "G", "B": Individual RGB channels.
      - "Hog": Histogram of Oriented Gradients.
      - "Clustering": K-Means clustering.
      - "Edge": Sobel edge detection.
      - "Texture": Local Binary Patterns.
      - "Stain": Hematoxylin stain separation.
      - "Hematoxylin": Hematoxylin stain layer.
      - "Gabor": Gabor filter texture.
      - "Canny": Canny edge detection.
      - "Entropy": Local entropy texture.
      - "DoG": Difference of Gaussians blob detection.
      - "MultiGabor": Multi-orientation Gabor texture.
      - "Eosin": Eosin stain layer.
      - "Laplacian": Laplacian edge and blob detection.
      - "Frangi": Frangi vesselness and tube-like structure.
      - "Sato": Sato tube-like structure.
      - "LocalVariance": Local variance texture.
      - "Hue": Hue color space.
      - "Saturation": Saturation color space.
      - "Lightness": Lightness color space.
      - "AChannel": Green-Red (A) color space.
      - "BChannel": Blue-Yellow (B) color space.

    Returns:
      dict: A dictionary containing the extracted feature layers.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Extract specific feature layers from the input RGB image based on a provided list of features.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.ExtractSpecificFeatureLayers(
      inputRgbImage=np.zeros((4, 4)),
      featureList=[1, 2, 3],
      )
      print(result)

    '''

    # Initialize an empty dictionary to store the extracted feature layers.
    featureLayerDict = {}
    # Define the mapping dictionary for feature names to their respective computation methods.
    featureMethodMap = {
      "Hog"          : self.ComputeHogLayer,
      "Clustering"   : self.ComputeClusteringLayer,
      "Edge"         : self.ComputeEdgeLayer,
      "Texture"      : self.ComputeTextureLayer,
      "Stain"        : self.ComputeStainLayer,
      "Hematoxylin"  : self.ComputeHematoxylinLayer,
      "Gabor"        : self.ComputeGaborLayer,
      "Canny"        : self.ComputeCannyLayer,
      "Entropy"      : self.ComputeEntropyLayer,
      "DoG"          : self.ComputeDoGLayer,
      "MultiGabor"   : self.ComputeMultiGaborLayer,
      "Eosin"        : self.ComputeEosinLayer,
      "Laplacian"    : self.ComputeLaplacianLayer,
      "Frangi"       : self.ComputeFrangiLayer,
      "Sato"         : self.ComputeSatoLayer,
      "LocalVariance": self.ComputeLocalVarianceLayer,
      "Hue"          : self.ComputeHueLayer,
      "Saturation"   : self.ComputeSaturationLayer,
      "Lightness"    : self.ComputeLightnessLayer,
      "AChannel"     : self.ComputeAChannelLayer,
      "BChannel"     : self.ComputeBChannelLayer
    }

    # Iterate through each requested feature name in the provided list.
    for featureName in featureList:
      # Check if the requested feature is the Red channel.
      if (featureName == "R"):
        # Extract the Red channel from the input RGB image.
        featureLayerDict["R"] = inputRgbImage[:, :, 0]
      # Check if the requested feature is the Green channel.
      elif (featureName == "G"):
        # Extract the Green channel from the input RGB image.
        featureLayerDict["G"] = inputRgbImage[:, :, 1]
      # Check if the requested feature is the Blue channel.
      elif (featureName == "B"):
        # Extract the Blue channel from the input RGB image.
        featureLayerDict["B"] = inputRgbImage[:, :, 2]
      # Check if the requested feature exists in the method mapping dictionary.
      elif (featureName in featureMethodMap):
        # Compute the feature layer using the mapped method.
        computedLayer = featureMethodMap[featureName](inputRgbImage)
        # Store the computed layer in the dictionary with the feature name as the key.
        featureLayerDict[featureName] = computedLayer
      else:
        # Raise a value error for unrecognized feature names.
        raise ValueError("Unrecognized feature name provided: " + featureName)

    # Return the dictionary containing the extracted specific feature layers.
    return featureLayerDict

  # Define the method to stack the original image and feature layers.
  def StackFeatureLayers(self, inputRgbImage, featureLayerDict):
    r'''
    Stack the original image and the extracted feature layers into a single multi-channel array.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.
      featureLayerDict (dict): A dictionary containing the extracted feature layers.

    Returns:
      numpy.ndarray: The final multi-channel stacked image array.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Stack the original image and the extracted feature layers into a single multi-channel array.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      result = instance.StackFeatureLayers(
      inputRgbImage=np.zeros((4, 4)),
      featureLayerDict={"key": "value"},
      )
      print(result)

    '''

    # Check if the input image is of unsigned integer type.
    if (inputRgbImage.dtype == np.uint8):
      # Convert the input image to float32 and normalize by dividing by 255.
      stackedImage = inputRgbImage.astype(np.float32) / 255.0
    else:
      # Assign the input image directly if it is already a float type.
      stackedImage = inputRgbImage
    # Iterate through each feature layer in the provided dictionary.
    for layerName in featureLayerDict:
      # Retrieve the current feature layer array.
      currentLayer = featureLayerDict[layerName]
      # Expand the dimensions of the layer to add a channel axis.
      expandedLayer = np.expand_dims(currentLayer, axis=-1)
      # Concatenate the expanded layer to the stacked image.
      stackedImage = np.concatenate((stackedImage, expandedLayer), axis=-1)
    # Return the final multi-channel stacked image array.
    return stackedImage

  # Define the method to plot the original image and all feature layers in a grid.
  def PlotFeatureLayers(
    self,
    inputRgbImage,
    featureLayerDict,
    gridColumns=3,
  ):
    r'''
    Plot the original image and all feature layers in a grid layout.

    Parameters:
      inputRgbImage (numpy.ndarray): The input RGB image array.
      featureLayerDict (dict): A dictionary containing the extracted feature layers.
      gridColumns (int): The number of columns in the grid layout for plotting.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Plot the original image and all feature layers in a grid layout.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      instance.PlotFeatureLayers(
      inputRgbImage=np.zeros((4, 4)),
      featureLayerDict={"key": "value"},
      )

    '''

    # Close all existing figure windows to prevent multiple figures from showing.
    # plt.close("all").
    # Calculate the total number of subplots required.
    totalLayers = len(featureLayerDict) + 1
    # Calculate the number of rows for the grid layout using ceiling division.
    gridRows = math.ceil(totalLayers / gridColumns)
    # Create a matplotlib figure with the calculated grid dimensions.
    figureAxisArray = plt.subplots(gridRows, gridColumns, figsize=(4 * gridColumns, 4 * gridRows))
    # Extract the array of axes for plotting the images.
    axisArray = figureAxisArray[1]
    # Flatten the array of axes into a one-dimensional list for easier iteration.
    flatAxisList = axisArray.flatten()
    # Iterate through the flattened axis list to turn off unused subplots.
    for axisIndex in range(len(flatAxisList)):
      # Check if the current index exceeds the total number of layers to plot.
      if (axisIndex >= totalLayers):
        # Turn off the axis lines for the unused subplot.
        flatAxisList[axisIndex].axis("off")
    # Display the original RGB image on the first subplot.
    flatAxisList[0].imshow(inputRgbImage)
    # Set the title of the first subplot to indicate the original image.
    flatAxisList[0].set_title("Original RGB")
    # Turn off the axis lines for the first subplot.
    flatAxisList[0].axis("off")
    # Initialize the subplot index counter for the feature layers.
    layerIndex = 1
    # Iterate through each feature layer in the provided dictionary.
    for layerName in featureLayerDict:
      # Retrieve the current feature layer array for plotting.
      currentLayer = featureLayerDict[layerName]
      # Display the current feature layer on the corresponding subplot.
      flatAxisList[layerIndex].imshow(currentLayer, cmap="gray")
      # Set the title of the subplot to the name of the feature layer.
      flatAxisList[layerIndex].set_title(layerName)
      # Turn off the axis lines for the current subplot.
      flatAxisList[layerIndex].axis("off")
      # Increment the subplot index counter for the next iteration.
      layerIndex = layerIndex + 1
    # Add gap between rows.
    plt.subplots_adjust(hspace=0.4)
    # Adjust the layout to prevent overlapping of subplot elements.
    plt.tight_layout()
    # Render the final figure on the screen.
    plt.show()

  # Define the method to save the multi-channel image array to disk.
  def SaveMultiChannelImage(self, imageArray, outputFilePath):
    r'''
    Save the multi-channel image array to disk as a TIFF file.

    Parameters:
      imageArray (numpy.ndarray): The multi-channel image array to save.
      outputFilePath (str): The file path to save the TIFF image.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Save the multi-channel image array to disk as a TIFF file.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      instance.SaveMultiChannelImage(
      imageArray=np.zeros((4, 4)),
      outputFilePath="path/to/input",
      )

    '''

    import tifffile

    # Check if the image array has more than four channels.
    if (imageArray.shape[-1] > 4):
      # Transpose the array to put channels first for TIFF compatibility.
      transposedArray = np.transpose(imageArray, (2, 0, 1))
      # Save the transposed array as a multi-channel TIFF file.
      tifffile.imwrite(outputFilePath, transposedArray)
      # Execute the alternative saving method for standard channel counts.
    else:
      # Save the image array directly as a TIFF file.
      tifffile.imwrite(outputFilePath, imageArray)
    # Print a confirmation message to the standard output.
    print("The multi-channel image has been successfully saved to:", outputFilePath)

  # Define the method to visualize and save the first three channels as an RGB image.
  def SaveVisualizationImage(self, imageArray, visualizationPath):
    r'''
    Visualize and save the first three channels of the image array as an RGB image.

    Parameters:
      imageArray (numpy.ndarray): The multi-channel image array.
      visualizationPath (str): The file path to save the visualization image.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesHelper import MultiChannelFeatureExtractor

      # Visualize and save the first three channels of the image array as an RGB image.
      instance = MultiChannelFeatureExtractor(featureConfig={"key": "value"})

      instance.SaveVisualizationImage(
      imageArray=np.zeros((4, 4)),
      visualizationPath="path/to/input",
      )

    '''

    # Extract the first three channels to form an RGB image.
    rgbImage = imageArray[:, :, :3]
    # Display the extracted RGB image using matplotlib.
    plt.imshow((rgbImage * 255).astype(np.uint8))
    # Set the title for the visualization plot.
    plt.title("First Three Channels Visualization")
    # Turn off the axis lines for a cleaner image.
    plt.axis("off")
    # Save the current figure to the specified visualization path.
    plt.savefig(visualizationPath, bbox_inches="tight", pad_inches=0)
    # Close the current figure to free up memory and prevent duplicate windows.
    plt.close()
    # Print a confirmation message for the visualization save.
    print("The visualization image has been successfully saved to:", visualizationPath)


def ExploreImageMetadata(imagePath: str) -> dict:
  r'''
  Explores and extracts comprehensive metadata and properties from an image file.

  Parameters:
    imagePath (str): The file path to the image to be explored.

  Returns:
    dict: A dictionary containing the image metadata and properties.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ExploreImageMetadata

    # Explores and extracts comprehensive metadata and properties from an image file.
    result = ExploreImageMetadata(imagePath="path/to/input")
    print(result)

  '''

  from pathlib import Path

  # Convert the input path to a Path object.
  filePath = Path(imagePath)
  # Initialize a dictionary to store the image properties.
  imageProperties = {}

  # Store the absolute file path.
  imageProperties["FilePath"] = str(filePath.resolve())
  # Store the file name.
  imageProperties["FileName"] = filePath.name
  # Store the file extension.
  imageProperties["FileExtension"] = filePath.suffix

  # Get the file size in bytes.
  fileSizeBytes = filePath.stat().st_size
  # Store the file size in bytes.
  imageProperties["FileSizeBytes"] = fileSizeBytes
  # Store the file size in kilobytes.
  imageProperties["FileSizeKB"] = round(fileSizeBytes / 1024, 2)
  # Store the file size in megabytes.
  imageProperties["FileSizeMB"] = round(fileSizeBytes / (1024 * 1024), 2)

  # Open the image using the PIL library.
  with Image.open(filePath) as img:
    # Store the image format.
    imageProperties["ImageFormat"] = img.format
    # Store the image mode.
    imageProperties["ImageMode"] = img.mode
    # Store the image width.
    imageProperties["Width"] = img.width
    # Store the image height.
    imageProperties["Height"] = img.height
    # Store the image size as a tuple.
    imageProperties["Size"] = img.size

    # Convert the image to a numpy array for data analysis.
    imageData = np.array(img)
    # Store the numpy data type.
    imageProperties["DataType"] = str(imageData.dtype)
    # Store the number of dimensions.
    imageProperties["Dimensions"] = imageData.ndim
    # Store the shape of the array.
    imageProperties["Shape"] = imageData.shape

    # Store the minimum pixel value.
    imageProperties["MinPixelValue"] = int(np.min(imageData))
    # Store the maximum pixel value.
    imageProperties["MaxPixelValue"] = int(np.max(imageData))
    # Store the mean pixel value.
    imageProperties["MeanPixelValue"] = float(np.mean(imageData))

    # Check if EXIF data exists in the image info.
    if (img.info.get("exif") is not None):
      # Store the presence of EXIF data.
      imageProperties["HasExifData"] = True
    else:
      # Store the absence of EXIF data.
      imageProperties["HasExifData"] = False

  # Calculate the total number of pixels in the image.
  imageProperties["TotalPixels"] = imageProperties["Width"] * imageProperties["Height"]
  # Calculate the aspect ratio of the image.
  imageProperties["AspectRatio"] = round(imageProperties["Width"] / imageProperties["Height"], 4)

  try:
    import pyvips
    # Load the image using pyvips to extract deep metadata.
    vipsImage = pyvips.Image.new_from_file(str(filePath), access="sequential")
    # Store the number of bands or channels.
    imageProperties["NumberOfBands"] = vipsImage.bands
    # Store the pyvips band format (e.g., uchar, ushort).
    imageProperties["VipsBandFormat"] = vipsImage.format
    # Store the pyvips coding type (e.g., none, jpeg).
    imageProperties["VipsCoding"] = vipsImage.coding
    # Store the pyvips color interpretation (e.g., srgb, b-w).
    imageProperties["VipsInterpretation"] = vipsImage.interpretation
    # Store the horizontal resolution in pixels per millimeter.
    imageProperties["VipsXResolution"] = vipsImage.xres
    # Store the vertical resolution in pixels per millimeter.
    imageProperties["VipsYResolution"] = vipsImage.yres
    # Check if the image has an alpha channel.
    imageProperties["HasAlphaChannel"] = vipsImage.hasalpha()
    # Check if the image has an ICC profile.
    imageProperties["HasIccProfile"] = vipsImage.get_typeof("icc-profile-data") != 0

    # Check if the image has multiple pages (e.g., pyramidal TIFF).
    if (vipsImage.get_typeof("n-pages") != 0):
      # Store the total number of pages.
      imageProperties["VipsNumberOfPages"] = vipsImage.get("n-pages")
    else:
      # Store a default value for single-page images.
      imageProperties["VipsNumberOfPages"] = 1

    # Check if the image has a specific page height defined.
    if (vipsImage.get_typeof("page-height") != 0):
      # Store the page height for multi-page images.
      imageProperties["VipsPageHeight"] = vipsImage.get("page-height")
    else:
      # Store the full image height if no page height is defined.
      imageProperties["VipsPageHeight"] = imageProperties["Height"]
  except ImportError:
    fprint("`pyvips` library is not installed. Skipping deep metadata extraction.")

  # Print the exploration results header.
  fprint(f"Exploration results for {filePath.name}:")
  # Iterate through the properties to print them.
  for key, value in imageProperties.items():
    # Print each property key and value.
    fprint(f"  {key}: {value}")

  # Return the collected properties' dictionary.
  return imageProperties


def ComputeImageStatistics(img):
  r'''
  Compute basic descriptive statistics of an image's pixel intensities.

  Parameters:
    img (numpy.ndarray or compatible): Input image (any number of channels).

  Returns:
    dict: Dictionary with "min", "max", "mean", "std", "median" computed over all pixels.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import ComputeImageStatistics

    # Compute basic descriptive statistics of an image's pixel intensities.
    result = ComputeImageStatistics(img=np.zeros((4, 4)))
    print(result)

  '''

  # Convert the input into a float NumPy array once.
  imgArray = np.asarray(img, dtype=np.float64)
  # Compute the requested descriptive statistics in one pass.
  return {
    "min"   : float(np.min(imgArray)),
    "max"   : float(np.max(imgArray)),
    "mean"  : float(np.mean(imgArray)),
    "std"   : float(np.std(imgArray)),
    "median": float(np.median(imgArray)),
  }


def PadToSquare(img, padValue=0, returnOffsets=False):
  r'''
  Pad an image symmetrically (centered) so its height and width become equal.

  Parameters:
    img (numpy.ndarray or compatible): Input image (H x W or H x W x C).
    padValue (int or float, Optional): Value used for the padding pixels. Default is 0.
    returnOffsets (bool, Optional): When True also return the (top, left) padding offsets. Default is False.

  Returns:
    numpy.ndarray: The padded square image.
    tuple: (paddedImage, (topPad, leftPad)) when returnOffsets is True.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import PadToSquare

    # Pad an image symmetrically (centered) so its height and width become equal.
    result = PadToSquare(img=np.zeros((4, 4)))
    print(result)

  '''

  # Convert the input into a NumPy array.
  imgArray = np.asarray(img)
  # Read the spatial dimensions (works for both 2-D and 3-D arrays).
  height, width = imgArray.shape[0], imgArray.shape[1]
  # The target side is the longer edge.
  target = max(height, width)
  # Split the total vertical padding evenly (extra pixel goes to the bottom).
  padVertical = target - height
  padHorizontal = target - width
  topPad = padVertical // 2
  bottomPad = padVertical - topPad
  leftPad = padHorizontal // 2
  rightPad = padHorizontal - leftPad
  # Build the per-axis padding specification for numpy.pad.
  padSpec = [(topPad, bottomPad), (leftPad, rightPad)]
  if (imgArray.ndim == 3):
    # Channels are not padded.
    padSpec.append((0, 0))
  # Apply constant-value padding.
  padded = np.pad(imgArray, padSpec, mode="constant", constant_values=padValue)
  if (returnOffsets):
    return padded, (topPad, leftPad)
  return padded


def EnsureGrayscale(img):
  r'''
  Return the grayscale version of an image, converting only when needed.

  Parameters:
    img (numpy.ndarray or compatible): Input image.

  Returns:
    numpy.ndarray: A 2-D (single channel) uint8 image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import EnsureGrayscale

    # Return the grayscale version of an image, converting only when needed.
    result = EnsureGrayscale(img=np.zeros((4, 4)))
    print(result)

  '''

  # Convert the input into a NumPy array.
  imgArray = np.asarray(img)
  # Already single-channel: return an uint8 copy.
  if (imgArray.ndim == 2):
    return imgArray.astype(np.uint8)
  # Drop an alpha channel if present, then convert BGR to grayscale.
  if (imgArray.shape[2] == 4):
    imgArray = cv2.cvtColor(imgArray.astype(np.uint8), cv2.COLOR_BGRA2BGR)
  # Convert the remaining 3-channel image to grayscale.
  return cv2.cvtColor(imgArray.astype(np.uint8), cv2.COLOR_BGR2GRAY)


def ResizeKeepAspectRatio(img, targetSize, interpolation=None, padColor=(0, 0, 0)):
  r'''
  Resize an image so it fits inside a target size while keeping its aspect ratio.

  The longest side is scaled to fit; the remaining dimension is padded with a
  uniform color so the output is exactly ``targetSize``.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image.
    targetSize (tuple): Requested (width, height) of the output.
    interpolation (int, Optional): PIL resampling filter; defaults to LANCZOS for downscale, BICUBIC otherwise.
    padColor (tuple, Optional): RGB padding color used to fill the canvas. Default is (0, 0, 0).

  Returns:
    PIL.Image.Image: Resized and padded image of exactly ``targetSize``.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ResizeKeepAspectRatio
    ResizeKeepAspectRatio(Image.new("RGB", (100, 50)), (64, 64))

  '''

  # Import the resampling constants lazily for PIL compatibility.
  from PIL import Image as _Image

  # Accept both PIL images and numpy arrays transparently.
  isNumpy = isinstance(img, np.ndarray)
  image = _Image.fromarray(img) if isNumpy else img
  # Compute the scale that fits inside the target box.
  targetW, targetH = targetSize
  scale = min(targetW / image.width, targetH / image.height)
  newW, newH = max(1, round(image.width * scale)), max(1, round(image.height * scale))
  # Pick a sensible default resampling filter based on the direction.
  if (interpolation is None):
    interpolation = _Image.LANCZOS if (newW < image.width or newH < image.height) else _Image.BICUBIC
  # Resize the image itself.
  resized = image.resize((newW, newH), interpolation)
  # Center it on a padded canvas of the exact target size.
  canvas = _Image.new("RGB", (targetW, targetH), tuple(padColor))
  canvas.paste(resized, ((targetW - newW) // 2, (targetH - newH) // 2))
  # Return a numpy array when the input was one.
  if (isNumpy):
    return np.array(canvas)
  return canvas


def CorrectIllumination(img, kernelSize=127):
  r'''
  Correct uneven illumination (shading) in an image using flat-field division.

  A large Gaussian blur of the grayscale image estimates the background
  illumination field; dividing by it flattens the shading, and the result is
  rescaled to the full [0, 255] range. Works on any grayscale or color image
  from any domain (microscopy, documents, photography).

  Parameters:
    img (numpy.ndarray or PIL.Image.Image): Input image (uint8 recommended; float inputs are clipped).
    kernelSize (int, Optional): Gaussian kernel size (odd, >= 3) for the background estimate. Default is 127.

  Returns:
    numpy.ndarray: Illumination-corrected uint8 image with the original channel count.

  Raises:
    ValueError: If the kernel size is not an odd integer >= 3.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CorrectIllumination
    corrected = CorrectIllumination(imageWithShading, kernelSize=63)

  '''

  # Kernel size must be odd so the Gaussian is symmetric.
  kernelSize = int(kernelSize)
  if (kernelSize < 3 or kernelSize % 2 == 0):
    raise ValueError(f"kernelSize must be an odd integer >= 3, got {kernelSize}")
  # Convert PIL inputs to a numpy array first.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Store the input channel layout for the output.
  isColor = (arr.ndim == 3)
  # Convert to grayscale for illumination estimation.
  if (isColor):
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
  else:
    gray = arr.astype(np.uint8)
  # Estimate the background illumination field with a large Gaussian blur.
  illuminationMap = cv2.GaussianBlur(gray, (kernelSize, kernelSize), 0)
  # Guard against division by zero in dark areas.
  illuminationMap = np.maximum(illuminationMap.astype(np.float32), 1e-6)
  # Expand the 2D illumination map to match the color image shape.
  if (isColor):
    illuminationMap = np.stack([illuminationMap] * arr.shape[2], axis=-1)
  # Divide the image by its illumination field to flatten the shading.
  corrected = arr.astype(np.float32) / illuminationMap
  # Rescale the result to the full [0, 255] range.
  corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
  # Return as uint8 with the original channel count.
  return corrected.astype(np.uint8)


def CorrectIlluminationFolder(inputDir, outputDir, kernelSize=127,
                              extensions=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
  r'''
  Apply illumination correction to every image under a directory tree.

  Walks the input directory recursively and writes a corrected copy of every
  image to the output directory, preserving the relative folder structure.

  Parameters:
    inputDir (str): Root directory containing the input images.
    outputDir (str): Destination directory for the corrected images.
    kernelSize (int, Optional): Gaussian kernel size for the background estimate. Default is 127.
    extensions (tuple, Optional): Lowercase file extensions to process. Default covers PNG/JPG/JPEG/TIFF/BMP.

  Returns:
    list: Paths of the images written to the output directory.

  Raises:
    FileNotFoundError: If the input directory does not exist.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CorrectIlluminationFolder
    written = CorrectIlluminationFolder("raw/", "corrected/", kernelSize=63)

  '''

  if (not os.path.isdir(inputDir)):
    raise FileNotFoundError(f"Input directory not found: {inputDir}")
  # Collect the results so callers can post-process the written files.
  writtenPaths = []
  # Walk the tree and correct every image found.
  for rootDir, _, fileNames in os.walk(inputDir):
    for fileName in fileNames:
      if (not fileName.lower().endswith(tuple(extensions))):
        continue
      inputPath = os.path.join(rootDir, fileName)
      image = cv2.imread(inputPath, cv2.IMREAD_UNCHANGED)
      # Skip unreadable files instead of aborting the whole run.
      if (image is None):
        fprint(f"Warning: could not read image, skipping: {inputPath}")
        continue
      # OpenCV loads color as BGR; convert to RGB for the helper.
      if (image.ndim == 3):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
      corrected = CorrectIllumination(image, kernelSize=kernelSize)
      # Preserve the relative directory structure in the output.
      relativePath = os.path.relpath(inputPath, inputDir)
      outputPath = os.path.join(outputDir, relativePath)
      SaveImageSafe(corrected, outputPath)
      writtenPaths.append(outputPath)
  return writtenPaths


def RescaleToMpp(img, originalMpp, targetMpp, interpolation=None):
  r'''
  Rescale an image so its physical resolution matches a target microns-per-pixel (MPP).

  The scale factor is ``originalMpp / targetMpp``: a higher target MPP (coarser
  physical resolution) downscales the image. Accepts PIL images and numpy
  arrays and returns the same type it was given. Useful for making images from
  scanners with different physical pixel sizes comparable.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image.
    originalMpp (float): Physical size of one input pixel in microns.
    targetMpp (float): Desired physical size of one output pixel in microns.
    interpolation (int, Optional): PIL resampling filter; defaults to LANCZOS when
      downscaling and BICUBIC when upscaling.

  Returns:
    PIL.Image.Image or numpy.ndarray: Rescaled image (same type as the input).

  Raises:
    ValueError: If either MPP value is not positive.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import RescaleToMpp
    rescaled = RescaleToMpp(slideTile, originalMpp=0.25, targetMpp=0.5)

  '''

  # MPP values must be positive to define a scale.
  if (originalMpp <= 0 or targetMpp <= 0):
    raise ValueError(f"originalMpp and targetMpp must be positive, got {originalMpp} and {targetMpp}")
  # Compute the scale factor from the physical resolutions.
  scaleFactor = originalMpp / targetMpp
  # Import the resampling constants lazily for PIL compatibility.
  from PIL import Image as _Image
  # Accept both PIL images and numpy arrays transparently.
  isNumpy = isinstance(img, np.ndarray)
  image = _Image.fromarray(img) if isNumpy else img
  # Compute the new pixel dimensions.
  newW = max(1, round(image.width * scaleFactor))
  newH = max(1, round(image.height * scaleFactor))
  # Pick a sensible default resampling filter based on the direction.
  if (interpolation is None):
    interpolation = _Image.LANCZOS if (newW < image.width or newH < image.height) else _Image.BICUBIC
  # Resize to the target physical resolution.
  resized = image.resize((newW, newH), interpolation)
  # Return a numpy array when the input was one.
  if (isNumpy):
    return np.array(resized)
  return resized


def RescaleToMppFolder(inputDir, outputDir, originalMpp, targetMpp,
                       extensions=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
  r'''
  Rescale every image under a directory tree to a common microns-per-pixel (MPP).

  Walks the input directory recursively and writes a rescaled copy of every
  image to the output directory, preserving the relative folder structure.

  Parameters:
    inputDir (str): Root directory containing the input images.
    outputDir (str): Destination directory for the rescaled images.
    originalMpp (float): Physical size of one input pixel in microns.
    targetMpp (float): Desired physical size of one output pixel in microns.
    extensions (tuple, Optional): Lowercase file extensions to process. Default covers PNG/JPG/JPEG/TIFF/BMP.

  Returns:
    list: Paths of the images written to the output directory.

  Raises:
    FileNotFoundError: If the input directory does not exist.
    ValueError: If either MPP value is not positive.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import RescaleToMppFolder
    written = RescaleToMppFolder("mixed-mpp/", "standardized/", 0.25, 0.5)

  '''

  if (not os.path.isdir(inputDir)):
    raise FileNotFoundError(f"Input directory not found: {inputDir}")
  # Collect the results so callers can post-process the written files.
  writtenPaths = []
  # Walk the tree and rescale every image found.
  for rootDir, _, fileNames in os.walk(inputDir):
    for fileName in fileNames:
      if (not fileName.lower().endswith(tuple(extensions))):
        continue
      inputPath = os.path.join(rootDir, fileName)
      # Open lazily so huge images are not fully decoded per iteration.
      with Image.open(inputPath) as imageObj:
        rescaled = RescaleToMpp(imageObj, originalMpp=originalMpp, targetMpp=targetMpp)
        # Preserve the relative directory structure in the output.
        relativePath = os.path.relpath(inputPath, inputDir)
        outputPath = os.path.join(outputDir, relativePath)
        SaveImageSafe(rescaled, outputPath)
        writtenPaths.append(outputPath)
  return writtenPaths


def GetTissueMask(img, threshold=220):
  r'''
  Build a boolean tissue mask from an image by intensity thresholding.

  Pixels darker than the threshold (averaged over channels for color images)
  are marked as tissue (True). The default threshold of 220 marks bright
  background (white glass or scanner padding) as non-tissue, matching common
  histopathology practice, but the function applies to any image domain with
  bright backgrounds.

  Parameters:
    img (numpy.ndarray or PIL.Image.Image): Input image (grayscale or color).
    threshold (int, Optional): Intensity threshold in [0, 255]; pixels strictly below it count as tissue. Default is 220.

  Returns:
    numpy.ndarray: Boolean mask with the image's height and width (True = tissue).

  Raises:
    ValueError: If the threshold is outside [0, 255].

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import GetTissueMask
    mask = GetTissueMask(histologyTile, threshold=220)

  '''

  # The threshold must be a valid intensity value.
  if (not 0 <= threshold <= 255):
    raise ValueError(f"threshold must be in [0, 255], got {threshold}")
  # Convert PIL inputs to a numpy array first.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Collapse color images to a single intensity channel.
  if (arr.ndim == 3):
    arr = arr.astype(np.float32).mean(axis=-1)
  # Guard against out-of-range float images (e.g. [0, 1] normalized inputs).
  if (arr.dtype == np.float32 or arr.dtype == np.float64):
    if (arr.max() <= 1.0):
      arr = arr * 255.0
  # Mark pixels darker than the threshold as tissue.
  return arr < threshold


def IsTissueTile(img, minTissueRatio=0.2, threshold=220):
  r'''
  Decide whether an image tile contains enough foreground (tissue) to keep.

  Combines :func:`GetTissueMask` with a ratio test, returning True when the
  fraction of tissue pixels is at least ``minTissueRatio``. Generalizes the
  background-tile filtering step of tile-extraction pipelines to any domain
  with bright backgrounds.

  Parameters:
    img (numpy.ndarray or PIL.Image.Image): Input tile (grayscale or color).
    minTissueRatio (float, Optional): Minimum fraction of tissue pixels to keep the tile, in [0, 1]. Default is 0.2.
    threshold (int, Optional): Intensity threshold used by the tissue mask. Default is 220.

  Returns:
    bool: True if the tile meets the minimum tissue ratio.

  Raises:
    ValueError: If ``minTissueRatio`` is outside [0, 1].

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import IsTissueTile
    keep = IsTissueTile(tile, minTissueRatio=0.15)

  '''

  # The ratio must be a valid fraction.
  if (not 0.0 <= minTissueRatio <= 1.0):
    raise ValueError(f"minTissueRatio must be in [0, 1], got {minTissueRatio}")
  # Reuse the shared mask logic so both functions always agree.
  mask = GetTissueMask(img, threshold=threshold)
  # Compare the tissue fraction against the requested minimum.
  return float(mask.sum()) / float(mask.size) >= minTissueRatio


def CalculateFractalDimension(mask, minBoxSize=2, maxBoxCount=64):
  r'''
  Estimate the fractal (box-counting) dimension of a binary mask.

  The mask is covered with grids of boxes of decreasing size and the number of
  boxes touching a foreground pixel is counted; the dimension is the slope of
  ``log(count)`` versus ``log(1 / boxSize)``. Values near 1 describe line-like
  structures and values near 2 describe area-filling structures, so the measure
  quantifies boundary complexity for any binary mask (nuclei, vessels, texture
  segmentations).

  Parameters:
    mask (numpy.ndarray or PIL.Image.Image): Binary mask; nonzero pixels are foreground.
    minBoxSize (int, Optional): Smallest box size (pixels) used in the fit. Default is 2.
    maxBoxCount (int, Optional): Largest number of boxes per axis considered. Default is 64.

  Returns:
    float: Estimated fractal dimension (typically between 0 and 2 for 2D masks).

  Raises:
    ValueError: If the mask is empty or smaller than ``minBoxSize``.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CalculateFractalDimension
    dimension = CalculateFractalDimension(nucleiMask)

  '''

  # Convert PIL inputs to a numpy array first.
  arr = np.array(mask) if (not isinstance(mask, np.ndarray)) else mask
  # Binarize to a boolean foreground array.
  binary = (arr > 0) if (arr.dtype != bool) else arr
  # An empty mask has no dimension to measure.
  if (not binary.any()):
    raise ValueError("Cannot compute the fractal dimension of an empty mask")
  # The image must be at least as large as the smallest box.
  if (min(binary.shape) < minBoxSize):
    raise ValueError(f"Mask is smaller than minBoxSize={minBoxSize}")
  # Build the box-size ladder: sizes double while covering the image.
  maxSize = max(2, min(binary.shape) // 2)
  maxSize = min(maxSize, max(minBoxSize, maxBoxCount))
  boxSizes = []
  size = minBoxSize
  while (size <= maxSize):
    boxSizes.append(size)
    size *= 2
  # Require at least three scales for a meaningful slope fit.
  if (len(boxSizes) < 3):
    raise ValueError("Mask too small to fit the box-counting slope (need >= 3 box sizes)")
  # Count the boxes that contain at least one foreground pixel per size.
  counts = []
  for boxSize in boxSizes:
    # Trim the mask so height and width are exact multiples of the box size.
    trimmed = binary[:binary.shape[0] // boxSize * boxSize, :binary.shape[1] // boxSize * boxSize]
    # Reshape into a grid of boxes and mark boxes with any foreground pixel.
    boxes = trimmed.reshape(
      trimmed.shape[0] // boxSize, boxSize,
      trimmed.shape[1] // boxSize, boxSize
    ).any(axis=(1, 3))
    counts.append(int(boxes.sum()))
  # Fit log(count) against log(1/size); the slope is the dimension.
  logSizes = np.log(1.0 / np.array(boxSizes, dtype=np.float64))
  logCounts = np.log(np.maximum(np.array(counts, dtype=np.float64), 1.0))
  # A single distinct count across scales means a flat line; dimension 0.
  if (np.unique(logCounts).size < 2):
    return 0.0
  # Ordinary least squares slope.
  slope = np.polyfit(logSizes, logCounts, 1)[0]
  return float(slope)


def CalculatePairwiseDistances(points):
  r'''
  Compute the full pairwise Euclidean distance matrix for a set of points.

  Given an ``(N, d)`` array of 2D/3D/... points (nucleus centroids, landmark
  coordinates, embedding vectors), returns the symmetric ``(N, N)`` matrix of
  Euclidean distances with a zero diagonal. This is the general building block
  for spatial-relationship and neighborhood analyses in any domain.

  Parameters:
    points (numpy.ndarray or list): Array of shape (N, d) (or a list of coordinate pairs).

  Returns:
    numpy.ndarray: Symmetric (N, N) float distance matrix.

  Raises:
    ValueError: If fewer than one point is supplied.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CalculatePairwiseDistances
    distances = CalculatePairwiseDistances(nucleusCentroids)

  '''

  # Convert list inputs to a numpy array.
  arr = np.asarray(points, dtype=np.float64)
  # Validate the expected (N, d) layout.
  if (arr.ndim != 2 or arr.shape[0] < 1):
    raise ValueError(f"points must be an (N, d) array with N >= 1, got shape {arr.shape}")
  # Compute the differences along all dimensions at once.
  differences = arr[:, None, :] - arr[None, :, :]
  # Reduce the squared differences to Euclidean distances.
  return np.sqrt((differences ** 2).sum(axis=-1))


def ConvertColorSpace(img, conversion):
  r'''
  Convert an image between color spaces using OpenCV conversion codes.

  Parameters:
    img (numpy.ndarray or PIL.Image.Image): Input image.
    conversion (str): Conversion name, one of "BGR2RGB", "RGB2BGR", "BGR2GRAY", "GRAY2BGR", "BGR2HSV", "HSV2BGR", "BGR2LAB", "LAB2BGR", "BGR2YUV", "YUV2BGR", "BGR2XYZ", "XYZ2BGR", "BGR2LUV", "LUV2BGR", "BGR2YCrCb", "YCrCb2BGR".

  Returns:
    numpy.ndarray: Converted image as a numpy array.

  Raises:
    ValueError: If the conversion name is unknown.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ConvertColorSpace
    ConvertColorSpace(rgbImage, "RGB2BGR")

  '''

  # Map friendly names onto OpenCV conversion codes.
  codes = {
    "BGR2RGB"  : cv2.COLOR_BGR2RGB,
    "RGB2BGR"  : cv2.COLOR_RGB2BGR,
    "BGR2GRAY" : cv2.COLOR_BGR2GRAY,
    "GRAY2BGR" : cv2.COLOR_GRAY2BGR,
    "BGR2HSV"  : cv2.COLOR_BGR2HSV,
    "HSV2BGR"  : cv2.COLOR_HSV2BGR,
    "BGR2LAB"  : cv2.COLOR_BGR2LAB,
    "LAB2BGR"  : cv2.COLOR_LAB2BGR,
    "BGR2YUV"  : cv2.COLOR_BGR2YUV,
    "YUV2BGR"  : cv2.COLOR_YUV2BGR,
    "BGR2XYZ"  : cv2.COLOR_BGR2XYZ,
    "XYZ2BGR"  : cv2.COLOR_XYZ2BGR,
    "BGR2LUV"  : cv2.COLOR_BGR2LUV,
    "LUV2BGR"  : cv2.COLOR_LUV2BGR,
    "BGR2YCrCb": cv2.COLOR_BGR2YCrCb,
    "YCrCb2BGR": cv2.COLOR_YCrCb2BGR,
  }
  if (conversion not in codes):
    raise ValueError(f"Unknown color conversion: {conversion}")
  # Convert PIL inputs to a numpy array first.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Apply the OpenCV conversion.
  return cv2.cvtColor(arr, codes[conversion])


def SaveImageSafe(img, path, createDirs=True, quality=95):
  r'''
  Save an image to disk, creating parent directories and converting numpy inputs to PIL automatically.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Image to save.
    path (str): Destination file path; the extension selects the format.
    createDirs (bool, Optional): Whether to create missing parent directories. Default is True.
    quality (int, Optional): JPEG quality (1-100) when applicable. Default is 95.

  Returns:
    str: The path the image was written to.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import SaveImageSafe
    SaveImageSafe(arrayImage, "outputs/frames/frame-001.png")

  '''

  from PIL import Image as _Image

  # Create the destination directory when requested.
  if (createDirs):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
  # Convert numpy arrays to PIL images (guessing RGB for 3 channels).
  image = _Image.fromarray(img) if (isinstance(img, np.ndarray)) else img
  # Save with format-appropriate options.
  image.save(path, quality=quality)
  # Return the written path for chaining.
  return path


def InvertColors(img):
  r'''
  Return the photographic negative of an image (255 - value for every channel).

  Parameters:
    img (numpy.ndarray or PIL.Image.Image): Input image.

  Returns:
    numpy.ndarray: Inverted image as a numpy array of the same shape and dtype.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import InvertColors
    InvertColors(np.full((8, 8), 200, dtype=np.uint8))  # -> all 55

  '''

  # Convert PIL inputs to numpy once.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Invert using lookup arithmetic that preserves the input dtype.
  if (arr.dtype == np.uint8):
    return cv2.bitwise_not(arr)
  return 255 - arr


def ApplyBinaryThreshold(img, threshold=127, maxValue=255, method="binary"):
  r'''
  Apply a binary threshold to a grayscale image.

  Parameters:
    img (numpy.ndarray or PIL.Image.Image): Input image (converted to grayscale if needed).
    threshold (int, Optional): Threshold value (0-255). Default is 127.
    maxValue (int, Optional): Value assigned to pixels above (or below) the threshold. Default is 255.
    method (str, Optional): One of "binary" (dst = max where src > threshold), "binaryInv", "trunc", "tozero", "tozeroInv". Default is "binary".

  Returns:
    numpy.ndarray: Thresholded image.

  Raises:
    ValueError: If the method name is unknown.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ApplyBinaryThreshold
    ApplyBinaryThreshold(grayImage, threshold=100)

  '''

  # Map friendly method names onto OpenCV threshold types.
  types = {
    "binary"   : cv2.THRESH_BINARY,
    "binaryInv": cv2.THRESH_BINARY_INV,
    "trunc"    : cv2.THRESH_TRUNC,
    "tozero"   : cv2.THRESH_TOZERO,
    "tozeroInv": cv2.THRESH_TOZERO_INV,
  }
  if (method not in types):
    raise ValueError(f"Unknown threshold method: {method}")
  # Convert PIL inputs to a numpy array first.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Reduce to a single channel when needed.
  if (arr.ndim == 3):
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
  # Apply the threshold.
  _, result = cv2.threshold(arr, threshold, maxValue, types[method])
  return result


def CreateImageGrid(images, cols=3, cellSize=(128, 128), padPixels=4, background=(255, 255, 255)):
  r'''
  Arrange a sequence of images into a uniform grid on a single canvas.

  Parameters:
    images (sequence): Iterable of PIL images or numpy arrays (converted via :func:`ResizeKeepAspectRatio` to fit cells).
    cols (int, Optional): Number of grid columns. Default is 3.
    cellSize (tuple, Optional): (width, height) of every grid cell. Default is (128, 128).
    padPixels (int, Optional): Padding inside each cell. Default is 4.
    background (tuple, Optional): RGB background color of the canvas. Default is (255, 255, 255).

  Returns:
    PIL.Image.Image: The composed grid image.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CreateImageGrid
    CreateImageGrid(images, cols=4)

  '''

  from PIL import Image as _Image

  # Materialize the sequence once so len is available.
  images = list(images)
  if (not images):
    raise ValueError("At least one image is required.")
  # Compute the grid geometry.
  cols = max(1, int(cols))
  rows = (len(images) + cols - 1) // cols
  innerW = max(1, cellSize[0] - 2 * padPixels)
  innerH = max(1, cellSize[1] - 2 * padPixels)
  # Create the white background canvas.
  grid = _Image.new("RGB", (cols * cellSize[0], rows * cellSize[1]), tuple(background))
  # Paste every image, resized to fit its cell.
  for index, image in enumerate(images):
    cell = ResizeKeepAspectRatio(image, (innerW, innerH))
    if (isinstance(cell, np.ndarray)):
      cell = _Image.fromarray(cell)
    row, col = divmod(index, cols)
    grid.paste(cell, (col * cellSize[0] + padPixels, row * cellSize[1] + padPixels))
  # Return the composed grid.
  return grid


def RotateImage(img, angle, expand=True, fillColor=(0, 0, 0)):
  r'''
  Rotate an image by an arbitrary angle around its center.

  The rotation is performed with PIL (which rotates counter-clockwise for
  positive angles) and returns the same type as the input. With ``expand``
  the canvas grows so no pixels are clipped; otherwise the original size is
  kept.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image.
    angle (float): Rotation angle in degrees; positive values rotate counter-clockwise.
    expand (bool, Optional): Grow the canvas to fit the whole rotated image. Default is True.
    fillColor (tuple, Optional): Background fill color for exposed corners. Default is black.

  Returns:
    PIL.Image.Image or numpy.ndarray: Rotated image (same type as the input).

  Raises:
    ValueError: If the angle is not a finite number.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import RotateImage
    rotated = RotateImage(image, 45)

  '''

  # Import the resampling constants lazily for PIL compatibility.
  from PIL import Image as _Image

  # Guard against NaN/inf angles.
  if (not math.isfinite(angle)):
    raise ValueError(f"angle must be a finite number, got {angle}")
  # Accept both PIL images and numpy arrays transparently.
  isNumpy = isinstance(img, np.ndarray)
  image = _Image.fromarray(img) if isNumpy else img
  # Perform the rotation with a bicubic resample.
  rotated = image.rotate(float(angle), resample=_Image.BICUBIC, expand=expand, fillcolor=tuple(fillColor))
  # Return a numpy array when the input was one.
  if (isNumpy):
    return np.array(rotated)
  return rotated


def FlipImage(img, horizontal=True, vertical=False):
  r'''
  Flip (mirror) an image horizontally, vertically, or both.

  A thin wrapper over numpy slicing that accepts PIL images and numpy arrays
  and returns the same type it was given. When both flags are True the image
  is rotated by 180 degrees.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image.
    horizontal (bool, Optional): Flip left-right. Default is True.
    vertical (bool, Optional): Flip top-bottom. Default is False.

  Returns:
    PIL.Image.Image or numpy.ndarray: Flipped image (same type as the input).

  Raises:
    ValueError: If both flags are False.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import FlipImage
    mirrored = FlipImage(image, horizontal=True)

  '''

  # Import PIL lazily for the input conversion.
  from PIL import Image as _Image

  # At least one direction must be requested.
  if (not horizontal and not vertical):
    raise ValueError("At least one of horizontal/vertical must be True")
  # Accept both PIL images and numpy arrays transparently.
  isNumpy = isinstance(img, np.ndarray)
  arr = np.array(img) if (not isNumpy) else img
  # Apply the requested flips via slicing.
  if (horizontal):
    arr = arr[:, ::-1, ...]
  if (vertical):
    arr = arr[::-1, ...]
  # Return a numpy array when the input was one.
  if (isNumpy):
    return arr.copy()
  return _Image.fromarray(arr)


def CropToContent(img, backgroundColor=(0, 0, 0), padding=0):
  r'''
  Crop an image to the bounding box of its non-background content.

  Scans for pixels that differ from ``backgroundColor`` (with a small
  tolerance) and crops to their bounding box, optionally padded. Useful for
  removing scanner margins, plot whitespace, or letterboxing.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image.
    backgroundColor (tuple or int, Optional): Background color to crop away. Default is black.
    padding (int, Optional): Extra pixels kept on each side of the content box. Default is 0.

  Returns:
    PIL.Image.Image or numpy.ndarray: Cropped image (same type as the input).

  Raises:
    ValueError: If the image is entirely background.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import CropToContent
    cropped = CropToContent(scanImage, backgroundColor=(255, 255, 255))

  '''

  # Import PIL lazily for the output conversion.
  from PIL import Image as _Image

  # Accept both PIL images and numpy arrays transparently.
  isNumpy = isinstance(img, np.ndarray)
  arr = np.array(img) if (not isNumpy) else img
  # Broadcast the background color to the image shape.
  background = np.array(backgroundColor, dtype=arr.dtype)
  if (background.ndim == 1 and arr.ndim == 3):
    background = background.reshape((1, 1, -1))
  # Tolerance absorbs compression noise around the background color.
  diff = np.abs(arr.astype(np.int32) - background.astype(np.int32))
  if (arr.ndim == 3):
    contentMask = (diff.sum(axis=-1) > 12)
  else:
    contentMask = (diff > 12)
  # An all-background image has nothing to crop to.
  if (not contentMask.any()):
    raise ValueError("Image is entirely background; nothing to crop to")
  # Bounding box of the content pixels.
  rows = np.any(contentMask, axis=1)
  cols = np.any(contentMask, axis=0)
  top, bottom = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
  left, right = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
  # Apply the optional padding, clipped to the image bounds.
  top = max(0, top - padding)
  left = max(0, left - padding)
  bottom = min(arr.shape[0], bottom + padding)
  right = min(arr.shape[1], right + padding)
  cropped = arr[top:bottom, left:right]
  # Return a numpy array when the input was one.
  if (isNumpy):
    return cropped.copy()
  return _Image.fromarray(cropped)


def BatchProcessImages(inputDir, operation, outputDir=None,
                       extensions=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"), includeSubdirectories=True,
                       **kwargs):
  r'''
  Apply an image-processing function to every image in a directory tree.

  ``operation`` is any callable that takes a numpy image (RGB order) and
  returns a processed image (for example :func:`RotateImage` or
  :func:`CorrectIllumination`); extra keyword arguments are forwarded to it.
  Results are written next to the originals when no ``outputDir`` is given.

  Parameters:
    inputDir (str): Root directory containing the input images.
    operation (callable): Function applied to each image (numpy array in, image-like out).
    outputDir (str, Optional): Destination directory; defaults to overwriting nothing by writing to ``inputDir`` results side by side. When None, results are returned but not written.
    extensions (tuple, Optional): Lowercase file extensions to process. Default covers PNG/JPG/JPEG/TIFF/BMP.
    includeSubdirectories (bool, Optional): Recurse into subdirectories. Default is True.
    **kwargs: Extra keyword arguments forwarded to ``operation``.

  Returns:
    dict: Mapping from input path to output path (or None when not written).

  Raises:
    FileNotFoundError: If the input directory does not exist.
    ValueError: If the operation is not callable.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import BatchProcessImages
    written = BatchProcessImages("raw/", RotateImage, outputDir="rotated/", angle=90)

  '''

  # Validate the inputs before doing any work.
  if (not os.path.isdir(inputDir)):
    raise FileNotFoundError(f"Input directory not found: {inputDir}")
  if (not callable(operation)):
    raise ValueError("operation must be callable")
  # Collect the candidate paths.
  if (includeSubdirectories):
    walker = os.walk(inputDir)
  else:
    walker = [(inputDir, [], [f for f in os.listdir(inputDir) if os.path.isfile(os.path.join(inputDir, f))])]
  results = {}
  for rootDir, _, fileNames in walker:
    for fileName in fileNames:
      if (not fileName.lower().endswith(tuple(extensions))):
        continue
      inputPath = os.path.join(rootDir, fileName)
      image = cv2.imread(inputPath, cv2.IMREAD_UNCHANGED)
      # Skip unreadable files instead of aborting the whole run.
      if (image is None):
        fprint(f"Warning: could not read image, skipping: {inputPath}")
        continue
      # OpenCV loads color as BGR; convert to RGB for the operation.
      if (image.ndim == 3):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
      processed = operation(image, **kwargs)
      # Skip operations that explicitly reject an image.
      if (processed is None):
        continue
      outputPath = None
      if (outputDir is not None):
        relativePath = os.path.relpath(inputPath, inputDir)
        outputPath = os.path.join(outputDir, relativePath)
        SaveImageSafe(processed, outputPath)
      results[inputPath] = outputPath
  return results


def BlurImage(img, method="gaussian", kernelSize=5, sigmaColor=75, sigmaSpace=75):
  r'''
  Blur an image with a selectable method.

  Supports Gaussian blur, median blur (salt-and-pepper robust), and bilateral
  edge-preserving blur, all through a single interface. The kernel size must
  be a positive odd integer.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image.
    method (str, Optional): One of "gaussian", "median", "bilateral". Default is "gaussian".
    kernelSize (int, Optional): Kernel size (odd, >= 1; >= 3 for bilateral). Default is 5.
    sigmaColor (int, Optional): Bilateral color sigma; larger means more colors mix. Default is 75.
    sigmaSpace (int, Optional): Bilateral space sigma; larger means farther pixels mix. Default is 75.

  Returns:
    numpy.ndarray: Blurred image.

  Raises:
    ValueError: If the method is unknown or the kernel size is invalid.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import BlurImage
    soft = BlurImage(image, method="gaussian", kernelSize=5)

  '''

  # Convert PIL inputs to a numpy array first.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Normalize and validate the method name.
  method = str(method).lower()
  if (method not in ("gaussian", "median", "bilateral")):
    raise ValueError(f"method must be 'gaussian', 'median' or 'bilateral', got {method!r}")
  # Validate the kernel size once.
  kernelSize = int(kernelSize)
  if (kernelSize < 1 or kernelSize % 2 == 0):
    raise ValueError(f"kernelSize must be an odd integer >= 1, got {kernelSize}")
  if (method == "bilateral" and kernelSize < 3):
    raise ValueError("kernelSize must be >= 3 for bilateral blur")
  # Dispatch to the requested OpenCV filter.
  if (method == "gaussian"):
    return cv2.GaussianBlur(arr, (kernelSize, kernelSize), 0)
  if (method == "median"):
    return cv2.medianBlur(arr, kernelSize)
  return cv2.bilateralFilter(arr, kernelSize, sigmaColor, sigmaSpace)


def AdjustGamma(img, gamma=1.0, maxPixelValue=255):
  r'''
  Apply gamma correction to an image's luminance.

  Builds a lookup table mapping every pixel value through
  ``((i / max) ** gamma) * max`` and applies it in one pass, which is much
  faster than a per-pixel pow. Gamma < 1 brightens midtones; gamma > 1
  darkens them.

  Parameters:
    img (PIL.Image.Image or numpy.ndarray): Input image (uint8 expected).
    gamma (float, Optional): Gamma exponent; must be positive. Default is 1.0 (no change).
    maxPixelValue (int, Optional): Maximum pixel value of the input range. Default is 255.

  Returns:
    numpy.ndarray: Gamma-corrected image (same dtype as the input).

  Raises:
    ValueError: If gamma is not positive.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import AdjustGamma
    brightened = AdjustGamma(darkImage, gamma=0.5)

  '''

  # Gamma must be a positive exponent.
  if (gamma <= 0):
    raise ValueError(f"gamma must be positive, got {gamma}")
  # Convert PIL inputs to a numpy array first.
  arr = np.array(img) if (not isinstance(img, np.ndarray)) else img
  # Build the gamma lookup table in one vectorized pass.
  lookup = ((np.arange(0, maxPixelValue + 1) / float(maxPixelValue)) ** gamma) * maxPixelValue
  lookup = lookup.clip(0, maxPixelValue).astype(arr.dtype)
  # Apply the table in a single call.
  return lookup[arr]


# Re-export BRISQUE from ImagesComparisonMetrics (quality-assessment grouping).
import HMB.ImagesComparisonMetrics as _ICM  # BRISQUE re-exported via __getattr__.


def __getattr__(name):
  r'''
  Resolve an attribute not found through the regular lookup.

  Parameters:
    name (Any): Value supplied by the caller.

  Examples
  --------
  .. code-block:: python

    # Resolve an attribute not found through the regular lookup (called inside its enclosing scope).
    result = __getattr__(name="value")
    print(result)

  '''
  # Re-export BRISQUE (and future cross-module aliases) lazily to keep imports clean.
  if (name == 'BRISQUE'):
    return _ICM.BRISQUE
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _HasOpenCV():
  r'''
  Probe for an importable OpenCV without raising.

  Returns:
    bool: True when `import cv2` succeeded at least once in this process.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import _HasOpenCV

isinstance(_HasOpenCV(), bool)
    # True

  '''
  try:
    import cv2 as _cv2Probe
    return (_cv2Probe is not None)
  except Exception:
    return False


def _EnsureArrayGrayscale(image):
  r'''
  Convert any supported image input to a 2D uint8 grayscale array.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The input image.

  Returns:
    numpy.ndarray: Grayscale array (uint8) of shape (H, W).

  Raises:
    ValueError: If the input is neither a PIL Image nor an array.

  Examples
  --------
  .. code-block:: python

    from PIL import Image
    from HMB.ImagesHelper import _EnsureArrayGrayscale

    _EnsureArrayGrayscale(Image.new("L", (4, 4), 9)).shape
    (4, 4)

  '''
  import numpy as np
  if (isinstance(image, PIL.Image.Image)):
    if (image.mode != "L"):
      image = image.convert("L")
    return np.asarray(image, dtype="uint8").copy()
  arr = np.asarray(image)
  if (arr.ndim == 2):
    return arr.astype("uint8", copy=False)
  if (arr.ndim == 3 and arr.shape[2] in (3, 4)):
    trimmed = arr[:, :, :3] if (arr.shape[2] == 4) else arr
    if (_HasOpenCV()):
      import cv2 as _cv2
      return _cv2.cvtColor(trimmed, _cv2.COLOR_RGB2GRAY)
    return trimmed[:, :, 0]
  raise ValueError(f"Unsupported image input of shape {arr.shape!r}.")


def _EnsureArrayRGB(image):
  r'''
  Convert any supported image input to a 3-channel uint8 RGB array.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The input image.

  Returns:
    numpy.ndarray: RGB array (uint8) of shape (H, W, 3).

  Raises:
    ValueError: If the input is neither a PIL Image nor an array.

  Examples
  --------
  .. code-block:: python

    from PIL import Image
    from HMB.ImagesHelper import _EnsureArrayRGB

    _EnsureArrayRGB(Image.new("L", (4, 4), 9)).shape
    (4, 4, 3)

  '''
  import numpy as np
  if (isinstance(image, PIL.Image.Image)):
    if (image.mode != "RGB"):
      image = image.convert("RGB")
    return np.asarray(image, dtype="uint8").copy()
  arr = np.asarray(image)
  if (arr.ndim == 3 and arr.shape[2] in (3, 4)):
    return (arr[:, :, :3] if (arr.shape[2] == 4) else arr).astype("uint8", copy=False)
  if (arr.ndim == 2):
    return np.stack([arr] * 3, axis=-1)
  raise ValueError(f"Unsupported image input of shape {arr.shape!r}.")


def _IsGrayscaleRequest(image):
  r'''
  Guess whether the caller means a grayscale (single-channel) operation.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The input image.

  Returns:
    bool: True for PIL L-mode images and 2D arrays.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import _IsGrayscaleRequest

    _IsGrayscaleRequest(np.zeros((4, 4), dtype="uint8"))
    # True

  '''
  import numpy as np
  if (isinstance(image, PIL.Image.Image)):
    return image.mode in ("L", "1", "LA")
  arr = np.asarray(image)
  return arr.ndim == 2


def ComputeImageQualityMetrics(image):
  r'''
  Sharpness (Laplacian variance), brightness, and contrast in one call.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The image to assess.

  Returns:
    dict: ``{"sharpness", "brightness", "contrast"}`` — brightness is the
    mean intensity, contrast the intensity standard deviation.

  Raises:
    ValueError: If the image cannot be converted to grayscale.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ComputeImageQualityMetrics
    from PIL import Image
    result = ComputeImageQualityMetrics(Image.new("L", (64, 64), 128))
    result["brightness"]
    # 128.0

  '''
  import numpy as np
  gray = _EnsureArrayGrayscale(image)
  if (_HasOpenCV()):
    import cv2 as _cv2
    sharpness = float(_cv2.Laplacian(gray, _cv2.CV_64F).var())
  else:
    sharpness = float(np.std(np.gradient(gray.astype(float))[0]))
  return {
    "sharpness" : round(sharpness, 6),
    "brightness": round(float(gray.mean()), 6),
    "contrast"  : round(float(gray.std()), 6),
  }


def DetectBlur(image, threshold=100.0):
  r'''
  Laplacian-variance blur detection with a boolean verdict.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The image to assess.
    threshold (float, optional): Sharpness below this is "blurry".
    Default is 100.0.

  Returns:
    dict: ``{"isBlurred", "sharpness", "threshold"}``.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import DetectBlur
    from PIL import Image
    DetectBlur(Image.new("L", (32, 32), 128), threshold=10.0)["isBlurred"]
    # True

  '''
  metrics = ComputeImageQualityMetrics(image)
  return {
    "isBlurred": bool(metrics["sharpness"] < threshold),
    "sharpness": metrics["sharpness"],
    "threshold": float(threshold),
  }


def ColorClustering(image, k=5, seed=0):
  r'''
  K-means dominant-color extraction with proportions.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): RGB image.
    k (int, optional): Number of clusters. Default is 5.
    seed (int, optional): K-means seed for reproducibility. Default is 0.

  Returns:
    dict: ``{"palette": [[r, g, b], ...], "proportions": [0..1, ...]}``
    sorted by proportion (largest first).

  Raises:
    ValueError: If ``k`` is below 1 or the image is empty.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ColorClustering
    from PIL import Image
    result = ColorClustering(Image.new("RGB", (64, 64), (200, 30, 30)), k=2)
    result["palette"][0]
    # [200, 30, 30]

  '''
  import numpy as np
  from sklearn.cluster import KMeans
  arr = _EnsureArrayRGB(image)
  if (k < 1):
    raise ValueError("ColorClustering requires k >= 1.")
  pixels = arr.reshape(-1, 3).astype(float)
  # Cluster the DISTINCT colors, not every pixel: k-means on duplicates is.
  # identical to k-means on the unique set weighted by frequency, and fitting.
  # fewer than k distinct colors (a solid image, for example) makes sklearn.
  # emit a ConvergenceWarning. When even the unique set is smaller than k,
  # every distinct color is its own palette entry (padded with copies to k).
  uniqueColors, pixelCounts = np.unique(pixels, axis=0, return_counts=True)
  effectiveK = min(k, uniqueColors.shape[0])
  km = KMeans(n_clusters=effectiveK, n_init=4, random_state=seed).fit(uniqueColors)
  counts = np.bincount(km.labels_, weights=pixelCounts, minlength=effectiveK)
  order = np.argsort(-counts)
  palette = [[int(round(c)) for c in km.cluster_centers_[i]] for i in order]
  proportions = [float(counts[i] / counts.sum()) for i in order]
  # Pad degenerate palettes back to the requested k with repeats of the top color.
  while (len(palette) < k):
    palette.append(palette[0])
    proportions.append(0.0)
  return {"palette": palette, "proportions": proportions}


def AdaptiveThreshold(image, method="otsu", blockSize=31, C=10):
  r'''
  Otsu and adaptive (mean/gaussian) thresholding wrappers.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The image to threshold.
    method (str, optional): ``"otsu"``, ``"adaptiveMean"``, or
    ``"adaptiveGaussian"``. Default is ``"otsu"``.
    blockSize (int, optional): Neighborhood size for adaptive methods
    (odd). Default is 31.
    C (float, optional): Constant subtracted from the mean. Default is 10.

  Returns:
    numpy.ndarray: A binary (uint8 0/255) mask.

  Raises:
    ValueError: If ``method`` is unknown or OpenCV is unavailable for an adaptive method.

  Examples
  --------
  .. code-block:: python

    from PIL import Image
    import numpy as np
    from HMB.ImagesHelper import AdaptiveThreshold

    mask = AdaptiveThreshold(Image.new("L", (64, 64), 128))
    int(mask.mean) in (0, 255)
    # True

  '''
  gray = _EnsureArrayGrayscale(image)
  if (_HasOpenCV()):
    if (method == "otsu"):
      _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif (method == "adaptiveMean"):
      mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize, C)
    elif (method == "adaptiveGaussian"):
      mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize, C)
    else:
      raise ValueError(f"Unknown thresholding method {method!r}.")
    return mask
  # OpenCV-free fallback: fixed global threshold at the midpoint.
  if (method != "otsu"):
    raise ValueError(f"AdaptiveThreshold method {method!r} requires OpenCV.")
  t = float(gray.mean())
  return ((gray > t) * 255).astype("uint8")


def ComputeHistogram(image, channel=None, equalize=False):
  r'''
  Per-channel (or grayscale) histogram with optional equalization.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The image to inspect.
    channel (int, optional): 0/1/2 for R/G/B, or ``None`` for grayscale.
    equalize (bool, optional): Return the equalized image instead of the
    original counts. Default is ``False``.

  Returns:
    dict: ``{"counts": [256 ints], "binEdges": [257 floats]}`` when
    ``equalize`` is False, otherwise ``{"image": ndarray, "channel": ...}``.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesHelper import ComputeHistogram
    from PIL import Image
    result = ComputeHistogram(Image.new("L", (16, 16), 77))
    result["counts"][77]
    # 256

  '''
  import numpy as np
  if (channel is None):
    arr = _EnsureArrayGrayscale(image)
  else:
    arr = _EnsureArrayRGB(image)[:, :, int(channel)]
  if (equalize):
    if (_HasOpenCV()):
      eq = cv2.equalizeHist(arr)
    else:
      # Simple fallback: stretch via the CDF (approximate equalization).
      hist = np.bincount(arr.ravel(), minlength=256).astype(float)
      cdf = hist.cumsum() / hist.sum()
      lut = (cdf * 255).round().astype("uint8")
      eq = lut[arr]
    return {"image": eq, "channel": channel}
  counts = np.bincount(arr.ravel(), minlength=256)
  edges = np.linspace(0, 256, 257)
  return {"counts": counts.tolist(), "binEdges": edges.tolist()}


def PadToSize(image, size, mode="constant", fill=0):
  r'''
  Pad (or letterbox) an image to an exact target size.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The image to pad.
    size (tuple): Target ``(width, height)``.
    mode (str, optional): ``"constant"``, ``"edge"``, ``"reflect"``, or
    ``"letterbox"`` (centered with ``fill`` background). Default is
    ``"constant"``.
    fill (int, optional): Fill value for constant/letterbox. Default is 0.

  Returns:
    numpy.ndarray: The padded image of exactly ``size``.

  Raises:
    ValueError: If the image is larger than ``size`` or ``mode`` is unknown.

  Examples
  --------
  .. code-block:: python

    from PIL import Image
    import numpy as np
    from HMB.ImagesHelper import PadToSize

    out = PadToSize(Image.new("L", (10, 10), 128), (16, 16), mode="constant", fill=7)
    out.shape
    (16, 16)

  '''
  import numpy as np
  arr = _EnsureArrayGrayscale(image) if (_IsGrayscaleRequest(image)) else _EnsureArrayRGB(image)
  targetW, targetH = int(size[0]), int(size[1])
  h, w = arr.shape[:2]
  if (w > targetW or h > targetH):
    raise ValueError("PadToSize cannot pad an image larger than the target size.")
  if (mode == "letterbox"):
    offX, offY = (targetW - w) // 2, (targetH - h) // 2
    canvas = np.full((targetH, targetW) + arr.shape[2:], fill, dtype=arr.dtype)
    canvas[offY:offY + h, offX:offX + w] = arr
    return canvas
  padX, padY = targetW - w, targetH - h
  before, after = (padX // 2, padX - padX // 2), (padY // 2, padY - padY // 2)
  kw = {"mode": "constant", "constant_values": fill} if (mode == "constant") else {"mode": mode}
  return np.pad(arr, ((after[0], after[1]), (before[0], before[1])) + ((0, 0),) * (arr.ndim - 2), **kw)


def AutoCropBorders(image, backgroundThreshold=8, minBorder=2):
  r'''
  Detect and remove uniform scan borders / black edges.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The image to crop.
    backgroundThreshold (int, optional): Intensities below this count as
    background. Default is 8.
    minBorder (int, optional): Always keep at least this many pixels on
    each side. Default is 2.

  Returns:
    dict: ``{"image": ndarray, "removed": {"left", "top", "right",
    "bottom"}}`` — the crop kept is the bounding box of non-background
    content.

  Examples
  --------
  .. code-block:: python

    from PIL import Image
    import numpy as np
    from HMB.ImagesHelper import AutoCropBorders

    img = np.zeros((32, 32), dtype="uint8"); img[8:24, 8:24] = 200
    result = AutoCropBorders(img)
    result["image"].shape
    (20, 20)

  '''
  import numpy as np
  gray = _EnsureArrayGrayscale(image)
  content = gray > backgroundThreshold
  rows = np.flatnonzero(content.any(axis=1))
  cols = np.flatnonzero(content.any(axis=0))
  if (rows.size == 0):
    keep = (slice(0, gray.shape[0]), slice(0, gray.shape[1]))
  else:
    top = max(int(rows[0]) - minBorder, 0)
    bottom = min(int(rows[-1]) + 1 + minBorder, gray.shape[0])
    left = max(int(cols[0]) - minBorder, 0)
    right = min(int(cols[-1]) + 1 + minBorder, gray.shape[1])
    keep = (slice(top, bottom), slice(left, right))
  cropped = gray[keep]
  return {
    "image"  : cropped,
    "removed": {
      "left" : int(keep[1].start), "top": int(keep[0].start),
      "right": int(gray.shape[1] - keep[1].stop), "bottom": int(gray.shape[0] - keep[0].stop),
    },
  }


def IsPointInsideContour(point: Any, contour: Any) -> bool:
  r'''
  Check if a point is inside a contour.

.. math::
  \text{IsPointInsideContour}(point, contour) =
  \begin{cases}
  \text{True} & \text{if point is inside contour} \\
  \text{False} & \text{otherwise}
  \end{cases}

This function uses OpenCV's pointPolygonTest to determine if a point is inside a given contour.
It returns True if the point is inside the contour, otherwise it returns False.

Parameters:
  point (tuple): Coordinates of the point (x, y).
  contour (numpy.ndarray): Contour to check against the point. It should be a NumPy array of shape (n, 2),
    where n is the number of points in the contour and each point is represented by its (x, y) coordinates.


Returns:
  bool: True if the point is inside the contour, otherwise False.

Examples
--------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import IsPointInsideContour

    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    print(IsPointInsideContour((5, 5), square))   # True
    print(IsPointInsideContour((50, 5), square))   # False

  '''

  import cv2  # OpenCV library for image processing.
  import numpy as np  # NumPy library for numerical operations.

  # Normalize contour to numpy int32 shape (N,1,2).
  cnt = np.array(contour, dtype=np.int32)
  if cnt.ndim == 2 and cnt.shape[1] == 2:
    cnt = cnt.reshape((-1, 1, 2))
  # If "point" is actually a polygon, compute convex intersection area>0 with contour.
  if isinstance(point, (list, tuple, np.ndarray)) and not (
    len(point) == 2 and not isinstance(point[0], (list, tuple, np.ndarray))):
    poly = np.array(point, dtype=np.float32)
    if poly.ndim == 2 and poly.shape[1] == 2:
      poly = poly.reshape((-1, 1, 2)).astype(np.float32)
      cntf = cnt.astype(np.float32)
      try:
        area, _ = cv2.intersectConvexConvex(poly, cntf)
        return area > 0
      except Exception:
        return False
  x, y = point
  flag = cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0
  return bool(flag)


def IsIntersectingWithOtherContours(pointOrPolygon: Any, contours: Iterable) -> bool:
  r'''
  Check if a point intersects with any other contours.

.. math::
  \text{IsIntersectingWithOtherContours}(point, anListCoords) =
  \begin{cases}
  \text{True} & \text{if point intersects with any contour} \\
  \text{False} & \text{otherwise}
  \end{cases}

This function checks if a given point intersects with any contours defined by a list of coordinates.
It iterates through each set of coordinates in the list and uses the IsPointInsideContour function to check for intersection.
If the point is found to be inside any contour, it returns True; otherwise, it returns False.

Parameters:
  pointOrPolygon (tuple or list): The point or polygon to check.
  contours (Iterable): Contours to check against.


Returns:
  bool: True if the point intersects with any contour, False otherwise.

Examples
--------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesHelper import IsIntersectingWithOtherContours

    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    print(IsIntersectingWithOtherContours((5, 5), [square]))  # True
    print(IsIntersectingWithOtherContours((5, 5), [None]))     # False

  '''

  # Handle None and degenerate.
  for polygon in contours:
    if polygon is None:
      continue
    if IsPointInsideContour(pointOrPolygon, polygon):
      return True
  return False


def GroupImagesByClass(inputDir: str, imgExtensions: Optional[Iterable] = None) -> Any:
  r'''
  Collect image paths grouped by class directory.

This implementation:
  - walks the input directory recursively once
  - accepts a wider set of image extensions (case-insensitive)
  - groups images by the top-level directory under `inputDir` (so nested subfolders such as augmentation folders do not split a class into multiple keys)
  - sorts file lists deterministically and prints counts per class

Parameters:
  inputDir (str): Path to the input directory containing images.
  imgExtensions (set, Optional): Set of image file extensions to consider. Default includes common formats.


Returns:
  dict: A dictionary where keys are class names (top-level folder names) and values are lists of image file paths.

Examples
--------
  .. code-block:: python

    from HMB.ImagesHelper import GroupImagesByClass

    # One directory per class under the input root.
    groups = GroupImagesByClass("data/train")
    print({name: len(paths) for name, paths in groups.items()})

  '''

  from pathlib import Path

  if (imgExtensions is None):
    imgExtensions = {
      ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif",
      ".JPG", ".JPEG", ".PNG", ".BMP", ".TIFF", ".TIF", ".GIF",
    }

  imageGroups: dict = {}
  inputPath = Path(inputDir)
  if (not inputPath.exists()):
    return imageGroups

  # Walk once and filter by extension (case-insensitive).
  for path in inputPath.rglob("*"):
    if (not path.is_file()):
      continue
    if (path.suffix.lower() not in imgExtensions):
      continue

    # Determine class name as the top-level folder under inputDir, if any.
    # Example: inputDir/className/aug1/image.jpg -> className.
    try:
      rel = path.relative_to(inputPath)
      parts = rel.parts
      if (len(parts) >= 2):
        className = parts[0]
      elif (len(parts) == 1):
        # Image directly inside inputDir: group under the input directory name.
        className = inputPath.name
      else:
        className = path.parent.name
    except Exception:
      className = path.parent.name

    imageGroups.setdefault(className, []).append(path)

  # Sort keys and file lists for deterministic behavior and print counts.
  for className in sorted(imageGroups.keys()):
    imageGroups[className] = sorted(imageGroups[className])
    print(f"  Class '{className}': {len(imageGroups[className])} images")

  return imageGroups


def SelectBalancedImages(imageGroups: dict, maxImages: int, seed: int = 42) -> Any:
  r'''
  Select images evenly across classes up to maxImages. If there are not enough images,
fill the remaining slots with random images from the available pool.
The `imageGroups` parameter is a dictionary where keys are class names and values are lists of image file paths.
You can obtain such a dictionary using the `GroupImagesByClass` function.

Parameters:
  imageGroups (dict): Dictionary where keys are class names and values are lists of image file paths.
  maxImages (int): Maximum number of images to select.
  seed (int, Optional): Random seed for reproducibility. Default is 42.


Returns:
  list: List of selected image file paths.

Examples
--------
  .. code-block:: python

    from HMB.ImagesHelper import GroupImagesByClass, SelectBalancedImages

    # Even sampling across classes with a fixed budget.
    groups = GroupImagesByClass("data/train")
    chosen = SelectBalancedImages(groups, maxImages=50, seed=42)
    print(len(chosen))  # 50

  '''

  import numpy as np  # NumPy library for numerical operations.

  # Select a balanced subset of images across classes.
  randomGenerator = np.random.default_rng(seed)
  classNames = sorted(imageGroups.keys())
  print(f"Selecting balanced images across {len(classNames)} classes")
  if (len(classNames) == 0):
    return []
  perClass = max(1, maxImages // len(classNames))
  print(f"Selecting up to {perClass} images per class for {len(classNames)} classes")
  selected = []
  for className in classNames:
    classImages = imageGroups[className]
    if (len(classImages) > perClass):
      chosen = randomGenerator.choice(classImages, size=perClass, replace=False)
    else:
      chosen = classImages
    selected.extend(list(chosen))
    print(f"  Class '{className}': selected {len(chosen)}/{len(classImages)} images")
  remaining = maxImages - len(selected)
  if (remaining > 0):
    pool = [path for className in classNames for path in imageGroups[className] if (path not in selected)]
    if (len(pool) > 0):
      extra = min(remaining, len(pool))
      selected.extend(list(randomGenerator.choice(pool, size=extra, replace=False)))
  print(f"Total selected images: {len(selected)}")
  return selected[:maxImages]
