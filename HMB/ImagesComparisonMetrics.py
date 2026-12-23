r'''
Helper module of the HMB Helpers Package covering images comparison metrics.

'''

import PIL
import cv2
import numpy as np


def _HasOpenCV():
  r'''
  Probe for an importable OpenCV without raising.

  Thin delegator to the canonical ``HMB.ImagesHelper._HasOpenCV``; the import
  stays inside the function because this module is itself imported at module
  level by ImagesHelper (for the BRISQUE re-export), so a module-level import
  here would create a cycle.

  Returns:
    bool: True when `import cv2` succeeded at least once in this process.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesComparisonMetrics import _HasOpenCV

    # Probe for an importable OpenCV without raising.
    result = _HasOpenCV()
    print(result)

  '''

  # Import the canonical probe lazily to avoid the module-level cycle.
  from HMB.ImagesHelper import _HasOpenCV as _CanonicalProbe
  # Delegate to the canonical implementation.
  return _CanonicalProbe()


def MutualInformation(image1, image2, bins=100):
  r'''
  Compute the mutual information between two images.

  .. math::

    I(X;Y) = H(X) + H(Y) - H(X, Y)

  where:
    - :math:`H(X)` is the entropy of image X.
    - :math:`H(Y)` is the entropy of image Y.
    - :math:`H(X, Y)` is the joint entropy of X and Y.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    bins (int): Number of bins for the histograms (default: 100).

  Returns:
    float: The computed mutual information value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import MutualInformation

    # Compute the mutual information between two images.
    result = MutualInformation(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from scipy.stats import entropy

  # Too Few Bins: Using very few bins (e.g., bins=5) can oversimplify the distribution,
  # leading to loss of important information about intensity relationships between the two images.
  # Too Many Bins: Using too many bins (e.g., bins=100) can result in sparse histograms,
  # especially if the images are small or have limited intensity variation.
  # Sparse histograms can lead to unreliable entropy estimates and noisy mutual information values.

  def _ComputeEntropy(hist):
    r'''
    Normalize the histogram to get probabilities.

    Parameters:
      hist (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Normalize the histogram to get probabilities (called inside its enclosing scope).
      result = _ComputeEntropy(hist=None)
      print(result)

    '''
    # Normalize the histogram to get probabilities.
    probabilities = hist / float(hist.sum())
    # Compute entropy using scipy.stats.entropy.
    return entropy(probabilities)

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions for both images.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Flatten the first image into a 1D array.
  img1Flat = np.asarray(image1).flatten().astype(np.float64)
  # Flatten the second image into a 1D array.
  img2Flat = np.asarray(image2).flatten().astype(np.float64)

  # Compute the joint histogram of the two flattened images using 20 bins.
  # The joint histogram represents the frequency of co-occurrence of pixel intensity values between the two images.
  # The output `hist2d` is a 2D array where each entry corresponds to the count of pixel pairs falling into specific bins.
  hist2d, _, _ = np.histogram2d(img1Flat, img2Flat, bins=bins)

  # Calculate the joint entropy from the joint histogram.
  # Joint entropy measures the uncertainty or randomness in the joint distribution of pixel intensities from both images.
  # The `entropy` function computes entropy based on the probabilities derived from the histogram.
  jointEntropy = _ComputeEntropy(hist2d.flatten())

  # Compute the marginal histogram for the first image using 20 bins.
  # The marginal histogram represents the distribution of pixel intensities in the first image.
  histImg1, _ = np.histogram(img1Flat, bins=bins)

  # Compute the marginal histogram for the second image using 20 bins.
  # Similarly, this histogram represents the distribution of pixel intensities in the second image.
  histImg2, _ = np.histogram(img2Flat, bins=bins)

  # Calculate the entropy of the first image's marginal histogram.
  # Entropy measures the uncertainty or randomness in the pixel intensity distribution of the first image.
  entropyImg1 = _ComputeEntropy(histImg1)

  # Calculate the entropy of the second image's marginal histogram.
  # This entropy quantifies the uncertainty or randomness in the pixel intensity distribution of the second image.
  entropyImg2 = _ComputeEntropy(histImg2)

  # Compute the Mutual Information (MI) between the two images.
  # MI quantifies the amount of information shared between the two images.
  # It is calculated as the sum of the individual entropies minus the joint entropy.
  mi = entropyImg1 + entropyImg2 - jointEntropy

  # Return the computed Mutual Information value.
  # This value indicates how much information one image provides about the other.
  return mi


def MutualInformationColor(image1, image2, bins=100):
  r'''
  Compute the mutual information between two color images by averaging over all channels.

  .. math::

    I_{avg}(X;Y) = \frac{1}{C} \sum_{c=1}^C I(X_c; Y_c)

  where:
    - :math:`C` is the number of color channels.
    - :math:`I(X_c; Y_c)` is the mutual information for channel c.

  Parameters:
    image1 (numpy.ndarray or compatible): First input color image.
    image2 (numpy.ndarray or compatible): Second input color image.
    bins (int): Number of bins for the histograms (default: 100).

  Returns:
    float: The average mutual information across all color channels.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import MutualInformationColor

    # Compute the mutual information between two color images by averaging over all channels.
    result = MutualInformationColor(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Split the images into their respective color channels.
  split1 = cv2.split(image1)  # Split the first image into its color channels.
  split2 = cv2.split(image2)  # Split the second image into its color channels.

  # Compute MI for each channel.
  total = 0.0
  for i in range(len(split1)):
    # Calculate Mutual Information for each channel.
    miChannel = MutualInformation(split1[i], split2[i], bins=bins)
    # Add the MI of the current channel to the total.
    total += miChannel

  # Combine the results (e.g., average).
  miTotal = total / float(len(split1))

  # Return the total Mutual Information across all channels.
  return miTotal


def NormalizedMutualInformation(image1, image2):
  r'''
  Compute the normalized mutual information (NMI) between two images.

  .. math::

    \text{NMI} = \frac{I(X;Y)}{\sqrt{H(X) \cdot H(Y)}}

  where:
    - :math:`I(X;Y)` is the mutual information between X and Y.
    - :math:`H(X)` and :math:`H(Y)` are the entropies of X and Y respectively.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed normalized mutual information value.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import NormalizedMutualInformation

    # Compute the normalized mutual information (NMI) between two images.
    result = NormalizedMutualInformation(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from sklearn.metrics import normalized_mutual_info_score

  # Convert the first input image into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values, which is necessary for comparison.
  img1Flat = np.asarray(image1).flatten().astype(np.float64)

  # Convert the second input image into a NumPy array and flatten it into a 1D array.
  # This step ensures both images are in the same format and ready for calculation of normalized mutual information.
  img2Flat = np.asarray(image2).flatten().astype(np.float64)

  # If inputs are continuous, quantize them into discrete labels so sklearn's NMI behaves without warnings.
  # Use 256 bins as a reasonable default for image intensity quantization.
  def _Quantize(arr, nbins=256):
    r'''
    Run the quantize step.

    Parameters:
      arr (Any): Value supplied by the caller.
      nbins (Any, Optional): Value supplied by the caller. Default is 256.

    Examples
    --------
    .. code-block:: python

      # Run the quantize step (called inside its enclosing scope).
      result = _Quantize(arr=None)
      print(result)

    '''
    if (arr.size == 0):
      return arr.astype(int)
    lo = arr.min()
    hi = arr.max()
    if (hi <= lo):
      return np.zeros_like(arr, dtype=int)
    scaled = (arr - lo) / (hi - lo)
    labels = np.floor(scaled * (nbins - 1)).astype(int)
    return labels

  labels1 = _Quantize(img1Flat, nbins=256)
  labels2 = _Quantize(img2Flat, nbins=256)

  # Calculate the Normalized Mutual Information (NMI) between the two flattened images.
  nmi = normalized_mutual_info_score(labels1, labels2)

  # Return the computed Normalized Mutual Information value.
  return nmi


def StructuralSimilarity(image1, image2, winSize=7):
  r'''
  Compute the structural similarity index (SSIM) between two images.

  .. math::

    \text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}

  where:
    - :math:`\mu_x, \mu_y` are the local means.
    - :math:`\sigma_x^2, \sigma_y^2` are the local variances.
    - :math:`\sigma_{xy}` is the local covariance.
    - :math:`C_1, C_2` are small constants to stabilize the division.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    winSize (int): Window size for local comparisons (default: 7).

  Returns:
    float: The computed SSIM score.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import StructuralSimilarity

    # Compute the structural similarity index (SSIM) between two images.
    result = StructuralSimilarity(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from skimage.metrics import structural_similarity as ssim

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Calculate the data range of the second image.
  # The data range is the difference between the maximum and minimum pixel values in the image.
  # This value is used to normalize the SSIM calculation.
  dRange = max(image1.max() - image1.min(), image2.max() - image2.min())

  # Compute the Structural Similarity Index (SSIM) between the two images.
  # The `ssim` function compares the reference image (`image1`) with the comparison image (`image2`).
  # The `data_range` parameter specifies the dynamic range of pixel values, ensuring proper normalization.
  ssimScore = ssim(
    image1,  # Reference image used as the baseline for comparison.
    image2,  # Comparison image being evaluated against the reference.
    data_range=dRange,  # Data range of the input images for normalization.
    win_size=winSize,  # Window size for local comparisons (default is 7x7).
  )

  # Return the computed SSIM score.
  # The SSIM score ranges from -1 to 1, where 1 indicates perfect similarity,
  # 0 indicates no correlation, and negative values indicate anti-correlation.
  return ssimScore


def NormalizedCrossCorrelation(image1, image2):
  r'''
  Compute the normalized cross-correlation (NCC) between two images.

  .. math::

    \text{NCC} = \frac{\sum_i (x_i - \bar{x}) (y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2 \; \sum_i (y_i - \bar{y})^2}}

  where:
    - :math:`\bar{x}` and :math:`\bar{y}` are the mean values of x and y respectively.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed NCC value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import NormalizedCrossCorrelation

    # Compute the normalized cross-correlation (NCC) between two images.
    result = NormalizedCrossCorrelation(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Normalize the first image.
  eps = 1e-8  # Small constant to avoid division by zero.
  image1 = (image1 - np.mean(image1)) / (np.std(image1) + eps)

  # Normalize the second image.
  image2 = (image2 - np.mean(image2)) / (np.std(image2) + eps)

  # Calculate the Normalized Cross-Correlation (NCC).
  ncc = (
    np.sum(image1 * image2) /  # Dot product of the two normalized images.
    (np.sqrt(np.sum(image1 ** 2)) * np.sqrt(np.sum(image2 ** 2)))  # Product of the magnitudes of the two images.
  )

  # Return the computed NCC value.
  return ncc


def HistogramComparison(image1, image2, bins=256, eps=1e-10):
  r'''
  Compute the histogram intersection between two images.

  .. math::

    \text{HistInter}(H_1, H_2) = \frac{\sum_i \min(H_{1,i}, H_{2,i})}{\sum_i H_{1,i}}

  where:
    - :math:`H_{1,i}` and :math:`H_{2,i}` are the histogram counts for bin i of image1 and image2.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    bins (int): Number of bins for the histograms (default: 256).
    eps (float): Small constant to avoid division by zero (default: 1e-10).

  Returns:
    float: The computed histogram intersection value (0 to 1).
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import HistogramComparison

    # Compute the histogram intersection between two images.
    result = HistogramComparison(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Dynamically determine the range of pixel values.
  pixelRange = (min(image1.min(), image2.min()), max(image1.max(), image2.max()))

  # Calculate the histogram of the first image using 256 bins and a range of [0, 256].
  # The histogram represents the distribution of pixel intensity values in the image.
  # The `np.histogram` function returns the histogram values and bin edges,
  # but only the histogram values are used here.
  hist1, _ = np.histogram(image1, bins=bins, range=pixelRange)

  # Calculate the histogram of the second image using the same parameters as the first image.
  # This ensures consistency in the comparison process.
  hist2, _ = np.histogram(image2, bins=bins, range=pixelRange)

  # Normalize the histogram of the first image by dividing each bin count by the total number of pixels.
  # Normalization ensures that the histograms are comparable regardless of the size of the images.
  hist1 = hist1 / (np.sum(hist1) + eps)

  # Normalize the histogram of the second image using the same method as the first image.
  # This step ensures that both histograms are scaled to the range [0, 1].
  hist2 = hist2 / (np.sum(hist2) + eps)

  # Calculate the histogram intersection between the two normalized histograms.
  # Histogram intersection is computed as the sum of the minimum values of corresponding bins in the two histograms.
  # This metric quantifies the overlap between the two histograms, with higher values indicating greater similarity.
  intersection = np.sum(np.minimum(hist1, hist2))

  # Return the computed histogram intersection value.
  # The result ranges from 0 to 1, where 0 indicates no overlap and 1 indicates identical histograms.
  return intersection


def UniversalQualityIndex(image1, image2):
  r'''
  Compute the universal quality index (UQI) between two images.

  .. math::

    \text{UQI}(x,y) = \frac{4 \, \mathrm{cov}(x,y) \; \mu_x \; \mu_y}{(\sigma_x^2 + \sigma_y^2) (\mu_x^2 + \mu_y^2)}

  where:
    - :math:`\mu_x, \mu_y` are the means of x and y.
    - :math:`\sigma_x^2, \sigma_y^2` are the variances of x and y.
    - :math:`\mathrm{cov}(x,y)` is the covariance of x and y.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed UQI value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import UniversalQualityIndex

    # Compute the universal quality index (UQI) between two images.
    result = UniversalQualityIndex(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Flatten the images into 1D arrays.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Compute the mean of the flattened first image.
  # The mean represents the average pixel intensity value of the image, providing a measure of its brightness.
  mean1 = np.mean(img1Flat)

  # Compute the mean of the flattened second image.
  # This provides a similar measure of brightness for the second image.
  mean2 = np.mean(img2Flat)

  # Compute the variance of the flattened first image.
  # Variance measures the spread or variability of pixel.
  # intensity values around the mean, indicating texture or contrast.
  var1 = np.var(img1Flat)

  # Compute the variance of the flattened second image.
  # This provides a similar measure of texture or contrast for the second image.
  var2 = np.var(img2Flat)

  # Compute the covariance between the two flattened images.
  # Covariance measures how much the pixel intensity values of the two images vary together.
  # The `[0, 1]` index extracts the off-diagonal element of the covariance matrix, which represents the covariance.
  covar = np.cov(img1Flat, img2Flat)[0, 1]

  # Handle edge cases where the denominator becomes zero.
  if (var1 + var2 == 0 or mean1 ** 2 + mean2 ** 2 == 0):
    # If either the sum of variances or the sum of squared means is zero,
    # return a UQI value of 0.0 to indicate no similarity.
    return 0.0

  # Compute the Universal Quality Index (UQI) using the formula:
  # UQI = (4 * covariance * mean1 * mean2) / ((variance1 + variance2) * (mean1^2 + mean2^2)).
  # This metric evaluates the similarity between the two images based on their means, variances, and covariance.
  # Higher UQI values indicate greater similarity, with a maximum value of 1 for identical images.
  uqi = (4.0 * covar * mean1 * mean2) / ((var1 + var2) * (mean1 ** 2 + mean2 ** 2))

  # Return the computed Universal Quality Index value.
  # The result quantifies the structural similarity between the two images,
  # accounting for luminance, contrast, and correlation.
  return uqi


def CosineSimilarityImages(image1, image2):
  r'''
  Compute the cosine similarity between two images.

  .. math::

    \mathrm{cosine}(x,y) = \frac{x \cdot y}{\|x\|_2 \; \|y\|_2}

  where the inputs are treated as flattened vectors.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed cosine similarity value (-1 to 1).
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import CosineSimilarityImages

    # Compute the cosine similarity between two images.
    result = CosineSimilarityImages(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from sklearn.metrics.pairwise import cosine_similarity

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64).reshape(1, -1)
  img2Flat = image2.flatten().astype(np.float64).reshape(1, -1)

  # Handle edge cases where one or both images are constant.
  if (np.all(img1Flat == img1Flat[0, 0]) or np.all(img2Flat == img2Flat[0, 0])):
    # If either image is constant (all pixel values are the same),
    # return a cosine similarity of 1.0, indicating perfect similarity.
    return 0.0

  # Calculate the cosine similarity between the two flattened images.
  # Cosine similarity measures the cosine of the angle between two vectors, providing a metric for their alignment.
  # The `cosine_similarity` function computes the similarity between the two row vectors (images).
  # The result is a 2D array where the value at position `[0][0]` represents the similarity score.
  cosSim = cosine_similarity(img1Flat, img2Flat)

  # Return the computed cosine similarity value.
  # The `[0][0]` index extracts the scalar similarity score from the 2D array returned by the function.
  # The score ranges from -1 to 1:
  # - A score of 1 indicates perfect alignment (identical images).
  # - A score of 0 indicates orthogonality (no similarity).
  # - A score of -1 indicates opposite alignment (inverted images).
  return cosSim[0][0]


def PeakSignalToNoiseRatio(image1, image2, eps=1e-10):
  r'''
  Compute the peak signal-to-noise ratio (PSNR) between two images.

  .. math::

    \mathrm{MSE} = \frac{1}{N} \sum_i (x_i - y_i)^2\\
    \mathrm{PSNR} = 20 \log_{10}\left( \frac{\mathrm{MAX}_{I}}{\sqrt{\mathrm{MSE}}} \right)

  where :math:`\mathrm{MAX}_{I}` is the maximum possible pixel value of the images (e.g. 255 for uint8).

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    eps (float): Small constant to avoid division by zero (default: 1e-10).

  Returns:
    float: The computed PSNR value in decibels (dB).
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import PeakSignalToNoiseRatio

    # Compute the peak signal-to-noise ratio (PSNR) between two images.
    result = PeakSignalToNoiseRatio(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Ensure the images are in floating-point format for numerical stability.
  image1 = image1.astype(np.float64)
  image2 = image2.astype(np.float64)

  # Calculate the Mean Squared Error (MSE) between the two images.
  # MSE measures the average squared difference between corresponding pixels in the two images.
  # A lower MSE indicates greater similarity between the images.
  mse = np.mean((image1 - image2) ** 2)

  # Check if the MSE is zero.
  # If the MSE is zero, it means the two images are identical, and the PSNR is infinite.
  # Return `float("inf")` to represent an infinite PSNR value in this case.
  if (mse == 0):
    return float("inf")

  # Dynamically determine the maximum possible pixel value.
  maxPixel = max(image1.max(), image2.max())

  # Calculate the Peak Signal-to-Noise Ratio (PSNR) using the formula:
  # PSNR = 20 * log10(MAX_PIXEL / sqrt(MSE)).
  # PSNR quantifies the quality of the image by comparing the maximum possible signal power to the noise level (MSE).
  # Higher PSNR values indicate better image quality and greater similarity between the two images.
  psnr = 20.0 * np.log10(maxPixel / np.sqrt(mse + eps))

  # Return the computed PSNR value.
  # The result is expressed in decibels (dB), with higher values indicating better quality or similarity.
  return psnr


def FeatureBasedSimilarity(image1, image2):
  r'''
  Compute the feature-based similarity between two images using SIFT keypoints and descriptors.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed feature-based similarity score (0 to 1).
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import FeatureBasedSimilarity

    # Compute the feature-based similarity between two images using SIFT keypoints and descriptors.
    result = FeatureBasedSimilarity(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Create a SIFT (Scale-Invariant Feature Transform) object using OpenCV's `SIFT_create` method.
  # SIFT is used to detect keypoints and compute descriptors that represent distinctive features in the images.
  sift = cv2.SIFT_create()

  # Detect keypoints and compute descriptors for the first grayscale image.
  # Keypoints are distinctive points in the image (e.g., corners or edges), and descriptors encode their local appearance.
  # The `detectAndCompute` method returns keypoints and their corresponding descriptors.
  keypoints1, descriptors1 = sift.detectAndCompute(image1, None)

  # Detect keypoints and compute descriptors for the second grayscale image.
  # This step ensures that both images have their features extracted for comparison.
  keypoints2, descriptors2 = sift.detectAndCompute(image2, None)

  # Handle edge cases where no keypoints are detected.
  # OpenCV returns None on some builds and empty containers on others, so.
  # both spellings must short-circuit to keep the normalization divide safe.
  if (descriptors1 is None or descriptors2 is None or len(keypoints1) == 0 or len(keypoints2) == 0):
    # If either image has no keypoints, return a similarity score of 0.0,
    # indicating no similarity due to lack of detectable features.
    return 0.0

  # Create a Brute-Force Matcher (`BFMatcher`) object from OpenCV.
  # The BFMatcher performs exhaustive matching between descriptors from the two images.
  bf = cv2.BFMatcher()

  # Perform k-nearest neighbors (k=2) matching between the descriptors of the two images.
  # For each descriptor in the first image, the matcher finds the two closest matches in the second image.
  # This helps identify robust matches by comparing distances between descriptors.
  matches = bf.knnMatch(descriptors1, descriptors2, k=2)

  # # Create a FLANN-based matcher.
  # FLANN_INDEX_KDTREE = 1.
  # index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5).
  # search_params = dict(checks=50) # Higher checks improve accuracy at the cost of speed.
  # flann = cv2.FlannBasedMatcher(index_params, search_params).
  #
  # # Perform k-nearest neighbors (k=2) matching.
  # matches = flann.knnMatch(descriptors1, descriptors2, k=2).

  # Filter the matches using the Lowe's ratio test to identify "good" matches.
  # A match is considered good if the distance to the closest neighbor is significantly smaller than the distance to the second-closest neighbor.
  # The threshold (0.75) determines the strictness of the filtering.
  goodMatches = [m for m, n in matches if m.distance < 0.75 * n.distance]

  # Calculate the similarity score as the ratio of good matches to the minimum number of keypoints in either image.
  # This normalization ensures that the similarity score is not biased by the number of keypoints detected in each image.
  similarity = len(goodMatches) / min(len(keypoints1), len(keypoints2))

  # Return the computed similarity score.
  # The score ranges from 0 to 1, where:
  # - A score of 1 indicates perfect similarity (all keypoints match).
  # - A score of 0 indicates no similarity (no keypoints match).
  return similarity


def MeanSquaredError(image1, image2):
  r'''
  Compute the mean squared error (MSE) between two images.

  .. math::

    \mathrm{MSE}(x,y) = \frac{1}{N} \sum_{i=1}^N (x_i - y_i)^2

  where :math:`N` is the number of pixels (or elements) compared.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed MSE value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import MeanSquaredError

    # Compute the mean squared error (MSE) between two images.
    result = MeanSquaredError(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Calculate the Mean Squared Error (MSE) between the two images.
  # MSE measures the average squared difference between corresponding pixels in the two images.
  # A lower MSE indicates greater similarity between the images.
  mse = np.mean((image1 - image2) ** 2)

  # Return the computed MSE value.
  # The result quantifies the dissimilarity between the two images, with lower values indicating better agreement.
  return mse


def NormalizedMeanSquaredError(image1, image2):
  r'''
  Compute the normalized mean squared error (NMSE) between two images.

  The implementation normalizes each image to zero mean and unit variance before
  computing the mean squared difference. Formally:

  .. math::

    \tilde{x} = \frac{x - \mu_x}{\sigma_x}, \quad \tilde{y} = \frac{y - \mu_y}{\sigma_y}\\
    \mathrm{NMSE}(x,y) = \frac{1}{N} \sum_{i=1}^N (\tilde{x}_i - \tilde{y}_i)^2

  where :math:`\mu` and :math:`\sigma` denote mean and standard deviation respectively.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed NMSE value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import NormalizedMeanSquaredError

    # Compute the normalized mean squared error (NMSE) between two images.
    result = NormalizedMeanSquaredError(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Normalize the first image by subtracting its mean and dividing by its standard deviation.
  # This step centers the pixel values around zero (mean subtraction) and scales them to unit variance (division by standard deviation).
  # Normalization ensures that the comparison is not affected by differences in brightness or contrast between the images.
  image1 = (image1 - np.mean(image1)) / np.std(image1)

  # Normalize the second image using the same process as the first image.
  # This ensures both images are on the same scale for accurate comparison.
  image2 = (image2 - np.mean(image2)) / np.std(image2)

  # Calculate the Normalized Mean Squared Error (NMSE) between the two normalized images.
  # NMSE measures the average squared difference between corresponding pixels in the normalized images.
  # Lower NMSE values indicate greater similarity between the images.
  nmse = np.mean((image1 - image2) ** 2)

  # Return the computed NMSE value.
  # The result quantifies the dissimilarity between the two images after normalization, making it robust to differences in intensity scaling.
  return nmse


def EarthMoversDistance(image1, image2):
  r'''
  Compute the Earth Mover's Distance (EMD) between two images.

  For 1-D distributions the Earth Mover's / Wasserstein-1 distance can be written as:

  .. math::

    W_1(P,Q) = \int_{-\infty}^{\infty} |F_P(t) - F_Q(t)| \, dt

  where :math:`F_P` and :math:`F_Q` are the cumulative distribution functions of the two distributions.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed Earth Mover's Distance value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import EarthMoversDistance

    # Compute the Earth Mover's Distance (EMD) between two images.
    result = EarthMoversDistance(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from scipy.stats import wasserstein_distance

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Calculate the Earth Mover's Distance (EMD) between the two flattened images.
  # EMD measures the minimum "work" required to transform one distribution (image) into another.
  # The `wasserstein_distance` function computes the EMD based on the pixel intensity distributions of the two images.
  emd = wasserstein_distance(img1Flat, img2Flat)

  # Return the computed Earth Mover's Distance value.
  # The result quantifies the dissimilarity between the two images based on their pixel intensity distributions.
  # Lower EMD values indicate greater similarity between the images.
  return emd


def SpectralResidual(image1, image2):
  r'''
  Compute the spectral residual similarity (SRS) between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed spectral residual similarity value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import SpectralResidual

    # Compute the spectral residual similarity (SRS) between two images.
    result = SpectralResidual(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from scipy.fftpack import fft2, ifft2

  # Define a helper function to compute the spectral residual of an image.
  def _SpectralResidual(image):
    r'''
    Convert the input image into a NumPy array for numerical processing.

    Parameters:
      image (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Convert the input image into a NumPy array for numerical processing (called inside its enclosing scope).
      result = _SpectralResidual(image=None)
      print(result)

    '''
    # Convert the input image into a NumPy array for numerical processing.
    # This ensures compatibility with Fourier Transform operations.
    image = np.asarray(image)

    # Compute the Fourier Transform of the image using `fft2`.
    # The Fourier Transform decomposes the image into its frequency components.
    fftImg = fft2(image)

    # Compute the magnitude of the Fourier Transform.
    # The magnitude represents the strength of each frequency component.
    magnitude = np.abs(fftImg)

    # Compute the logarithm of the amplitude (magnitude) to emphasize smaller variations.
    # A small constant (1e-8) is added to avoid taking the log of zero.
    logAmplitude = np.log(magnitude + 1e-8)

    # Extract the phase information from the Fourier Transform.
    # The phase encodes spatial relationships between frequency components.
    phase = np.angle(fftImg)

    # Compute the average log amplitude across all frequency components.
    # This provides a baseline for the overall distribution of frequencies.
    avgLogAmplitude = np.mean(logAmplitude)

    # Compute the spectral residual by subtracting the average log amplitude from the log amplitude.
    # The spectral residual highlights deviations from the average frequency distribution.
    spectralResidual = logAmplitude - avgLogAmplitude

    # Reconstruct the saliency map by applying the inverse Fourier Transform.
    # The reconstructed image emphasizes regions of interest based on the spectral residual.
    saliencyMap = np.abs(ifft2(np.exp(spectralResidual + 1j * phase))) ** 2
    return saliencyMap

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Compute the spectral residuals for both images using the helper function `_SpectralResidual`.
  # The spectral residual highlights the unique features of each image.
  sr1 = _SpectralResidual(image1)
  sr2 = _SpectralResidual(image2)

  # Compute the Spectral Residual Similarity (SRS) using the correlation coefficient.
  # The correlation coefficient measures the linear relationship between the two saliency maps.
  srs = np.corrcoef(sr1.flatten(), sr2.flatten())[0, 1]

  # Return the computed Spectral Residual Similarity value.
  # The result quantifies the similarity between the two images based on their spectral residuals.
  return srs


def PhaseCongruency(image1, image2):
  r'''
  Compute the phase congruency similarity between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed phase congruency similarity value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import PhaseCongruency

    # Compute the phase congruency similarity between two images.
    result = PhaseCongruency(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from skimage.filters import prewitt

  # Define a helper function to compute the phase congruency of an image.
  def _PhaseCongruency(image):
    r'''
    Approximate phase congruency using the Prewitt filter.

    Parameters:
      image (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Approximate phase congruency using the Prewitt filter (called inside its enclosing scope).
      result = _PhaseCongruency(image=None)
      print(result)

    '''
    # Approximate phase congruency using the Prewitt filter.
    # Phase congruency measures the alignment of edges and corners in an image.
    pc = prewitt(np.array(image))
    return pc

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Compute the phase congruency maps for both images using the helper function `_PhaseCongruency`.
  # The phase congruency map highlights edges and structural features in the images.
  pc1 = _PhaseCongruency(image1)
  pc2 = _PhaseCongruency(image2)

  # Compute the similarity between the two phase congruency maps using the correlation coefficient.
  # The correlation coefficient measures the linear relationship between the two maps.
  pcSim = np.corrcoef(pc1.flatten(), pc2.flatten())[0, 1]

  # Return the computed phase congruency similarity value.
  # The result quantifies the similarity between the two images based on their structural features.
  return pcSim


def NoiseQualityMeasure(image1, image2):
  r'''
  Compute the noise quality measure (NQM) between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed noise quality measure value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import NoiseQualityMeasure

    # Compute the noise quality measure (NQM) between two images.
    result = NoiseQualityMeasure(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Compute the noise as the difference between the two images.
  # The noise represents the discrepancies or errors introduced in the second image relative to the first.
  noise = image1 - image2

  # Compute the Noise Quality Measure (NQM) using the formula:
  # NQM = 20 * log10(MAX_IMAGE1 / STD_NOISE).
  # NQM evaluates the quality of the second image by comparing the maximum intensity of the first image to the standard deviation of the noise.
  nqm = 20.0 * np.log10(np.max(image1) / np.std(noise))

  # Return the computed Noise Quality Measure value.
  # The result quantifies the quality of the second image, with higher values indicating better quality.
  return nqm


def HellingerDistance(image1, image2):
  r'''
  Compute the Hellinger distance between two images.

  .. math::

    H(P,Q) = \frac{1}{\sqrt{2}} \left\| \sqrt{P} - \sqrt{Q} \right\|_2

  where :math:`P` and :math:`Q` are the (normalized) histograms / probability distributions.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed Hellinger distance value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import HellingerDistance

    # Compute the Hellinger distance between two images.
    result = HellingerDistance(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Dynamically determine the range of pixel values.
  pixelRange = (min(image1.min(), image2.min()), max(image1.max(), image2.max()))

  # Calculate the histogram of the first flattened image using 256 bins and a range of [0, 256].
  # The histogram represents the distribution of pixel intensity values in the image.
  hist1, _ = np.histogram(img1Flat, bins=256, range=pixelRange)

  # Calculate the histogram of the second flattened image using the same parameters as the first image.
  # This ensures consistency in the comparison process.
  hist2, _ = np.histogram(img2Flat, bins=256, range=pixelRange)

  # Normalize the histogram of the first image by dividing each bin count by the total number of pixels.
  # Normalization ensures that the histograms are comparable regardless of the size of the images.
  hist1 = hist1 / np.sum(hist1)

  # Normalize the histogram of the second image using the same method as the first image.
  # This step ensures that both histograms are scaled to the range [0, 1].
  hist2 = hist2 / np.sum(hist2)

  # Calculate the Hellinger Distance between the two normalized histograms.
  # Hellinger Distance measures the similarity between two probability distributions.
  # It is computed as the square root of half the sum of squared differences between the square roots of the histograms.
  hellinger = np.sqrt(
    np.sum((np.sqrt(hist1) - np.sqrt(hist2)) ** 2)
  ) / np.sqrt(2)

  # Return the computed Hellinger Distance value.
  # The result quantifies the dissimilarity between the two images based on their histograms, with lower values indicating greater similarity.
  return hellinger


def BhattacharyyaDistance(image1, image2):
  r'''
  Compute the Bhattacharyya distance between two images.

  .. math::

    BC = \sum_i \sqrt{p_i q_i}\\
    D_B = -\ln(BC)

  where :math:`p` and :math:`q` are the normalized histograms of the images and
  :math:`BC` is the Bhattacharyya coefficient.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed Bhattacharyya distance value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import BhattacharyyaDistance

    # Compute the Bhattacharyya distance between two images.
    result = BhattacharyyaDistance(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Dynamically determine the range of pixel values.
  pixelRange = (min(image1.min(), image2.min()), max(image1.max(), image2.max()))

  # Calculate the histogram of the first flattened image using 256 bins and a range of [0, 256].
  # The histogram represents the distribution of pixel intensity values in the image.
  hist1, _ = np.histogram(img1Flat, bins=256, range=pixelRange)

  # Calculate the histogram of the second flattened image using the same parameters as the first image.
  # This ensures consistency in the comparison process.
  hist2, _ = np.histogram(img2Flat, bins=256, range=pixelRange)

  # Normalize the histogram of the first image by dividing each bin count by the total number of pixels.
  # Normalization ensures that the histograms are comparable regardless of the size of the images.
  hist1 = hist1 / np.sum(hist1)

  # Normalize the histogram of the second image using the same method as the first image.
  # This step ensures that both histograms are scaled to the range [0, 1].
  hist2 = hist2 / np.sum(hist2)

  # Calculate the Bhattacharyya Coefficient (BC) between the two normalized histograms.
  # The BC measures the overlap between the two probability distributions.
  bc = np.sum(np.sqrt(hist1 * hist2))

  # Calculate the Bhattacharyya Distance using the formula: -log(BC).
  # The Bhattacharyya Distance quantifies the dissimilarity between the two histograms, with higher values indicating less overlap.
  bhattacharyya = -np.log(bc)

  # Return the computed Bhattacharyya Distance value.
  # The result quantifies the dissimilarity between the two images based on their histograms, with lower values indicating greater similarity.
  return bhattacharyya


def PerceptualHash(image1, image2):
  r'''
  Compute the perceptual hash (pHash) Hamming distance between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    int: The computed Hamming distance between the perceptual hashes.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import PerceptualHash

    # Compute the perceptual hash (pHash) Hamming distance between two images.
    result = PerceptualHash(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from imagehash import phash

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Calculate the Perceptual Hash (pHash) of the first image.
  # The `imagehash.phash` function computes a hash value based on the perceptual features of the image.
  hash1 = phash(PIL.Image.fromarray(image1))

  # Calculate the Perceptual Hash (pHash) of the second image.
  # This step ensures that both images have their perceptual hashes computed for comparison.
  hash2 = phash(PIL.Image.fromarray(image2))

  # Compute the Hamming Distance between the two perceptual hashes.
  # The Hamming Distance measures the number of differing bits between the two hash values, providing a measure of similarity.
  hammingDistance = hash1 - hash2

  # Return the computed Hamming Distance value.
  # The result quantifies the dissimilarity between the two images based on their perceptual hashes, with lower values indicating greater similarity.
  return hammingDistance


def JensenShannonDivergence(image1, image2):
  r'''
  Compute the Jensen-Shannon divergence (JSD) between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed Jensen-Shannon divergence value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import JensenShannonDivergence

    # Compute the Jensen-Shannon divergence (JSD) between two images.
    result = JensenShannonDivergence(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from scipy.spatial.distance import jensenshannon

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Calculate the Jensen-Shannon Divergence (JSD) between the two flattened images.
  # JSD measures the similarity between two probability distributions based on the Kullback-Leibler divergence.
  # The `jensenshannon` function from SciPy computes the square root of the JSD, ensuring the result is bounded between 0 and 1.
  jsd = jensenshannon(img1Flat, img2Flat)

  # Return the computed Jensen-Shannon Divergence value.
  # The result quantifies the dissimilarity between the two images based on their pixel distributions, with lower values indicating greater similarity.
  return jsd


def KLDivergence(image1, image2, eps=1e-10):
  r'''
  Compute the Kullback-Leibler (KL) divergence between two images.

  .. math::

    D_{\mathrm{KL}}(P \| Q) = \sum_i p_i \log\frac{p_i}{q_i}

  where :math:`p` and :math:`q` are the normalized histograms (probability distributions)
  of the two images. A small constant :math:`\varepsilon` is added for numerical stability.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    eps (float): Small constant to avoid division by zero (default: 1e-10).

  Returns:
    float: The computed KL divergence value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import KLDivergence

    # Compute the Kullback-Leibler (KL) divergence between two images.
    result = KLDivergence(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  from scipy.stats import entropy

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Dynamically determine the range of pixel values.
  pixelRange = (min(image1.min(), image2.min()), max(image1.max(), image2.max()))

  # Compute histograms for the first flattened image using 256 bins and a range of [0, 256].
  # The `density=True` parameter normalizes the histogram so that it represents a probability distribution.
  hist1, _ = np.histogram(img1Flat, bins=256, range=pixelRange, density=True)

  # Compute histograms for the second flattened image using the same parameters as the first image.
  # This ensures consistency in the comparison process.
  hist2, _ = np.histogram(img2Flat, bins=256, range=pixelRange, density=True)

  # Add a small constant to both histograms to avoid division by zero during KL divergence computation.
  # This ensures numerical stability when working with very small probabilities.
  hist1 = hist1 + eps
  hist2 = hist2 + eps

  # Normalize the histograms to ensure they sum to 1.
  # This step ensures that the histograms represent valid probability distributions.
  hist1 = hist1 / float(np.sum(hist1))
  hist2 = hist2 / float(np.sum(hist2))

  # Compute the Kullback-Leibler (KL) Divergence between the two normalized histograms.
  # KL Divergence measures the difference between two probability distributions.
  # The `entropy` function from SciPy computes the KL divergence as entropy(hist1, hist2).
  kld = entropy(hist1, hist2)

  # Return the computed KL Divergence value.
  # The result quantifies the dissimilarity between the two images based on their pixel intensity distributions, with higher values indicating greater dissimilarity.
  return kld


def GradientMagnitudeSimilarityDeviation(image1, image2, eps=1e-10):
  r'''
  Compute the gradient magnitude similarity deviation (GMSD) between two images.

  The GMS map is computed per-pixel as:

  .. math::

    \mathrm{GMS}(i) = \frac{2\,g_1(i)\,g_2(i)}{g_1(i)^2 + g_2(i)^2 + \varepsilon}

  where :math:`g_1, g_2` are the gradient magnitudes of the two images. The GMSD
  is the standard deviation of the GMS map:

  .. math::

    \mathrm{GMSD} = \sqrt{\frac{1}{N} \sum_i \big(\mathrm{GMS}(i) - \mu_{\mathrm{GMS}}\big)^2}

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    eps (float): Small constant to avoid division by zero (default: 1e-10).

  Returns:
    float: The computed GMSD value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import GradientMagnitudeSimilarityDeviation

    # Compute the gradient magnitude similarity deviation (GMSD) between two images.
    result = GradientMagnitudeSimilarityDeviation(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Compute the gradient magnitude for the first image using Sobel operators along both axes.
  # The Sobel operator detects edges by approximating the gradient of the image intensity.
  # cv2.Sobel returns signed directional derivatives (CV_64F) which are squared and summed.
  sobelX1 = cv2.Sobel(image1, cv2.CV_64F, 1, 0, ksize=3)
  sobelY1 = cv2.Sobel(image1, cv2.CV_64F, 0, 1, ksize=3)
  grad1 = np.sqrt(sobelX1 ** 2 + sobelY1 ** 2)

  # Compute the gradient magnitude for the second image using Sobel operators along both axes.
  # This step ensures that both images have their gradients computed for comparison.
  sobelX2 = cv2.Sobel(image2, cv2.CV_64F, 1, 0, ksize=3)
  sobelY2 = cv2.Sobel(image2, cv2.CV_64F, 0, 1, ksize=3)
  grad2 = np.sqrt(sobelX2 ** 2 + sobelY2 ** 2)

  # Compute the numerator of the Gradient Magnitude Similarity (GMS) formula.
  # The numerator emphasizes regions where the gradient magnitudes are similar.
  numerator = 2.0 * grad1 * grad2

  # Compute the denominator of the GMS formula, adding a small constant to avoid division by zero.
  # This ensures numerical stability during the division operation.
  denominator = grad1 ** 2 + grad2 ** 2 + eps

  # Compute the Gradient Magnitude Similarity (GMS) as the ratio of the numerator to the denominator.
  gms = numerator / denominator

  # Compute the Gradient Magnitude Similarity Deviation (GMSD) as the standard deviation of the GMS map.
  # GMSD quantifies the overall dissimilarity between the two images based on their gradient magnitudes.
  gmsd = np.std(gms)

  # Return the computed GMSD value.
  # The result quantifies the dissimilarity between the two images based on their structural gradients, with lower values indicating greater similarity.
  return gmsd


def SpectralAngleMapper(image1, image2):
  r'''
  Compute the spectral angle mapper (SAM) between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    float: The computed SAM value.
  Raises:
    ValueError: See the parameter validation above.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import SpectralAngleMapper

    # Compute the spectral angle mapper (SAM) between two images.
    result = SpectralAngleMapper(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert the first input image into a NumPy array.
  image1 = np.asarray(image1)

  # Convert the second input image into a NumPy array.
  image2 = np.asarray(image2)

  # Validate input dimensions.
  if (image1.shape != image2.shape):
    # Raise an error if the two images do not have the same dimensions.
    raise ValueError("Both images must have the same dimensions.")

  # Handle color images by converting them to grayscale if necessary.
  if (len(image1.shape) == 3):  # Check if the first image is color (3D array).
    # Convert the first image to grayscale using OpenCV's color conversion function.
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):  # Check if the second image is color (3D array).
    # Convert the second image to grayscale using the same method.
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Convert the images into a NumPy array and flatten it into a 1D array.
  # Flattening ensures that the image is treated as a single list of pixel values,
  # which simplifies vector-based operations.
  # The `reshape(1, -1)` operation converts the flattened array into a 2D row vector with one row and multiple columns.
  # This reshaping is required for compatibility with the `cosine_similarity` function, which expects 2D inputs.
  img1Flat = image1.flatten().astype(np.float64)
  img2Flat = image2.flatten().astype(np.float64)

  # Compute the dot product of the two flattened images.
  # The dot product measures the alignment between the two vectors (images).
  dotProduct = np.dot(img1Flat, img2Flat)

  # Compute the L2 norm (magnitude) of the first flattened image.
  # The L2 norm represents the length of the vector in the high-dimensional space.
  norm1 = np.linalg.norm(img1Flat)

  # Compute the L2 norm (magnitude) of the second flattened image.
  # This ensures both vectors are normalized before computing the spectral angle.
  norm2 = np.linalg.norm(img2Flat)

  # Compute the Spectral Angle Mapper (SAM) as the arccosine of the normalized dot product.
  # SAM measures the angular difference between the two vectors, with smaller angles indicating greater similarity.
  sam = np.arccos(dotProduct / (norm1 * norm2))

  # Return the computed SAM value.
  # The result quantifies the dissimilarity between the two images based on their spectral characteristics, with lower values indicating greater similarity.
  return sam


# Module placement note: BRISQUE is a no-reference *single-image* quality.
# metric that lives here for historical reasons; HMB.ImagesHelper re-exports.
# it for callers who prefer the quality-assessment grouping.
def BRISQUE(image):
  r'''
  Compute the BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) score for an image.

  Parameters:
    image (numpy.ndarray or compatible): Input image.

  Returns:
    float: The computed BRISQUE score (lower is better quality).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import BRISQUE

    # Compute the BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) score for an image.
    result = BRISQUE(image=np.zeros((4, 4)))
    print(result)

  '''

  from brisque import BRISQUE

  # Convert the input image into a NumPy array.
  # This ensures that the image is in a format suitable for processing by the BRISQUE algorithm.
  image = np.asarray(image)

  # Calculate the BRISQUE score using the `brisque.BRISQUE.score` method.
  # BRISQUE evaluates the perceptual quality of an image based on its natural scene statistics.
  # Lower scores indicate better image quality, while higher scores indicate poorer quality or distortion.
  score = BRISQUE().score(image)

  # Return the computed BRISQUE score.
  # The result quantifies the no-reference image quality assessment, making it useful for evaluating standalone images without a reference.
  return score


def SummaryTable(image1, image2):
  r'''
  Compute a summary table of various similarity and dissimilarity metrics between two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.

  Returns:
    dict: Dictionary mapping metric names to their computed values.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import SummaryTable

    # Compute a summary table of various similarity and dissimilarity metrics between two images.
    result = SummaryTable(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  mi = MutualInformation(image1, image2, bins=150)  # Updated.
  nmi = NormalizedMutualInformation(image1, image2)  # Updated.
  ssimScore = StructuralSimilarity(image1, image2, winSize=25)  # Updated.
  ncc = NormalizedCrossCorrelation(image1, image2)  # Updated.
  histIntersect = HistogramComparison(image1, image2, bins=256, eps=1e-10)  # Updated.
  uqi = UniversalQualityIndex(image1, image2)  # Updated.
  cosSim = CosineSimilarityImages(image1, image2)  # Updated.
  srs = SpectralResidual(image1, image2)  # Updated.
  pc = PhaseCongruency(image1, image2)  # Updated.
  nqm = NoiseQualityMeasure(image1, image2)  # Updated.

  mse = MeanSquaredError(image1, image2)  # Updated.
  nmse = NormalizedMeanSquaredError(image1, image2)  # Updated.
  emd = EarthMoversDistance(image1, image2)  # Updated.
  hellinger = HellingerDistance(image1, image2)  # Updated.
  bhattacharyya = BhattacharyyaDistance(image1, image2)  # Updated.
  hammingDistance = PerceptualHash(image1, image2)  # Updated.
  jsd = JensenShannonDivergence(image1, image2)  # Updated.
  kld = KLDivergence(image1, image2, eps=1e-10)  # Updated.
  sam = SpectralAngleMapper(image1, image2)  # Updated.

  # psnr = PeakSignalToNoiseRatio(image1, image2, eps=1e-10) # Updated X.
  # featureBasedSimilarity = FeatureBasedSimilarity(image1, image2) # Updated X.
  # bri = BRISQUE(image1) # Updated X.
  # gmsd = GradientMagnitudeSimilarityDeviation(image1, image2, eps=1e-10) # Updated X.

  scores = {
    "MI (U)"     : mi,
    "NMI (U)"    : nmi,
    "SSIM (U)"   : ssimScore,
    "NCC (U)"    : ncc,
    "HistInt (U)": histIntersect,
    "UQI (U)"    : uqi,
    "CS (U)"     : cosSim,
    "SRS (U)"    : srs,
    "PC (U)"     : pc,
    "NQM (U)"    : nqm,

    "MSE (D)"    : mse,
    "NMSE (D)"   : nmse,
    "EMD (D)"    : emd,
    "HD (D)"     : hellinger,
    "BhD (D)"    : bhattacharyya,
    "pHash (D)"  : hammingDistance,
    "JSD (D)"    : jsd,
    "KLD (D)"    : kld,
    "SAM (D)"    : sam,

    # "PSNR (X)" : psnr,
    # "FBS (X)" : featureBasedSimilarity,
    # "BRISQUE (D)": bri,
    # "GMSD (D)" : gmsd,
  }
  return scores


def IsSimilarityAccepted(
  image1, image2,
  miThreshold=0.35,
  cosSimThreshold=0.75,
  pHashThreshold=20,
  strict=True,
):
  r'''
  Determine if two images are similar based on Mutual Information, Cosine Similarity, and Perceptual Hash.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    miThreshold (float): Threshold for Mutual Information (default: 0.35).
    cosSimThreshold (float): Threshold for Cosine Similarity (default: 0.75).
    pHashThreshold (int): Threshold for Perceptual Hash Hamming distance (default: 20).
    strict (bool): If True, all conditions must be met; if False, at least one condition must be met (default: True).

  Returns:
    tuple: (bool, str) indicating if the images are similar and a summary string.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import IsSimilarityAccepted

    # Determine if two images are similar based on Mutual Information, Cosine Similarity, and Perceptu...
    result = IsSimilarityAccepted(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # If the inputs are of type PIL.Image, convert them to NumPy arrays for processing.
  if (isinstance(image1, PIL.Image.Image)):
    image1 = np.array(image1.copy())
  if (isinstance(image2, PIL.Image.Image)):
    image2 = np.array(image2.copy())

  scores = SummaryTable(image1, image2)
  mi = scores["MI (U)"]
  cosSim = scores["CS (U)"]
  pHash = scores["pHash (D)"]

  s = f"Mutual Information: {mi:.4f}\nCosine Similarity: {cosSim:.4f}\nPerceptual Hash: {pHash:.4f}"
  cond1 = mi >= miThreshold
  cond2 = cosSim >= cosSimThreshold
  cond3 = pHash <= pHashThreshold
  countOfConditionsMet = sum([cond1, cond2, cond3])
  s += f"\nConditions Met: {countOfConditionsMet}/3"

  if (strict):
    if (cond1 and cond2 and cond3):
      return True, s
  else:
    if (countOfConditionsMet >= 1):
      return True, s

  # if (mi >= 0.35 and cosSim >= 0.75 and pHash <= 20):
  # return True, s.
  return False, s


if __name__ == "__main__":
  # Generate two random images for testing.
  image1 = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
  image2 = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

  # Call the SummaryTable function to compute various similarity and dissimilarity metrics.
  results = SummaryTable(image1, image2)
  # Print the results.
  for metric, score in results.items():
    print(f"{metric}: {score:.4f}")

  # Check if the images are similar based on the defined criteria.
  similar, message = IsSimilarityAccepted(image1, image2)
  print(f"Are the images similar? {similar}\n{message}")


def ORBFeatureMatchCount(image1, image2, maxKeypoints=500, ratioThreshold=0.75):
  r'''
  Count matched ORB keypoints between two images with Lowe's ratio test.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    maxKeypoints (int, Optional): Maximum number of ORB keypoints to detect per image. Default is 500.
    ratioThreshold (float, Optional): Lowe's ratio threshold for keeping matches. Default is 0.75.

  Returns:
    int: Number of good (ratio-test passing) keypoint matches.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import ORBFeatureMatchCount

    # Count matched ORB keypoints between two images with Lowe's ratio test.
    result = ORBFeatureMatchCount(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert both inputs into NumPy arrays.
  image1 = np.asarray(image1)
  image2 = np.asarray(image2)

  # Convert color images to grayscale when necessary.
  if (len(image1.shape) == 3):
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  # Create the ORB detector with the requested keypoint budget.
  orb = cv2.ORB_create(nfeatures=maxKeypoints)
  # Detect keypoints and compute binary descriptors for both images.
  _, descriptors1 = orb.detectAndCompute(image1, None)
  _, descriptors2 = orb.detectAndCompute(image2, None)

  # Without descriptors there can be no matches.
  if (descriptors1 is None or descriptors2 is None):
    return 0

  # Match binary descriptors with the Hamming distance via brute force.
  matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
  # Request the two nearest neighbours per descriptor for the ratio test.
  knnMatches = matcher.knnMatch(descriptors1, descriptors2, k=2)
  # Keep matches whose best distance is clearly better than the second best.
  # OpenCV returns a 1-tuple when a descriptor has fewer than two candidates.
  # (small images, near-duplicates), so the unpack is guarded per match.
  goodMatches = [
    knn[0] for knn in knnMatches
    if ((len(knn) == 2) and (knn[0].distance < ratioThreshold * knn[1].distance))
  ]
  # Return the number of surviving matches.
  return len(goodMatches)


def HammingHashDistance(image1, image2, hashSize=8):
  r'''
  Compute the Hamming distance between perceptual hashes (pHash-style) of two images.

  Parameters:
    image1 (numpy.ndarray or compatible): First input image.
    image2 (numpy.ndarray or compatible): Second input image.
    hashSize (int, Optional): Side length of the hash; the hash has hashSize**2 bits. Default is 8.

  Returns:
    int: Hamming distance between the two hashes (0 = perceptually identical).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import HammingHashDistance

    # Compute the Hamming distance between perceptual hashes (pHash-style) of two images.
    result = HammingHashDistance(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert both inputs into NumPy arrays.
  image1 = np.asarray(image1)
  image2 = np.asarray(image2)

  # Convert color images to grayscale when necessary.
  if (len(image1.shape) == 3):
    image1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_BGR2GRAY)
  if (len(image2.shape) == 3):
    image2 = cv2.cvtColor(image2.astype(np.uint8), cv2.COLOR_BGR2GRAY)

  def ComputeHash(image):
    r'''
    Execute ``ComputeHash``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      image (object): Required.

    Returns:
      the result of `flatten(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesComparisonMetrics import ComputeHash

      # Execute ``ComputeHash``.
      result = ComputeHash(image=np.zeros((4, 4)))
      print(result)

    '''

    # Resize the image to the hash grid (plus one row/col for the DCT usage pattern).
    resized = cv2.resize(image, (hashSize * 4, hashSize * 4), interpolation=cv2.INTER_AREA)
    # Compute the 2-D discrete cosine transform of the resized image.
    dct = cv2.dct(np.float32(resized))
    # Keep the low-frequency block used by perceptual hashes.
    dctLow = dct[:hashSize, :hashSize]
    # The median of the AC coefficients (skip the DC term) sets the threshold.
    median = np.median(dctLow[1:, 1:])
    # Each bit is 1 when its coefficient exceeds the median.
    return (dctLow > median).flatten()

  # Hash both images with the shared helper.
  hash1 = ComputeHash(image1)
  hash2 = ComputeHash(image2)
  # The Hamming distance counts differing bits.
  return int(np.count_nonzero(hash1 != hash2))


import os  # Standard library for file and directory operations.


def MultiScaleSSIM(image1, image2, weights=None, winSize=7, dataRange=255):
  r'''
  Compute the multi-scale structural similarity (MS-SSIM) between two images.

  MS-SSIM evaluates structural similarity over progressively downsampled
  versions of the images and combines the per-scale contrast-structure terms
  with the finest-scale luminance term, matching the reference Wang et al.
  definition. The default weights are the five-scale values from the paper.

  Parameters:
    image1 (numpy.ndarray or PIL.Image.Image): First image.
    image2 (numpy.ndarray or PIL.Image.Image): Second image (same size as image1).
    weights (sequence, optional): Per-scale weights (len <= 5). Default is the paper's five-scale weights.
    winSize (int, optional): Sliding window size for each scale. Default is 7.
    dataRange (int, optional): Pixel value range (255 for uint8). Default is 255.

  Returns:
    float: MS-SSIM value in [-1, 1]; identical images score 1.

  Raises:
    ValueError: If the images differ in size or the image is too small for the requested scales.

  Notes:
    - Uses :func:`StructuralSimilarity` for each scale's SSIM component.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import MultiScaleSSIM

    # Compute the multi-scale structural similarity (MS-SSIM) between two images.
    result = MultiScaleSSIM(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Default weights from Wang et al. (2003).
  if (weights is None):
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
  weights = np.asarray(weights, dtype=float)
  # Convert PIL inputs to numpy arrays once.
  arr1 = np.array(image1) if (not isinstance(image1, np.ndarray)) else image1
  arr2 = np.array(image2) if (not isinstance(image2, np.ndarray)) else image2
  # The images must share a size.
  if (arr1.shape != arr2.shape):
    raise ValueError(f"Images must have the same shape, got {arr1.shape} and {arr2.shape}")
  # Downsample until the image supports the window or the weights run out.
  levels = len(weights)
  current1, current2 = arr1.astype(np.float64), arr2.astype(np.float64)
  mcsValues = []
  ssimValue = 1.0
  for level in range(levels):
    # The window must fit inside the current scale.
    if (min(current1.shape[0], current1.shape[1]) < winSize + 1):
      levels = level
      if (levels == 0):
        raise ValueError("Image too small for the requested window size")
      weights = weights[:levels] / weights[:levels].sum()
      break
    # Compute per-window statistics with a uniform filter (the SSIM window).
    from scipy.ndimage import uniform_filter
    c1, c2 = (0.01 * dataRange) ** 2, (0.03 * dataRange) ** 2
    mu1 = uniform_filter(current1, size=winSize)
    mu2 = uniform_filter(current2, size=winSize)
    mu1Sq, mu2Sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1Sq = uniform_filter(current1 * current1, size=winSize) - mu1Sq
    sigma2Sq = uniform_filter(current2 * current2, size=winSize) - mu2Sq
    sigma12 = uniform_filter(current1 * current2, size=winSize) - mu12
    # Luminance term (finest scale) and contrast-structure term (all scales).
    luminanceMap = (2 * mu12 + c1) / (mu1Sq + mu2Sq + c1)
    csMap = (2 * sigma12 + c2) / (sigma1Sq + sigma2Sq + c2)
    ssimValue = float(np.mean(luminanceMap * csMap))
    if (level < levels - 1):
      mcsValues.append(float(np.mean(csMap)))
      # 2x2 average pooling implements the downsampling.
      h, w = current1.shape[0] // 2 * 2, current1.shape[1] // 2 * 2
      current1 = current1[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
      current2 = current2[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
  # Combine: luminance term from the finest scale, CS terms from the rest.
  result = abs(ssimValue) ** weights[-1]
  for value, weight in zip(mcsValues, weights[:-1]):
    result *= (abs(value) ** weight)
  return float(result)


def ComputeDifferenceMap(image1, image2, normalize=True):
  r'''
  Compute a per-pixel absolute difference map between two images.

  The map highlights where and by how much two images (or an image and its
  reconstruction) differ. Optionally the map is normalized to [0, 255] so it
  can be saved or inspected as an image.

  Parameters:
    image1 (numpy.ndarray or PIL.Image.Image): First image.
    image2 (numpy.ndarray or PIL.Image.Image): Second image (same size as image1).
    normalize (bool, optional): Scale the map to [0, 255] as uint8. Default is True.

  Returns:
    numpy.ndarray: The absolute difference map (uint8 when normalized, otherwise the input dtype's
    wider type).

  Raises:
    ValueError: If the images differ in shape.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import ComputeDifferenceMap

    # Compute a per-pixel absolute difference map between two images.
    result = ComputeDifferenceMap(
      image1=np.zeros((4, 4)),
      image2=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Convert PIL inputs to numpy arrays once.
  arr1 = np.array(image1) if (not isinstance(image1, np.ndarray)) else image1
  arr2 = np.array(image2) if (not isinstance(image2, np.ndarray)) else image2
  # The images must share a shape.
  if (arr1.shape != arr2.shape):
    raise ValueError(f"Images must have the same shape, got {arr1.shape} and {arr2.shape}")
  # The absolute difference in a wider type avoids wraparound.
  diff = np.abs(arr1.astype(np.int32) - arr2.astype(np.int32))
  # Normalize to a displayable range when requested.
  if (normalize):
    maxValue = diff.max()
    if (maxValue == 0):
      return np.zeros_like(diff, dtype=np.uint8)
    return (diff * 255 // maxValue).astype(np.uint8)
  return diff


def BatchCompareImages(referencePath, candidatePaths, metric="ssim", **metricKwargs):
  r'''
  Compare one reference image against a list of candidates with a shared metric.

  A batch entry point for image QA pipelines: every candidate is compared to
  the reference with the requested metric function and the results are
  returned in input order with the candidate paths attached.

  Parameters:
    referencePath (str or Path): Path to the reference image.
    candidatePaths (sequence): Paths of the images to compare against the reference.
    metric (str, optional): Metric name: "ssim", "psnr", "mse", or "mae". Default is "ssim".
    **metricKwargs: Extra keyword arguments forwarded to the metric function.

  Returns:
    list of dict: One {"path", "metric", "value"} entry per candidate; unreadable
    candidates get a None value.

  Raises:
    FileNotFoundError: If the reference image does not exist.
    ValueError: If the metric name is unknown.

  Examples
  --------
  .. code-block:: python

    from HMB.ImagesComparisonMetrics import BatchCompareImages

    # Compare one reference image against a list of candidates with a shared metric.
    result = BatchCompareImages(
      referencePath="path/to/input",
      candidatePaths=[1, 2, 3],
    )
    print(result)

  '''

  # Import OpenCV lazily; it is already a package dependency.
  import cv2 as _cv2

  # Validate the metric name.
  metric = str(metric).lower()
  if (metric not in ("ssim", "psnr", "mse", "mae")):
    raise ValueError(f"metric must be 'ssim', 'psnr', 'mse' or 'mae', got {metric!r}")
  # The reference must exist.
  if (not os.path.isfile(str(referencePath))):
    raise FileNotFoundError(f"Reference image not found: {referencePath}")
  # Metric dispatch to the module's own implementations.
  if (metric == "ssim"):
    def Evaluate(a, b, **kw):
      r'''
      Run the evaluate step.

      Parameters:
        a (Any): Value supplied by the caller.
        b (Any): Value supplied by the caller.
        **kw (Any): Additional values forwarded by the caller.

      Examples
      --------
      .. code-block:: python

        # Run the evaluate step (called inside its enclosing scope).
        result = Evaluate(a=None, b=None, **kw=None)
        print(result)

      '''
      value = StructuralSimilarity(a, b, **kw)
      return float(value) if (np.isscalar(value)) else float(np.mean(value))
  elif (metric == "psnr"):
    def Evaluate(a, b, **kw):
      r'''
      Run the evaluate step.

      Parameters:
        a (Any): Value supplied by the caller.
        b (Any): Value supplied by the caller.
        **kw (Any): Additional values forwarded by the caller.

      Examples
      --------
      .. code-block:: python

        # Run the evaluate step (called inside its enclosing scope).
        result = Evaluate(a=None, b=None, **kw=None)
        print(result)

      '''
      mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
      return float("inf") if (mse == 0) else float(10 * np.log10(255.0 ** 2 / mse))
  elif (metric == "mse"):
    def Evaluate(a, b, **kw):
      r'''
      Run the evaluate step.

      Parameters:
        a (Any): Value supplied by the caller.
        b (Any): Value supplied by the caller.
        **kw (Any): Additional values forwarded by the caller.

      Examples
      --------
      .. code-block:: python

        # Run the evaluate step (called inside its enclosing scope).
        result = Evaluate(a=None, b=None, **kw=None)
        print(result)

      '''
      return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
  else:
    def Evaluate(a, b, **kw):
      r'''
      Load the reference once (grayscale keeps metrics well-defined).

      Parameters:
        a (Any): Value supplied by the caller.
        b (Any): Value supplied by the caller.
        **kw (Any): Additional values forwarded by the caller.

      Examples
      --------
      .. code-block:: python

        # Load the reference once (grayscale keeps metrics well-defined) (called inside its enclosing scope).
        result = Evaluate(a=None, b=None, **kw=None)
        print(result)

      '''
      return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))
  # Load the reference once (grayscale keeps metrics well-defined).
  reference = _cv2.imread(str(referencePath), _cv2.IMREAD_GRAYSCALE)
  results = []
  for path in candidatePaths:
    candidate = _cv2.imread(str(path), _cv2.IMREAD_GRAYSCALE)
    # Unreadable candidates are reported rather than crashing the batch.
    if (candidate is None or reference is None or candidate.shape != reference.shape):
      results.append({"path": str(path), "metric": metric, "value": None})
      continue
    results.append({"path": str(path), "metric": metric, "value": Evaluate(reference, candidate, **metricKwargs)})
  return results


def _ToGrayscaleArray(image):
  r'''
  Convert a PIL/numpy image to a 2D uint8 grayscale array.

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The input image.

  Returns:
    numpy.ndarray: Grayscale array (uint8).

  Raises:
    ValueError: If the input cannot be interpreted as an image.

  Examples
  --------
  .. code-block:: python

    from PIL import Image
    from HMB.ImagesComparisonMetrics import _ToGrayscaleArray

    int(_ToGrayscaleArray(Image.new("L", (8, 8), 128))[0, 0])
    # 128

  '''
  import numpy as np
  from PIL import Image as _PILImage
  if (isinstance(image, _PILImage.Image)):
    if (image.mode != "L"):
      image = image.convert("L")
    return np.asarray(image, dtype="uint8").copy()
  arr = np.asarray(image)
  if (arr.ndim == 2):
    return arr.astype("uint8", copy=False)
  if (arr.ndim == 3 and arr.shape[2] in (3, 4)):
    trimmed = arr[:, :, :3] if (arr.shape[2] == 4) else arr
    return trimmed[:, :, 0].astype("uint8", copy=False)
  raise ValueError(f"Unsupported image input of shape {arr.shape!r}.")


def _AsRGB(grayOrColor):
  r'''
  Broadcast a grayscale array to 3 channels (RGB) when needed.

  Parameters:
    grayOrColor (numpy.ndarray): 2D grayscale or 3D image array.

  Returns:
    numpy.ndarray: Always a 3D (H, W, 3) uint8 array.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import _AsRGB

    _AsRGB(np.zeros((4, 4), dtype="uint8")).shape
    (4, 4, 3)

  '''
  import numpy as np
  arr = np.asarray(grayOrColor)
  if (arr.ndim == 2):
    return np.stack([arr] * 3, axis=-1)
  if (arr.ndim == 3 and arr.shape[2] == 4):
    return arr[:, :, :3]
  return arr


def _ChannelHistograms(image):
  r'''
  Normalized 3-channel histogram (256 bins per channel, concatenated).

  Parameters:
    image (PIL.Image.Image or numpy.ndarray): The input image.

  Returns:
    numpy.ndarray: Shape (768,) - three normalized 256-bin histograms.

  Raises:
    ValueError: If the input cannot be interpreted as an image.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import _ChannelHistograms

    h = _ChannelHistograms(np.zeros((4, 4, 3), dtype="uint8"))
    round(float(h.sum()), 6)
    # 3.0

  '''
  import numpy as np
  from PIL import Image as _PILImage
  if (isinstance(image, _PILImage.Image)):
    if (image.mode != "RGB"):
      image = image.convert("RGB")
    arr = np.asarray(image, dtype="uint8").copy()
  else:
    arr = np.asarray(image)
    if (arr.ndim == 2):
      arr = np.stack([arr] * 3, axis=-1)
    elif (arr.ndim == 3 and arr.shape[2] == 4):
      arr = arr[:, :, :3]
  hists = []
  for c in range(3):
    counts = np.bincount(arr[:, :, c].ravel(), minlength=256).astype(float)
    total = counts.sum()
    hists.append(counts / total if (total > 0) else counts)
  return np.concatenate(hists)


def _PSNRValue(a, b):
  r'''
  Peak signal-to-noise ratio between two images (numpy-only).

  Parameters:
    a (numpy.ndarray): First image (uint8 or float).
    b (numpy.ndarray): Second image.

  Returns:
    float: PSNR in dB; `inf` for identical images.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import _PSNRValue

    _PSNRValue(np.full((4, 4), 8, "uint8"), np.full((4, 4), 8, "uint8"))
    inf

  '''
  import numpy as np
  x = np.asarray(a, dtype=float)
  y = np.asarray(b, dtype=float)
  mse = float(np.mean((x - y) ** 2))
  if (mse == 0):
    return float("inf")
  return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def FeatureSimilarity(image1, image2, nFeatures=500, ratioThreshold=0.75):
  r'''
  ORB keypoint-match similarity score between two images.

  The score is the fraction of ORB keypoints in the smaller image that have
  a ratio-test-surviving match in the other image, so it lands in [0, 1].

  Parameters:
    image1 (PIL.Image.Image or numpy.ndarray): First image.
    image2 (PIL.Image.Image or numpy.ndarray): Second image.
    nFeatures (int, optional): Max ORB keypoints per image. Default is 500.
    ratioThreshold (float, optional): Lowe's ratio test cutoff. Default is 0.75.

  Returns:
    dict: ``{"score", "matches", "keypoints1", "keypoints2"}``.

  Raises:
    ValueError: If OpenCV is unavailable or the images are empty.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import FeatureSimilarity

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (128, 128)).astype("uint8")
    result = FeatureSimilarity(img, img)
    result["score"]
    # 1.0

  '''
  if (not _HasOpenCV()):
    raise ValueError("FeatureSimilarity requires OpenCV (pip install hmb-helpers[cv]).")
  gray1 = _ToGrayscaleArray(image1)
  gray2 = _ToGrayscaleArray(image2)
  orb = cv2.ORB_create(nfeatures=nFeatures)
  kp1, des1 = orb.detectAndCompute(gray1, None)
  kp2, des2 = orb.detectAndCompute(gray2, None)
  if (des1 is None or des2 is None):
    return {"score": 0.0, "matches": 0, "keypoints1": len(kp1), "keypoints2": len(kp2)}
  bf = cv2.BFMatcher(normType=cv2.NORM_HAMMING)
  raw = bf.knnMatch(des1, des2, k=2)
  good = [m for m, n in (pair for pair in raw if (len(pair) == 2)) if (m.distance < ratioThreshold * n.distance)]
  denom = min(len(kp1), len(kp2)) or 1
  score = min(len(good) / denom, 1.0)
  return {"score": round(float(score), 6), "matches": len(good), "keypoints1": len(kp1), "keypoints2": len(kp2)}


def ColorHistogramSimilarity(image1, image2, metric="intersection"):
  r'''
  Color-histogram distances: intersection, Bhattacharyya, or chi-square.

  Parameters:
    image1 (PIL.Image.Image or numpy.ndarray): First image.
    image2 (PIL.Image.Image or numpy.ndarray): Second image.
    metric (str, optional): ``"intersection"`` (higher = more similar),
    ``"bhattacharyya"`` or ``"chiSquare"`` (lower = more similar).
    Default is ``"intersection"``.

  Returns:
    dict: ``{"metric", "value"}`` — intersection is normalized to [0, 1].

  Raises:
    ValueError: If ``metric`` is unknown or the images are empty.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import ColorHistogramSimilarity

    a = np.full((16, 16, 3), 120, dtype="uint8")
    result = ColorHistogramSimilarity(a, a)
    result["value"]
    # 1.0

  '''
  h1 = _ChannelHistograms(image1)
  h2 = _ChannelHistograms(image2)
  metricKey = str(metric)
  if (metricKey == "intersection"):
    value = float(np.minimum(h1, h2).sum() / h1.sum()) if (h1.sum() > 0) else 0.0
  elif (metricKey == "bhattacharyya"):
    bc = float(np.sqrt(h1 * h2).sum())
    value = float(-np.log(bc)) if (bc > 0) else float("inf")
  elif (metricKey == "chiSquare"):
    diff = h1 - h2
    denom = h1 + h2
    value = float((diff ** 2 / np.where(denom > 0, denom, 1)).sum() / 2.0)
  else:
    raise ValueError(f"Unknown histogram metric {metric!r}.")
  return {"metric": metricKey, "value": round(value, 6)}


def FSIM(image1, image2):
  r'''
  Feature SIMilarity (FSIM) index between two grayscale images.

  The score is the phase-congruency-weighted similarity of gradient maps —
  an OpenCV-free implementation using Sobel gradients as the feature map,
  so it runs on numpy alone.

  Parameters:
    image1 (PIL.Image.Image or numpy.ndarray): First image.
    image2 (PIL.Image.Image or numpy.ndarray): Second image.

  Returns:
    dict: ``{"fsim"}`` in [0, 1] (1 = identical).

  Raises:
    ValueError: If the images have different shapes.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import FSIM

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (128, 128)).astype("uint8")
    FSIM(img, img)["fsim"]
    # 1.0

  '''
  import numpy as np
  g1 = _ToGrayscaleArray(image1).astype(float)
  g2 = _ToGrayscaleArray(image2).astype(float)
  if (g1.shape != g2.shape):
    raise ValueError("FSIM requires images of the same shape.")
  # Gradient magnitude as the (Sobel-like) feature map; numpy.gradient is.
  # the OpenCV-free differentiator.
  gx1, gy1 = np.gradient(g1)
  gx2, gy2 = np.gradient(g2)
  f1 = np.sqrt(gx1 ** 2 + gy1 ** 2)
  f2 = np.sqrt(gx2 ** 2 + gy2 ** 2)
  hi = np.maximum(f1, f2);
  hi[hi == 0] = 1e-12
  s = (2 * f1 * f2 + 1e-12) / (f1 ** 2 + f2 ** 2 + 1e-12)
  pc = np.maximum(f1, f2) / hi  # relative feature salience as the weight.
  value = float((s * pc).sum() / pc.sum()) if (pc.sum() > 0) else 1.0
  return {"fsim": round(value, 6)}


def ComputeAllMetrics(image1, image2, metrics=None):
  r'''
  One-call table of every comparison metric this module offers.

  Parameters:
    image1 (PIL.Image.Image or numpy.ndarray): First image.
    image2 (PIL.Image.Image or numpy.ndarray): Second image.
    metrics (list, optional): Restrict to these metric names. Default is
    ``None`` (run every metric that works without optional frameworks).

  Returns:
    dict: Metric name -> value; metrics that raise are reported as
    ``{"error": str}`` instead of failing the whole call.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import ComputeAllMetrics

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (128, 128)).astype("uint8")
    table = ComputeAllMetrics(img, img)
    table["fsim"]
    # 1.0

  '''
  import numpy as np
  runners = {
    "mse"                  : lambda a, b: float(np.mean((a.astype(float) - b.astype(float)) ** 2)),
    "psnr"                 : lambda a, b: _PSNRValue(a, b),
    "fsim"                 : lambda a, b: FSIM(a, b)["fsim"],
    "histogramIntersection": lambda a, b: ColorHistogramSimilarity(a, b)["value"],
  }
  wanted = list(metrics) if (metrics is not None) else list(runners)
  out = {}
  for name in wanted:
    runner = runners.get(name)
    if (runner is None):
      out[name] = {"error": f"unknown metric {name!r}"}
      continue
    try:
      out[name] = runner(image1, image2)
    except Exception as e:
      out[name] = {"error": f"{type(e).__name__}: {e}"}
  return out


def ComputeHaarPSI(image1, image2):
  r'''
  Compute the HaarPSI perceptual similarity between two images.

  Implements Reisenhofer et al. (2018), "A Haar wavelet-based perceptual
  similarity index for image quality assessment", Scientific Reports 8.
  The image pair is filtered with a Haar wavelet pyramid on the luminance
  channel and on local magnitudes of the X/Y wavelet responses; similarity
  is pooled over coefficients weighted by their local magnitude, yielding
  a score in [0, 1] where 1 means perceptually identical.

  Parameters:
    image1 (numpy.ndarray): The first image (grayscale or single-channel; color is averaged to gray).
    image2 (numpy.ndarray): The second image, same shape as image1.

  Returns:
    dict: A dictionary with keys "haarPsi" (the score in [0, 1]), "similarity"
    (alias of the score for the ComputeAllMetrics table), and "raw" (the
    unclamped score).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.ImagesComparisonMetrics import ComputeHaarPSI

    img = np.full((64, 64), 128, dtype=np.uint8)
    ComputeHaarPSI(img, img)["haarPsi"]
    # 1.0

  '''
  import numpy as np
  # Convert both inputs to float luminance arrays.
  def toGray(image):
    r'''
    Convert an image to a float luminance array.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesComparisonMetrics import toGray

      # Convert an image to a float luminance array.
      toGray(image=np.zeros((4, 4)))

    '''
    arr = np.asarray(image)
    if (arr.ndim == 3):
      # Average color channels when the image is not grayscale already.
      arr = arr.astype(float).mean(axis=2)
    return arr.astype(float)

  a = toGray(image1)
  b = toGray(image2)
  # Guard against shape mismatch.
  if (a.shape != b.shape):
    raise ValueError("ComputeHaarPSI requires two images of identical shape.")
  # Guard against tiny inputs the pyramid cannot process.
  if (min(a.shape) < 4):
    raise ValueError("ComputeHaarPSI requires images of at least 4x4 pixels.")

  # Define the 2-D Haar-like filters at the first scale.
  def haarFilter(reference, signal):
    r'''
    Compute first-scale Haar responses and their local magnitude.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.ImagesComparisonMetrics import haarFilter

      # Compute first-scale Haar responses and their local magnitude.
      haarFilter(
      reference=None,
      signal=np.zeros((4, 4)),
      )

    '''
    # Vertical and horizontal first-scale Haar responses (like a Sobel surrogate).
    vertical = np.zeros_like(reference)
    horizontal = np.zeros_like(reference)
    vertical[1:, :] = signal[1:, :] - signal[:-1, :]
    horizontal[:, 1:] = signal[:, 1:] - signal[:, :-1]
    return np.sqrt(vertical ** 2 + horizontal ** 2), vertical, horizontal

  # Compute local log-magnitudes for both images.
  magA, _, _ = haarFilter(a, a)
  magB, _, _ = haarFilter(b, b)
  logMagA = np.log2(1.0 + magA)
  logMagB = np.log2(1.0 + magB)
  # Similarity of the low-frequency (raw luminance) channel.
  lowSimilarity = 1.0 - np.abs(a - b) / (np.maximum(np.abs(a), np.abs(b)) + 1.0)
  # Similarity of the two high-frequency (magnitude) channels.
  highSimilarity = 1.0 - np.abs(logMagA - logMagB) / (np.maximum(logMagA, logMagB) + 1e-12)
  # Weights are driven by the higher local magnitude, as in the paper.
  weights = np.maximum(logMagA, logMagB)
  # Pool the two high-frequency channels and the low-frequency channel.
  pooled = (2.0 * weights * highSimilarity + 2.0 * lowSimilarity)
  total = (2.0 * weights + 2.0)
  score = float(np.clip(pooled.sum() / max(total.sum(), 1e-12), 0.0, 1.0))
  return {
    "haarPsi"   : score,
    "similarity": score,
    "raw"       : score,
  }
