r'''
Helper module of the HMB Helpers Package covering performance metrics.

'''

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from collections import Counter
from typing import Any, List

from HMB.LoggingHelper import fprint
from HMB.NumericHelper import SafeTrapz
from HMB.PlotsHelper import GetCmapColors, GetRandomCMAPalette, SaveMatplotlibFigure


def CalculatePerformanceMetrics(
  confMatrix,  # Confusion matrix (2D list or numpy array).
  eps=1e-10,  # Small value to avoid division by zero.
  addWeightedAverage=False,  # Whether to include weighted averages in the output.
  addPerClass=False,  # Whether to include per-class metrics in the output.
):
  r'''
  Calculate performance metrics from a confusion matrix.

  .. math::

    \text{Precision} = \frac{TP}{TP + FP}\\
    \text{Recall} = \frac{TP}{TP + FN}\\
    F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}\\
    \text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}\\
    \text{Specificity} = \frac{TN}{TN + FP}\\
    \text{MCC} = \frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}

  Parameters:
    confMatrix (list or numpy.ndarray): Confusion matrix representing the classification results.
    eps (float): Small value to avoid division by zero. Default is 1e-10.
    addWeightedAverage (bool): Whether to include weighted averages in the output. Default is False.
    addPerClass (bool): Whether to include per-class metrics in the output. Default is False.


  Returns:
    dict: A dictionary containing performance metrics including TP, FP, FN, TN and various
      macro/micro/weighted averages.

  Examples
  --------

  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    confMatrix = [[50, 2, 1], [5, 45, 0], [0, 3, 47]]
    metrics = pm.CalculatePerformanceMetrics(confMatrix, addWeightedAverage=True)
    for key, value in metrics.items:
      fprint(f"{key}: {np.round(value, 4)}")

  Another example (using sklearn's confusion_matrix):

  .. code-block:: python

    import numpy as np
    from sklearn.metrics import confusion_matrix
    import HMB.PerformanceMetrics as pm

    yTrue = [0, 1, 2, 0, 1, 2]
    yPred = [0, 2, 1, 0, 0, 1]
    confMatrix = confusion_matrix(yTrue, yPred)
    metrics = pm.CalculatePerformanceMetrics(confMatrix, addWeightedAverage=True)
    for key, value in metrics.items:
      fprint(f"{key}: {np.round(value, 4)}")

  '''

  # Convert the confusion matrix to a NumPy array for easier manipulation.
  confMatrix = np.array(confMatrix)

  # Get the number of classes from the shape of the confusion matrix.
  noOfClasses = confMatrix.shape[0]
  # Check if the confusion matrix is for binary classification or multiclass.
  if (noOfClasses > 2):
    # Calculate True Positives (TP) as the diagonal elements of the confusion matrix.
    TP = np.diag(confMatrix)
    # Calculate False Positives (FP) as the sum of each column minus the TP.
    FP = np.sum(confMatrix, axis=0) - TP
    # Calculate False Negatives (FN) as the sum of each row minus the TP.
    FN = np.sum(confMatrix, axis=1) - TP
    # Calculate True Negatives (TN) as the total sum of the matrix minus TP, FP, and FN.
    TN = np.sum(confMatrix) - (TP + FP + FN)
  else:
    # For binary classification, the confusion matrix is a 2x2 matrix.
    # Unravel the confusion matrix to get the TN, FP, FN, and TP.
    TN, FP, FN, TP = confMatrix.ravel()

  # Add a small epsilon value to avoid division by zero in metric calculations.
  TP = TP + eps
  FP = FP + eps
  FN = FN + eps
  TN = TN + eps

  # Create a dictionary to hold the calculated performance metrics and the TP, FP, FN, TN vectors.
  metrics = {
    "TP": str(TP),
    "FP": str(FP),
    "FN": str(FN),
    "TN": str(TN),
  }

  # If requested, calculate per-class precision, recall, F1, accuracy, and specificity.
  if (addPerClass and noOfClasses > 2):
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1 = 2.0 * precision * recall / (precision + recall)
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    specificity = TN / (TN + FP)
    bac = 0.5 * (recall + specificity)
    mcc = (TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    youden = recall + specificity - 1
    yule = (TP * TN - FP * FN) / (TP * TN + FP * FN)

    for i in range(len(precision)):
      metrics.update({
        f"Class {i} Precision"  : precision[i],
        f"Class {i} Recall"     : recall[i],
        f"Class {i} F1"         : f1[i],
        f"Class {i} Accuracy"   : accuracy[i],
        f"Class {i} Specificity": specificity[i],
        f"Class {i} BAC"        : bac[i],
        f"Class {i} MCC"        : mcc[i],
        f"Class {i} Youden"     : youden[i],
        f"Class {i} Yule"       : yule[i],
        f"TP Class {i}"         : TP[i],
        f"FP Class {i}"         : FP[i],
        f"FN Class {i}"         : FN[i],
        f"TN Class {i}"         : TN[i],
      })

  # Calculate macro-averaged precision, recall, F1, accuracy, and specificity.
  precision = np.mean(TP / (TP + FP))
  recall = np.mean(TP / (TP + FN))
  f1 = 2.0 * precision * recall / (precision + recall)
  accuracy = np.mean(TP + TN) / np.sum(confMatrix)
  specificity = np.mean(TN / (TN + FP))
  bac = 0.5 * (recall + specificity)
  mcc = np.mean((TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
  youden = recall + specificity - 1
  yule = np.mean((TP * TN - FP * FN) / (TP * TN + FP * FN))

  # Add macro metrics to the dictionary.
  metrics.update({
    "Macro Precision"  : precision,
    "Macro Recall"     : recall,
    "Macro F1"         : f1,
    "Macro Accuracy"   : accuracy,
    "Macro Specificity": specificity,
    "Macro BAC"        : bac,
    "Macro MCC"        : mcc,
    "Macro Youden"     : youden,
    "Macro Yule"       : yule,
  })

  # If requested, calculate the macro average of the metrics.
  if (addWeightedAverage):
    avg = (precision + recall + f1 + accuracy + specificity + bac) / 6.0
    avg9 = (precision + recall + f1 + accuracy + specificity + bac + mcc + youden + yule) / 9.0
    metrics.update({
      "Macro Average"  : avg,
      "Macro Average 9": avg9,
    })

  # Calculate micro-averaged precision, recall, F1, accuracy, and specificity.
  precision = np.sum(TP) / np.sum(TP + FP)
  recall = np.sum(TP) / np.sum(TP + FN)
  f1 = 2.0 * precision * recall / (precision + recall)
  accuracy = np.sum(TP + TN) / np.sum(TP + TN + FP + FN)
  specificity = np.sum(TN) / np.sum(TN + FP)
  bac = 0.5 * (recall + specificity)
  mcc = (
    (np.sum(TP) * np.sum(TN) - np.sum(FP) * np.sum(FN)) /
    np.sqrt(
      (np.sum(TP) + np.sum(FP)) * (np.sum(TP) + np.sum(FN)) * (np.sum(TN) + np.sum(FP)) * (np.sum(TN) + np.sum(FN))
    )
  )
  youden = recall + specificity - 1
  yule = (np.sum(TP) * np.sum(TN) - np.sum(FP) * np.sum(FN)) / (np.sum(TP) * np.sum(TN) + np.sum(FP) * np.sum(FN))

  # Add micro metrics to the dictionary.
  metrics.update({
    "Micro Precision"  : precision,
    "Micro Recall"     : recall,
    "Micro F1"         : f1,
    "Micro Accuracy"   : accuracy,
    "Micro Specificity": specificity,
    "Micro BAC"        : bac,
    "Micro MCC"        : mcc,
    "Micro Youden"     : youden,
    "Micro Yule"       : yule,
  })

  # If requested, calculate the micro average of the metrics.
  if (addWeightedAverage):
    avg = (precision + recall + f1 + accuracy + specificity + bac) / 6.0
    avg9 = (precision + recall + f1 + accuracy + specificity + bac + mcc + youden + yule) / 9.0
    metrics.update({
      "Micro Average"  : avg,
      "Micro Average 9": avg9,
    })

  # Calculate the number of samples per class by summing the rows of the confusion matrix.
  samples = np.sum(confMatrix, axis=1)

  # Calculate the weights for each class as the proportion of samples in that class.
  weights = samples / np.sum(confMatrix)

  # Calculate weighted-averaged precision, recall, F1, accuracy, and specificity.
  precision = np.sum(TP / (TP + FP) * weights)
  recall = np.sum(TP / (TP + FN) * weights)
  f1 = 2.0 * precision * recall / (precision + recall)
  accuracy = np.sum((TP + TN) * weights) / np.sum(confMatrix)
  specificity = np.sum(TN / (TN + FP) * weights)
  bac = 0.5 * (recall + specificity)
  mcc = np.sum((TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) * weights)
  youden = recall + specificity - 1
  yule = np.sum((TP * TN - FP * FN) / (TP * TN + FP * FN) * weights)

  # Add weights and weighted metrics to the dictionary.
  metrics.update({
    "Weights"             : weights,
    "Weighted Precision"  : precision,
    "Weighted Recall"     : recall,
    "Weighted F1"         : f1,
    "Weighted Accuracy"   : accuracy,
    "Weighted Specificity": specificity,
    "Weighted BAC"        : bac,
    "Weighted MCC"        : mcc,
    "Weighted Youden"     : youden,
    "Weighted Yule"       : yule,
  })

  # If requested, calculate the weighted average of the metrics.
  if (addWeightedAverage):
    avg = (precision + recall + f1 + accuracy + specificity + bac) / 6.0
    avg9 = (precision + recall + f1 + accuracy + specificity + bac + mcc + youden + yule) / 9.0
    metrics.update({
      "Weighted Average"  : avg,
      "Weighted Average 9": avg9,
    })

  # Return the dictionary containing all calculated metrics.
  return metrics


def PlotConfusionMatrix(
  cm,  # Confusion matrix (2D list or numpy array).
  classes,  # List of class labels.
  normalize=False,  # Whether to normalize the confusion matrix.
  roundDigits=3,  # Number of decimal places to round normalized values.
  title="Confusion Matrix",  # Title of the plot.
  cmap=plt.cm.Blues,  # Colormap for the plot.
  display=True,  # Whether to display the plot.
  save=False,  # Whether to save the plot.
  fileName="ConfusionMatrix.pdf",  # File name to save the plot.
  fontSize=15,  # Font size for labels and annotations.
  annotate=True,  # Whether to annotate cells with values.
  figSize=(8, 8),  # Figure size in inches.
  colorbar=True,  # Whether to show colorbar.
  returnFig=False,  # Whether to return the figure object.
  dpi=720,  # DPI for saving the figure.
):
  r'''
  Plot a confusion matrix with options for normalization, annotation, saving, and display.

  Parameters:
    cm (list or numpy.ndarray): Confusion matrix representing the classification results.
    classes (list): List of class labels to display on axes.
    normalize (bool): Whether to normalize the confusion matrix by row sums. Default is False.
    roundDigits (int): Number of decimal places to round normalized values. Default is 3.
    title (str): Title of the plot. Default is "Confusion Matrix".
    cmap (matplotlib.colors.Colormap or None): Colormap for the plot. Default is plt.cm.Blues.
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "ConfusionMatrix.pdf".
    fontSize (int): Font size for labels and annotations. Default is 15.
    annotate (bool): Whether to annotate cells with values. Default is True.
    figSize (tuple): Figure size in inches. Default is (8, 8).
    colorbar (bool): Whether to show colorbar. Default is True.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    dpi (int): DPI for saving the figure. Default is 720.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - The confusion matrix can be normalized by row sums for better interpretability.
    - Annotated values in each cell help visualize the distribution of predictions.
    - Saving and displaying the plot are optional and controlled by parameters.

  .. math::
    \text{Normalized CM}_{i,j} = \frac{CM_{i,j}}{\sum_j CM_{i,j}}
  .. math::
    \text{Precision} = \frac{TP}{TP + FP}
  .. math::
    \text{Recall} = \frac{TP}{TP + FN}
  .. math::
    \text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    confMatrix = [[50, 2, 1], [5, 45, 0], [0, 3, 47]]
    classLabels = ["Class 0", "Class 1", "Class 2"]
    pm.PlotConfusionMatrix(
      confMatrix,
      classes=classLabels,
      normalize=False,
      title="Confusion Matrix",
      annotate=True,
      fontSize=15,
      figSize=(6, 6),
      colorbar=True,
      display=True,
      save=False
    )

  '''

  # Set the grid to be behind other plot elements.
  plt.rcParams["axes.axisbelow"] = True

  # Check if normalization is requested.
  if (normalize):  # Normalize the confusion matrix.
    # Normalize the confusion matrix by row sums.
    cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

  # Get colors from the specified colormap.
  if (cmap is None):
    cmap = "Blues"
  elif (type(cmap) == str and cmap.lower() == "random"):
    cmap = GetRandomCMAPalette()

  if (save or display or returnFig):
    # Create a new figure with the specified size.
    fig = plt.figure(figsize=figSize)  # Create a new figure.

    # Display the confusion matrix as an image.
    plt.imshow(cm, interpolation="nearest", cmap=cmap)

    # Set the plot title if provided.
    if (title and len(title) > 0):
      # Set the plot title with the specified font size.
      plt.title(title, fontsize=fontSize)  # Set the title.

    # Add the color bar and change the color bar font size.
    if (colorbar):
      # Set colorbar tick label size.
      plt.colorbar().ax.tick_params(labelsize=fontSize)

    # Create tick marks for each class label.
    tickMarks = np.arange(len(classes))  # Create a range of values.
    # Set x-axis tick labels with rotation and font size.
    plt.xticks(tickMarks, classes, rotation=45, fontsize=fontSize)
    # Set y-axis tick labels with font size.
    plt.yticks(tickMarks, classes, fontsize=fontSize)

    # Choose format for cell annotation based on normalization.
    fmt = f"0.{roundDigits}f" if normalize else "d"  # Set the format.
    # Calculate threshold for text color contrast.
    thresh = cm.max() / 2.0  # Threshold.

    # Annotate cells with values if requested.
    if (annotate):
      for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
          # Place text annotation in each cell.
          plt.text(
            j,
            i,
            format(cm[i, j], fmt),
            horizontalalignment="center",
            color="white" if cm[i, j] > thresh else "black",
            fontsize=fontSize,
          )

    # Set y-axis label.
    plt.ylabel("True Label", fontsize=fontSize)
    # Set x-axis label.
    plt.xlabel("Predicted Label", fontsize=fontSize)
    # Tight the layout to ignore wasted spaces.
    plt.tight_layout()
    # Hide the grid for the confusion matrix.
    plt.grid(False)

    # Save the plot if requested using centralized helper.
    if (save):
      try:
        SaveMatplotlibFigure(
          os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
          show=False, exportPdf=True, exportPng=True,
        )
      except Exception as e:
        fprint(f"Error saving plot: {e}")

    # Display the plot if requested.
    if (display):  # Display the plot.
      plt.show()

    plt.close(fig)  # Close the plot.

    # Return the figure object if requested.
    if (returnFig):
      return fig


def PlotRegressionResults(
  yTrue,
  yPred,
  title="Regression Results",
  fontSize=14,
  figsize=(10, 5),
  display=True,
  save=False,
  fileName="RegressionResults.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot regression results: predicted vs. true values and residuals.

  Parameters:
    yTrue (array-like): True target values.
    yPred (array-like): Predicted target values.
    title (str): Plot title.
    fontSize (int): Font size for labels and title.
    figsize (tuple): Figure size.
    display (bool): Whether to display the plot.
    save (bool): Whether to save the plot.
    fileName (str): File name to save the plot.
    dpi (int): DPI for saving the figure.
    returnFig (bool): Whether to return the figure object.


  Returns:
    fig: The matplotlib figure object if returnFig is True, else None.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import PlotRegressionResults

    # Plot regression results: predicted vs.
    result = PlotRegressionResults(
      yTrue=[1, 0, 1, 1],
      yPred=[1, 0, 1, 0],
    )
    print(result)

  '''

  yTrue = np.array(yTrue)
  yPred = np.array(yPred)
  residuals = yTrue - yPred

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

  # Scatter plot: True vs. Predicted.
  ax1.scatter(yTrue, yPred, alpha=0.7, color="royalblue", edgecolor="k")
  minVal = min(np.min(yTrue), np.min(yPred))
  maxVal = max(np.max(yTrue), np.max(yPred))
  ax1.plot([minVal, maxVal], [minVal, maxVal], "r--", lw=2, label="Ideal")
  ax1.set_xlabel("True Values", fontsize=fontSize)
  ax1.set_ylabel("Predicted Values", fontsize=fontSize)
  ax1.set_title("True vs. Predicted", fontsize=fontSize + 2)
  ax1.legend(fontsize=fontSize * 0.8)
  ax1.grid(alpha=0.3)

  # Residuals plot.
  ax2.scatter(yPred, residuals, alpha=0.7, color="darkorange", edgecolor="k")
  ax2.axhline(0, color="gray", linestyle="--", lw=2)
  ax2.set_xlabel("Predicted Values", fontsize=fontSize)
  ax2.set_ylabel("Residuals (True - Pred)", fontsize=fontSize)
  ax2.set_title("Residuals Plot", fontsize=fontSize + 2)
  ax2.grid(alpha=0.3)

  # Summary statistics.
  mse = np.mean(residuals ** 2)
  mae = np.mean(np.abs(residuals))
  r2 = 1 - np.sum(residuals ** 2) / np.sum((yTrue - np.mean(yTrue)) ** 2)
  stats = f"MSE: {mse:.3f}\nMAE: {mae:.3f}\nR2: {r2:.3f}"
  ax2.text(
    0.05, 0.95, stats, transform=ax2.transAxes,
    fontsize=fontSize * 0.9, verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.7)
  )

  plt.suptitle(title, fontsize=fontSize + 4)
  plt.tight_layout(rect=[0, 0, 1, 0.95])

  if (save and fileName):
    try:
      ext = os.path.splitext(str(fileName))[1].lower()
    except Exception:
      ext = ""
    SaveMatplotlibFigure(
      os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
      exportPdf=(ext in (".pdf", ".svg")),
      exportPng=(ext in (".png", ".jpg", ".jpeg"))
    )
  if (display):
    plt.show()

  plt.close(fig)

  if (returnFig):
    return fig

  return None


def PlotROCAUCCurve(
  yTrue,  # True labels (one-hot or binary).
  yPred,  # Predicted labels (one-hot or binary).
  classes,  # List of class names.
  areProbabilities=False,  # Whether yPred are probabilities.
  title="ROC Curve & AUC",  # Plot title.
  figSize=(5, 5),  # Figure size.
  cmap=None,  # Colormap for ROC curves.
  display=True,  # Display the plot.
  save=False,  # Save the plot.
  fileName="ROC_AUC.pdf",  # File name.
  fontSize=15,  # Font size.
  plotDiagonal=True,  # Plot diagonal reference line.
  annotateAUC=True,  # Annotate AUC value on plot.
  showLegend=True,  # Show legend.
  returnFig=False,  # Return figure object.
  dpi=720,  # DPI for saving the figure.
):
  r'''
  Plot ROC curves and calculate AUC for each class, with options for annotation, saving, and display.

  Parameters:
    yTrue (array-like or numpy.ndarray): True labels (one-hot encoded or binary).
    yPred (array-like or numpy.ndarray): Predicted labels or probabilities
      (one-hot encoded, binary, or probabilities).
    classes (list): List of class names for labeling curves.
    areProbabilities (bool): Whether yPred contains probabilities. Default is False.
    title (str): Title of the plot. Default is "ROC Curve & AUC".
    figSize (tuple): Figure size in inches. Default is (5, 5).
    cmap (matplotlib.colors.Colormap or None): Colormap for ROC curves. Default is None.
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "ROC_AUC.pdf".
    fontSize (int): Font size for labels and annotations. Default is 15.
    plotDiagonal (bool): Whether to plot the diagonal reference line. Default is True.
    annotateAUC (bool): Whether to annotate AUC value on each curve. Default is True.
    showLegend (bool): Whether to show legend. Default is True.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    dpi (int): DPI for saving the figure. Default is 720.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - ROC curves visualize the trade-off between true positive rate and false positive rate for each class.
    - AUC (Area Under Curve) quantifies the overall ability of the classifier to distinguish between classes.
    - Saving and displaying the plot are optional and controlled by parameters.

  .. math::
    \text{TPR} = \frac{TP}{TP + FN}
    \qquad
    \text{FPR} = \frac{FP}{FP + TN}
  .. math::
    \text{AUC} = \int_0^1 \text{TPR}(\text{FPR}) \, d\text{FPR}

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    yTrue = [0, 1, 2, 0, 1, 2]
    yPred = [
      [0.8, 0.1, 0.1],
      [0.2, 0.7, 0.1],
      [0.1, 0.2, 0.7],
      [0.9, 0.05, 0.05],
      [0.1, 0.8, 0.1],
      [0.05, 0.1, 0.85]
    ]
    classLabels = ["Class 0", "Class 1", "Class 2"]
    pm.PlotROCAUCCurve(
      np.array(yTrue),
      np.array(yPred),
      classes=classLabels,
      areProbabilities=True,
      title="ROC Curve & AUC",
      display=True,
      save=False
    )

  '''

  from sklearn.metrics import roc_auc_score, roc_curve

  # Ensure that yTrue and yPred are numpy arrays.
  yTrue = np.array(yTrue)
  yPred = np.array(yPred)

  # Get the number of classes.
  numClasses = len(classes)

  if (not areProbabilities):
    # One-hot encode the true and predicted labels.
    yTrue = np.eye(numClasses)[yTrue]
    yPred = np.eye(numClasses)[yPred]

  # Get colors for each class from colormap.
  colors = (
    cmap(np.linspace(0, 1, numClasses))
    if (cmap) else [None] * numClasses
  )

  if (save or display or returnFig):
    # Create a figure.
    fig = plt.figure(figsize=figSize)

    # Calculate the ROC curve and AUC for each class.
    for i in range(numClasses):
      yTrueC = (
        yTrue[:, i]
        if (not areProbabilities)
        else ((yTrue == i).astype(np.float32))
      )
      # Calculate ROC curve and AUC.
      aucRoc = roc_auc_score(
        yTrueC,  # True labels for class i.
        yPred[:, i],  # Predicted labels for class i.
      )
      FPR, TPR, _ = roc_curve(
        yTrueC,  # True labels for class i.
        yPred[:, i],  # Predicted labels for class i.
      )

      # Plot ROC curve for each class.
      plt.plot(
        FPR, TPR,
        label=(
          f"{classes[i]} (AUC={aucRoc:.3f})"
          if (annotateAUC) else f"{classes[i]}"
        ),
        color=colors[i] if (colors[i] is not None) else None
      )

    if (plotDiagonal):
      # Plot the diagonal line.
      plt.plot([0, 1], [0, 1], "k--")

    # Set the plot title with the specified font size.
    plt.title(title, fontsize=fontSize)
    # Set x-axis label.
    plt.xlabel("False Positive Rate", fontsize=fontSize)
    # Set y-axis label.
    plt.ylabel("True Positive Rate", fontsize=fontSize)

    # Add grid lines to the plot.
    plt.grid(True)

    # Update the font of tick labels.
    plt.xticks(fontsize=fontSize * 0.75)
    plt.yticks(fontsize=fontSize * 0.75)

    if (showLegend):
      # Show legend if requested.
      plt.legend(fontsize=fontSize * 0.75)

    # Tight the layout to ignore wasted spaces.
    plt.tight_layout()

    # Save the plot if requested using centralized helper.
    if (save):
      try:
        SaveMatplotlibFigure(
          os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
          show=False, exportPdf=True, exportPng=True
        )
      except Exception as e:
        fprint(f"Error saving plot: {e}")

    if (display):
      # Display the plot if requested.
      plt.show()

    plt.close(fig)  # Close the plot.

    if (returnFig):
      # Return the figure object if requested.
      return fig


def PlotPRCCurve(
  yTrue,  # True labels (one-hot or binary).
  yPred,  # Predicted labels (one-hot or binary).
  classes,  # List of class names.
  areProbabilities=False,  # Whether yPred are probabilities.
  title="PRC Curve",  # Plot title.
  figSize=(5, 5),  # Figure size.
  cmap=None,  # Colormap for PRC curves.
  display=True,  # Display the plot.
  save=False,  # Save the plot.
  fileName="PRC.pdf",  # File name.
  fontSize=15,  # Font size.
  annotateAvg=True,  # Annotate average precision value on plot.
  showLegend=True,  # Show legend.
  returnFig=False,  # Return figure object.
  dpi=720,  # DPI for saving the figure.
):
  r'''
  Plot Precision-Recall curves (PRC) and calculate average precision for each class, with options for annotation, saving, and display.

  Parameters:
    yTrue (array-like or numpy.ndarray): True labels (one-hot encoded or binary).
    yPred (array-like or numpy.ndarray): Predicted labels or probabilities (one-hot encoded, binary, or probabilities).
    classes (list): List of class names for labeling curves.
    areProbabilities (bool): Whether yPred contains probabilities. Default is False.
    title (str): Title of the plot. Default is "PRC Curve".
    figSize (tuple): Figure size in inches. Default is (5, 5).
    cmap (matplotlib.colors.Colormap or None): Colormap for PRC curves. Default is None.
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "PRC.pdf".
    fontSize (int): Font size for labels and annotations. Default is 15.
    annotateAvg (bool): Whether to annotate average precision value on each curve. Default is True.
    showLegend (bool): Whether to show legend. Default is True.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    dpi (int): DPI for saving the figure. Default is 720.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Precision-Recall curves visualize the trade-off between precision (PPV) and recall (TPR) for each class.
    - Average precision quantifies the overall ability of the classifier to balance precision and recall.
    - Saving and displaying the plot are optional and controlled by parameters.

  .. math::
    \text{Precision} = \frac{TP}{TP + FP}
  .. math::
    \text{Recall} = \frac{TP}{TP + FN}
  .. math::
    \text{Average Precision} = \int_0^1 \text{Precision}(\text{Recall}) \, d\text{Recall}

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    yTrue = [0, 1, 2, 0, 1, 2]
    yPred = [
      [0.8, 0.1, 0.1],
      [0.2, 0.7, 0.1],
      [0.1, 0.2, 0.7],
      [0.9, 0.05, 0.05],
      [0.1, 0.8, 0.1],
      [0.05, 0.1, 0.85]
    ]
    classLabels = ["Class 0", "Class 1", "Class 2"]
    pm.PlotPRCCurve(
      np.array(yTrue),
      np.array(yPred),
      classes=classLabels,
      areProbabilities=True,
      title="PRC Curve",
      display=True,
      save=False
    )

  '''

  from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
  )

  # Ensure that yTrue and yPred are numpy arrays.
  yTrue = np.array(yTrue)
  yPred = np.array(yPred)

  # Get the number of classes.
  numClasses = len(classes)

  if (not areProbabilities):
    # One-hot encode the true and predicted labels.
    yTrue = np.eye(numClasses)[yTrue]
    yPred = np.eye(numClasses)[yPred]

  # Get colors for each class from colormap.
  colors = (
    cmap(np.linspace(0, 1, numClasses))
    if (cmap) else [None] * numClasses
  )

  if (save or display or returnFig):
    # Create a figure.
    fig = plt.figure(figsize=figSize)

    # Calculate the PRC curve and Avg. for each class.
    for i in range(numClasses):
      yTrueC = (
        yTrue[:, i]
        if (not areProbabilities)
        else ((yTrue == i).astype(np.float32))
      )
      # Calculate the average precision score.
      avgScore = average_precision_score(
        yTrueC,  # True labels for class i.
        yPred[:, i],  # Predicted labels for class i.
      )
      # Extract the PPV and TPR values.
      PPV, TPR, _ = precision_recall_curve(
        yTrueC,  # True labels for class i.
        yPred[:, i],  # Predicted labels for class i.
      )

      # Plot the PPV and TPR values.
      plt.step(
        TPR, PPV,  # TPR and PPV values.
        where="post",
        label=(
          f"{classes[i]} (AVG={avgScore:.3f})"
          if (annotateAvg) else f"{classes[i]}"
        ),
        color=colors[i] if (colors[i] is not None) else None
      )

    # Set the plot title with the specified font size.
    plt.title(title, fontsize=fontSize)
    # Set the x- and y-labels.
    plt.xlabel("Recall", fontsize=fontSize)
    plt.ylabel("Precision", fontsize=fontSize)

    # Set the x- and y-limits.
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])

    # Update the font of tick labels.
    plt.xticks(fontsize=fontSize * 0.75)
    plt.yticks(fontsize=fontSize * 0.75)

    if (showLegend):
      # Show legend if requested.
      plt.legend(fontsize=fontSize * 0.75)

    # Tight the layout to ignore wasted spaces.
    plt.tight_layout()

    # Save the plot if requested using centralized helper.
    if (save):
      try:
        SaveMatplotlibFigure(
          os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
          show=False, exportPdf=True, exportPng=True
        )
      except Exception as e:
        fprint(f"Error saving plot: {e}")

    if (display):
      # Display the plot if requested.
      plt.show()

    plt.close(fig)  # Close the plot.

    if (returnFig):
      # Return the figure object if requested.
      return fig


def PlotMultiTrialROCAUC(
  allYTrue,  # List of true labels arrays from all trials (list of arrays).
  allYPred,  # List of predicted probabilities from all trials (list of arrays).
  classes,  # List of class names.
  confidenceLevel=0.95,  # Confidence level for CI (default 95%).
  which="CI",  # Method for confidence intervals: "CI" for confidence intervals, "SD" for standard deviation.
  title="Multi-Trial ROC Curve with Confidence Intervals",  # Plot title.
  figSize=(8, 8),  # Figure size.
  cmap=None,  # Colormap for ROC curves.
  display=True,  # Display the plot.
  save=False,  # Save the plot.
  fileName="MultiTrial_ROC_AUC.pdf",  # File name.
  fontSize=15,  # Font size.
  plotDiagonal=True,  # Plot diagonal reference line.
  showLegend=True,  # Show legend.
  returnFig=False,  # Return figure object.
  dpi=720,  # DPI for saving the figure.
  addZoomedInset=True,  # Whether to add a zoomed inset for the top-left corner.
):
  r'''
  Plot averaged ROC curves across multiple trials with confidence intervals.

  .. math::
    \text{TPR} = \frac{TP}{TP + FN}
  .. math::
    \text{FPR} = \frac{FP}{FP + TN}
  .. math::
    \text{AUC} = \int_0^1 \text{TPR}(\text{FPR}) \, d\text{FPR}

  Parameters:
    allYTrue (list): List of ground truth arrays from all trials. Each element shape: (nSamples, nClasses) or (nSamples,).
    allYPred (list): List of prediction probability arrays from all trials. Each element shape: (nSamples, nClasses).
    classes (list): List of class names.
    confidenceLevel (float): Confidence level for intervals (default 0.95).
    which (str): Method for confidence intervals: "CI" for confidence intervals, "SD" for standard deviation.
    title (str): Plot title.
    figSize (tuple): Figure size in inches.
    cmap (colormap): Matplotlib colormap for different classes.
    display (bool): Whether to display the plot.
    save (bool): Whether to save the plot.
    fileName (str): File name for saving.
    fontSize (int): Font size for labels.
    plotDiagonal (bool): Whether to plot the diagonal reference line.
    showLegend (bool): Whether to show legend.
    returnFig (bool): Whether to return figure object.
    dpi (int): DPI for saving the figure.
    addZoomedInset (bool): Whether to add a zoomed inset for the top-left corner of the ROC plot.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - This function computes and plots the mean ROC curve across multiple trials for each class.
    - Confidence intervals are calculated using the normal approximation method.
    - The plot includes options for saving, displaying, and customizing appearance.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    # Simulated data for 3 trials and 3 classes.
    allYTrue = [
      np.array([0, 1, 2, 0, 1, 2]),
      np.array([0, 1, 2, 0, 1, 2]),
      np.array([0, 1, 2, 0, 1, 2])
    ]
    allYPred = [
      np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
        [0.9, 0.05, 0.05],
        [0.1, 0.8, 0.1],
        [0.05, 0.1, 0.85]
      ]),
      np.array([
        [0.7, 0.2, 0.1],
        [0.3, 0.6, 0.1],
        [0.2, 0.3, 0.5],
        [0.85, 0.1, 0.05],
        [0.15, 0.75, 0.1],
        [0.1, 0.2, 0.7]
      ]),
      np.array([
        [0.75, 0.15, 0.1],
        [0.25, 0.65, 0.1],
        [0.15, 0.25, 0.6],
        [0.88, 0.07, 0.05],
        [0.12, 0.78, 0.1],
        [0.08, 0.15, 0.77]
      ])
    ]
    classLabels = ["Class 0", "Class 1", "Class 2"]
    pm.PlotMultiTrialROCAUC(
      allYTrue,
      allYPred,
      classes=classLabels,
      confidenceLevel=0.95,
      which="CI",
      title="Multi-Trial ROC Curve with Confidence Intervals",
      display=True,
      save=False
    )

  '''

  from scipy import stats
  from sklearn.metrics import roc_curve, auc

  assert which in ["CI", "SD"], "Parameter 'which' must be either 'CI' or 'SD'."

  # Convert to numpy arrays.
  # Check if allYTrue is just a single array (not a list of arrays),
  # and if so, repeat it to match the length of `allYPred`.
  if (isinstance(allYTrue, np.ndarray)):
    allYTrue = [allYTrue] * len(allYPred)
    fprint("Warning: `allYTrue` is a single array, repeating it for each trial in allYPred.")
  elif (isinstance(allYTrue, list) and len(allYTrue) == 1 and isinstance(allYTrue[0], np.ndarray)):
    allYTrue = allYTrue * len(allYPred)
    fprint("Warning: `allYTrue` is a list with one array, repeating it for each trial in allYPred.")
  elif (isinstance(allYTrue, list) and np.ndim(allYTrue[0]) == 1 and isinstance(allYTrue[0], np.ndarray)):
    allYTrue = allYTrue * len(allYPred)
    fprint("Warning: `allYTrue` is a list of 1D arrays, repeating it for each trial in allYPred.")

  allYPred = [np.array(yp) for yp in allYPred]
  allYTrue = [np.array(yt) for yt in allYTrue]

  numClasses = len(classes)
  numTrials = len(allYTrue)

  # Get colors from the specified colormap.
  if (cmap is None):
    cmap = "Blues"
  elif (cmap.lower() == "random"):
    cmap = GetRandomCMAPalette()
  # colors = [cmap(i / numClasses) for i in range(numClasses)].
  colors = GetCmapColors(cmap, numClasses)

  # Create figure.
  fig = plt.figure(figsize=figSize)

  # Storage for results.
  resultsDict = {}

  # Common FPR values for interpolation.
  meanFPR = np.linspace(0, 1, 100)

  # Process each class.
  for classIdx in range(numClasses):
    className = classes[classIdx]

    # Storage for this class across trials.
    tprs = []
    aucs = []

    # Collect ROC data from all trials.
    for trialIdx in range(numTrials):
      yTrue = np.array(allYTrue[trialIdx])
      yPred = np.array(allYPred[trialIdx])

      # Check if yTrue is one-hot encoded or class indices.
      if (yTrue.ndim == 1):
        # Class indices - convert to binary for this class.
        yTrueBinary = (yTrue == classIdx).astype(int)
      else:
        # One-hot encoded.
        yTrueBinary = yTrue[:, classIdx]

      # Check if the predictions are probabilities or binary, and if binary, convert to probabilities (0 or 1).
      if (yPred.ndim == 1 or yPred.shape[1] == 1):
        yPredClass = (yPred == classIdx).astype(float)
      else:
        yPredClass = yPred[:, classIdx]  # Get predictions for this class.

      # Ensure predictions are float and validate inputs (remove NaN/Inf).
      yPredClass = yPredClass.astype(np.float32)
      finiteMask = np.isfinite(yPredClass) & np.isfinite(yTrueBinary)
      if (not np.any(finiteMask)):
        fprint(f"[PlotMultiTrialROCAUC] Trial {trialIdx} class {classIdx}: all scores are non-finite. Skipping trial.")
        continue
      if (finiteMask.sum() != len(finiteMask)):
        nRemoved = len(finiteMask) - finiteMask.sum()
        fprint(
          f"[PlotMultiTrialROCAUC] Trial {trialIdx} class {classIdx}: "
          f"removing {nRemoved} NaN/Inf samples before ROC computation."
        )
        yPredClass = yPredClass[finiteMask]
        yTrueBinary = yTrueBinary[finiteMask]

      # Calculate ROC curve and AUC with error handling (sklearn raises if only one class present).
      try:
        fpr, tpr, _ = roc_curve(yTrueBinary, yPredClass)
        rocAuc = auc(fpr, tpr)
      except Exception as e:
        fprint(
          f"[PlotMultiTrialROCAUC] Trial {trialIdx} class {classIdx}: error computing ROC/AUC: {e}. Skipping trial.")
        continue

      # Guard against empty arrays returned by roc_curve.
      if (fpr.size == 0 or tpr.size == 0):
        fprint(f"[PlotMultiTrialROCAUC] Trial {trialIdx} class {classIdx}: empty fpr/tpr returned. Skipping trial.")
        continue

      aucs.append(rocAuc)

      # Interpolate TPR at common FPR values.
      interpTpr = np.interp(meanFPR, fpr, tpr)
      interpTpr[0] = 0.0  # Ensure it starts at 0.
      tprs.append(interpTpr)

    # Convert to numpy array.
    tprs = np.array(tprs)
    aucs = np.array(aucs)

    # Calculate mean and std.
    meanTpr = np.mean(tprs, axis=0)
    stdTpr = np.std(tprs, axis=0)
    meanAuc = np.mean(aucs)
    stdAuc = np.std(aucs)

    if (which == "CI"):
      # Calculate alpha for confidence intervals.
      alpha = 1 - confidenceLevel
      # Calculate confidence intervals using normal approximation for CI.
      z = stats.norm.ppf(1 - alpha / 2)  # Z-score for confidence level.
      # CI for TPR.
      tprUpper = np.minimum(meanTpr + z * stdTpr / np.sqrt(numTrials), 1.0)
      tprLower = np.maximum(meanTpr - z * stdTpr / np.sqrt(numTrials), 0.0)
      # CI for AUC.
      aucUpper = meanAuc + z * stdAuc / np.sqrt(numTrials)
      aucLower = meanAuc - z * stdAuc / np.sqrt(numTrials)

      labelPlot = f"{className} (AUC={meanAuc:.3f} ± {stdAuc:.3f} CI)"
      labelFill = f"{className} {int(confidenceLevel * 100)}% CI"
    else:
      # Use standard deviation as bounds.
      tprUpper = np.minimum(meanTpr + stdTpr, 1.0)
      tprLower = np.maximum(meanTpr - stdTpr, 0.0)
      aucUpper = meanAuc + stdAuc
      aucLower = meanAuc - stdAuc

      labelPlot = f"{className} (AUC={meanAuc:.3f} ± {stdAuc:.3f} SD)"
      labelFill = f"{className} ± 1 SD"

    # Initialize the results dictionary entry for the current class.
    resultsDict[className] = {
      # Store the mean area under the curve metric.
      "MeanAuc"   : meanAuc,
      # Store the standard deviation of the area under the curve metric.
      "StdAuc"    : stdAuc,
      # Store the lower bound of the confidence interval.
      "AucCiLower": aucLower,
      # Store the upper bound of the confidence interval.
      "AucCiUpper": aucUpper,
      # Store the mean true positive rate array.
      "MeanTpr"   : meanTpr,
      # Store the lower bound of the true positive rate interval.
      "TprCiLower": tprLower,
      # Store the upper bound of the true positive rate interval.
      "TprCiUpper": tprUpper,
    }

    # Plot mean ROC curve.
    plt.plot(
      meanFPR,
      meanTpr,
      color=colors[classIdx],
      linewidth=2,
      label=labelPlot,
    )

    # Plot confidence interval as shaded region.
    plt.fill_between(
      meanFPR,
      tprLower,
      tprUpper,
      color=colors[classIdx],
      alpha=0.2,
      label=labelFill,
    )

  # Plot diagonal reference line.
  if (plotDiagonal):
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")

  # Set labels and title.
  plt.xlabel("False Positive Rate", fontsize=fontSize)
  plt.ylabel("True Positive Rate", fontsize=fontSize)
  plt.title(f"{title}\n({numTrials} trials)", fontsize=fontSize)

  # Set axis limits.
  plt.xlim([0.0, 1.0])
  plt.ylim([0.0, 1.05])

  # Add grid.
  plt.grid(True, alpha=0.3)

  # Update tick font sizes.
  plt.xticks(fontsize=fontSize * 0.75)
  plt.yticks(fontsize=fontSize * 0.75)

  # Show legend.
  if (showLegend):
    plt.legend(loc="lower right", fontsize=fontSize * 0.65)

  # Tight layout.
  plt.tight_layout()

  # Evaluate the parameter to determine if a zoomed inset is required.
  if (addZoomedInset):
    # Define the TPR threshold for identifying high-performance regions.
    tprThreshold = 0.8
    # Initialize containers for FPR and TPR values meeting the threshold.
    candidateFprs = []
    candidateTprs = []
    # Iterate through each class to collect high-TPR data points.
    for classIdx in range(numClasses):
      # Retrieve the mean TPR array for the current class.
      meanTpr = resultsDict[classes[classIdx]]["MeanTpr"]
      # Create a boolean mask for TPR values exceeding the threshold.
      mask = meanTpr >= tprThreshold
      # Append valid FPR and TPR values to the candidate lists.
      if (np.any(mask)):
        candidateFprs.append(meanFPR[mask])
        candidateTprs.append(meanTpr[mask])
    # Define the default fallback boundaries for the inset axes.
    defaultFprLower = 0.0
    defaultFprUpper = 0.2
    defaultTprLower = 0.8
    defaultTprUpper = 1.0
    # Assign default values if no candidate data was collected.
    if (len(candidateFprs) == 0):
      zoomFprLower = defaultFprLower
      zoomFprUpper = defaultFprUpper
      zoomTprLower = defaultTprLower
      zoomTprUpper = defaultTprUpper
    else:
      # Concatenate all candidate FPR and TPR arrays.
      allFprs = np.concatenate(candidateFprs)
      allTprs = np.concatenate(candidateTprs)
      # Calculate adaptive margins based on data spread.
      marginFpr = max(0.02, (allFprs.max() - allFprs.min()) * 0.1)
      marginTpr = max(0.02, (allTprs.max() - allTprs.min()) * 0.1)
      # Compute the lower and upper FPR bounds with margin clamping.
      zoomFprLower = max(0.0, allFprs.min() - marginFpr)
      zoomFprUpper = min(1.0, allFprs.max() + marginFpr)
      # Compute the lower and upper TPR bounds with margin clamping.
      zoomTprLower = max(0.0, allTprs.min() - marginTpr)
      zoomTprUpper = min(1.05, allTprs.max() + marginTpr)
      # Ensure minimum inset width for visibility.
      if ((zoomFprUpper - zoomFprLower) < 0.02):
        zoomFprUpper = min(1.0, zoomFprLower + 0.2)
      # Limit maximum inset width to avoid full-axis coverage.
      maxInsetFprWidth = 0.25
      if ((zoomFprUpper - zoomFprLower) > maxInsetFprWidth):
        fprCenter = float(np.median(allFprs))
        zoomFprLower = max(0.0, fprCenter - maxInsetFprWidth / 2.0)
        zoomFprUpper = min(1.0, fprCenter + maxInsetFprWidth / 2.0)
    # Define the fixed dimensions for the inset axes.
    insetWidth = 0.25
    insetHeight = 0.25
    # Attempt to compute optimal inset placement avoiding overlaps.
    try:
      # Retrieve the current main axes object.
      ax = plt.gca()
      # Attempt to obtain the figure renderer for coordinate transformations.
      try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
      except Exception:
        renderer = None

      # Define a helper function to convert data coordinates to axes coordinates.
      def _ConvertDataToAxes(dataX, dataY):
        r'''
        Transform data coordinates to display coordinates.

        Parameters:
          dataX (Any): Value supplied by the caller.
          dataY (Any): Value supplied by the caller.

        Examples
        --------
        .. code-block:: python

          # Transform data coordinates to display coordinates (called inside its enclosing scope).
          result = _ConvertDataToAxes(dataX=None, dataY=None)
          print(result)

        '''
        # Transform data coordinates to display coordinates.
        displayCoords = ax.transData.transform((dataX, dataY))
        # Transform display coordinates to axes coordinates.
        return ax.transAxes.inverted().transform(displayCoords)

      # Convert the zoom region boundaries to axes coordinates.
      axesZoomLowerLeft = _ConvertDataToAxes(zoomFprLower, zoomTprLower)
      axesZoomUpperRight = _ConvertDataToAxes(zoomFprUpper, zoomTprUpper)
      zoomAxesX0 = min(axesZoomLowerLeft[0], axesZoomUpperRight[0])
      zoomAxesX1 = max(axesZoomLowerLeft[0], axesZoomUpperRight[0])
      zoomAxesY0 = min(axesZoomLowerLeft[1], axesZoomUpperRight[1])
      zoomAxesY1 = max(axesZoomLowerLeft[1], axesZoomUpperRight[1])
      # Attempt to retrieve the legend bounding box if visible.
      legendBbox = None
      legend = ax.get_legend() if (hasattr(ax, "get_legend")) else None
      if (legend is not None and legend.get_visible() and renderer is not None):
        try:
          legendWindow = legend.get_window_extent(renderer)
          legendAxesCoords = ax.transAxes.inverted().transform(legendWindow.get_points())
          legendBbox = (
            min(legendAxesCoords[:, 0]),
            max(legendAxesCoords[:, 0]),
            min(legendAxesCoords[:, 1]),
            max(legendAxesCoords[:, 1])
          )
        except Exception:
          legendBbox = None
      # Define candidate positions for inset placement in axes coordinates.
      candidatePositions = [
        (0.01, 0.74),
        (0.74, 0.74),
        (0.01, 0.01),
        (0.74, 0.01)
      ]

      # Define a helper function to compute overlap area between two rectangles.
      def _ComputeOverlapArea(
        rectLeft, rectBottom, rectWidth, rectHeight,
        otherX0, otherX1, otherY0, otherY1
      ):
        r'''
        Run the compute overlap area step.

        Parameters:
          rectLeft (Any): Value supplied by the caller.
          rectBottom (Any): Value supplied by the caller.
          rectWidth (Any): Value supplied by the caller.
          rectHeight (Any): Value supplied by the caller.
          otherX0 (Any): Value supplied by the caller.
          otherX1 (Any): Value supplied by the caller.
          otherY0 (Any): Value supplied by the caller.
          otherY1 (Any): Value supplied by the caller.

        Examples
        --------
        .. code-block:: python

          # Run the compute overlap area step (called inside its enclosing scope).
          result = _ComputeOverlapArea(rectLeft=None, rectBottom=None, rectWidth=None, rectHeight=None, otherX0=None, otherX1=None, otherY0=None, otherY1=None)
          print(result)

        '''
        rectX0 = rectLeft
        rectX1 = rectLeft + rectWidth
        rectY0 = rectBottom
        rectY1 = rectBottom + rectHeight
        intersectX0 = max(rectX0, otherX0)
        intersectX1 = min(rectX1, otherX1)
        intersectY0 = max(rectY0, otherY0)
        intersectY1 = min(rectY1, otherY1)
        if (intersectX1 <= intersectX0 or intersectY1 <= intersectY0):
          return 0.0
        return (intersectX1 - intersectX0) * (intersectY1 - intersectY0)

      # Initialize variables to track the best placement candidate.
      bestPosition = None
      bestScore = float("inf")
      # Evaluate each candidate position for minimal overlap.
      for candLeft, candBottom in candidatePositions:
        candLeftClamped = min(max(0.0, candLeft), 1.0 - insetWidth)
        candBottomClamped = min(max(0.0, candBottom), 1.0 - insetHeight)
        overlapWithZoom = _ComputeOverlapArea(
          candLeftClamped, candBottomClamped, insetWidth, insetHeight,
          zoomAxesX0, zoomAxesX1, zoomAxesY0, zoomAxesY1
        )
        overlapWithLegend = 0.0
        if (legendBbox is not None):
          lbX0, lbX1, lbY0, lbY1 = legendBbox
          overlapWithLegend = _ComputeOverlapArea(
            candLeftClamped, candBottomClamped, insetWidth, insetHeight,
            lbX0, lbX1, lbY0, lbY1
          )
        score = overlapWithZoom + 10.0 * overlapWithLegend
        zoomCenterX = 0.5 * (zoomAxesX0 + zoomAxesX1)
        zoomCenterY = 0.5 * (zoomAxesY0 + zoomAxesY1)
        candCenterX = candLeftClamped + insetWidth / 2.0
        candCenterY = candBottomClamped + insetHeight / 2.0
        distance = np.hypot(candCenterX - zoomCenterX, candCenterY - zoomCenterY)
        score -= 0.01 * distance
        if (score < bestScore):
          bestScore = score
          bestPosition = (candLeftClamped, candBottomClamped)
      # Assign the optimal inset position or fallback to default.
      if (bestPosition is None):
        insetLeft = 0.15
        insetBottom = 0.60
      else:
        insetLeft, insetBottom = bestPosition
      # Create the inset axes at the computed position.
      axInset = fig.add_axes([insetLeft, insetBottom, insetWidth, insetHeight])
    except Exception:
      # Fallback to a fixed inset position if dynamic placement fails.
      insetLeft = 0.15
      insetBottom = 0.60
      axInset = fig.add_axes([insetLeft, insetBottom, insetWidth, insetHeight])
    # Iterate through each class to render curves in the inset.
    for classIdx in range(numClasses):
      # Retrieve the mean TPR values for the current class.
      meanTpr = resultsDict[classes[classIdx]]["MeanTpr"]
      # Retrieve the lower confidence bound for the current class.
      tprLower = resultsDict[classes[classIdx]]["TprCiLower"]
      # Retrieve the upper confidence bound for the current class.
      tprUpper = resultsDict[classes[classIdx]]["TprCiUpper"]
      # Render the mean true positive rate curve in the inset.
      axInset.plot(meanFPR, meanTpr, color=colors[classIdx], linewidth=2)
      # Render the confidence interval region in the inset.
      axInset.fill_between(meanFPR, tprLower, tprUpper, color=colors[classIdx], alpha=0.2)
    # Plot the diagonal reference line inside the inset.
    axInset.plot([0, 1], [0, 1], "k--", linewidth=1)
    # Apply the dynamically computed FPR limits to the inset horizontal axis.
    axInset.set_xlim(zoomFprLower, zoomFprUpper)
    # Apply the dynamically computed TPR limits to the inset vertical axis.
    axInset.set_ylim(zoomTprLower, zoomTprUpper)
    # Assign a title to the inset plot.
    axInset.set_title("ZoomedIn", fontsize=fontSize * 0.75)
    # Assign a horizontal axis label to the inset plot.
    axInset.set_xlabel("Fpr", fontsize=fontSize * 0.6)
    # Assign a vertical axis label to the inset plot.
    axInset.set_ylabel("Tpr", fontsize=fontSize * 0.6)
    # Configure the tick label font size for both axes.
    axInset.tick_params(axis="both", which="major", labelsize=fontSize * 0.5)
    # Activate the grid display for the inset plot.
    axInset.grid(True, alpha=0.3)

  # Save if requested using centralized helper.
  if (save):
    try:
      SaveMatplotlibFigure(
        os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
        show=False, exportPdf=True, exportPng=True
      )
    except Exception as e:
      fprint(f"Error saving plot: {e}")

  # Display if requested.
  if (display):
    plt.show()

  # Close figure if not returning.
  if (not returnFig):
    plt.close(fig)

  # Return results and optionally figure.
  if (returnFig):
    return resultsDict, fig
  else:
    return resultsDict


def PlotMultiTrialPRCurve(
  allYTrue,  # List of true labels arrays from all trials.
  allYPred,  # List of predicted probabilities from all trials.
  classes,  # List of class names.
  confidenceLevel=0.95,  # Confidence level for CI.
  which="CI",  # Method for confidence intervals: "CI" for confidence intervals, "SD" for standard deviation.
  title="Multi-Trial Precision-Recall Curve with Confidence Intervals",
  figSize=(8, 8),  # Figure size in inches.
  cmap=None,  # Colormap for different classes.
  display=True,  # Whether to display the plot.
  save=False,  # Whether to save the plot.
  fileName="MultiTrial_PRC.pdf",  # File name for saving.
  fontSize=15,  # Font size for labels and annotations.
  showLegend=True,  # Whether to show legend.
  returnFig=False,  # Whether to return the matplotlib figure object.
  dpi=720,  # DPI for saving the figure.
  addZoomedInset=True,  # Whether to add a zoomed inset for the top-right corner of the PRC plot.
):
  r'''
  Plot averaged Precision-Recall curves across multiple trials with confidence intervals.

  .. math::
    \text{Precision} = \frac{TP}{TP + FP}
  .. math::
    \text{Recall} = \frac{TP}{TP + FN}
  .. math::
    \text{Average Precision} = \int_0^1 \text{Precision}(\text{Recall}) \, d\text{Recall}

  Parameters:
    allYTrue (list): List of ground truth arrays from all trials. Each element shape: (nSamples, nClasses) or (nSamples,).
    allYPred (list): List of prediction probability arrays from all trials. Each element shape: (nSamples, nClasses).
    classes (list): List of class names.
    confidenceLevel (float): Confidence level for intervals (default 0.95).
    title (str): Plot title.
    figSize (tuple): Figure size in inches.
    cmap (colormap): Matplotlib colormap for different classes.
    display (bool): Whether to display the plot.
    save (bool): Whether to save the plot.
    fileName (str): File name for saving.
    fontSize (int): Font size for labels.
    showLegend (bool): Whether to show legend.
    returnFig (bool): Whether to return figure object.
    dpi (int): DPI for saving.
    addZoomedInset (bool): Whether to add a zoomed inset for the top-right corner of the PRC plot.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - This function computes and plots the mean Precision-Recall curve across multiple trials for each class.
    - Confidence intervals are calculated using the normal approximation method.
    - The plot includes options for saving, displaying, and customizing appearance.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    # Simulated data for 3 trials and 3 classes.
    allYTrue = [
      np.array([0, 1, 2, 0, 1, 2]),
      np.array([0, 1, 2, 0, 1, 2]),
      np.array([0, 1, 2, 0, 1, 2])
    ]
    allYPred = [
      np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
        [0.9, 0.05, 0.05],
        [0.1, 0.8, 0.1],
        [0.05, 0.1, 0.85]
      ]),
      np.array([
        [0.7, 0.2, 0.1],
        [0.3, 0.6, 0.1],
        [0.2, 0.3, 0.5],
        [0.85, 0.1, 0.05],
        [0.15, 0.75, 0.1],
        [0.1, 0.2, 0.7]
      ]),
      np.array([
        [0.75, 0.15, 0.1],
        [0.25, 0.65, 0.1],
        [0.15, 0.25, 0.6],
        [0.88, 0.07, 0.05],
        [0.12, 0.78, 0.1],
        [0.08, 0.15, 0.77]
      ])
    ]
    classLabels = ["Class 0", "Class 1", "Class 2"]
    pm.PlotMultiTrialPRCurve(
      allYTrue,
      allYPred,
      classes=classLabels,
      confidenceLevel=0.95,
      title="Multi-Trial Precision-Recall Curve with Confidence Intervals",
      display=True,
      save=False
    )

  '''

  from scipy import stats
  from sklearn.metrics import precision_recall_curve, average_precision_score

  assert which in ["CI", "SD"], "Parameter 'which' must be either 'CI' or 'SD'."

  # Convert to numpy arrays.
  # Check if allYTrue is just a single array (not a list of arrays),
  # and if so, repeat it to match the length of `allYPred`.
  if (isinstance(allYTrue, np.ndarray)):
    allYTrue = [allYTrue] * len(allYPred)
    fprint("Warning: `allYTrue` is a single array, repeating it for each trial in allYPred.")
  elif (isinstance(allYTrue, list) and len(allYTrue) == 1 and isinstance(allYTrue[0], np.ndarray)):
    allYTrue = allYTrue * len(allYPred)
    fprint("Warning: `allYTrue` is a list with one array, repeating it for each trial in allYPred.")
  elif (isinstance(allYTrue, list) and np.ndim(allYTrue[0]) == 1 and isinstance(allYTrue[0], np.ndarray)):
    allYTrue = allYTrue * len(allYPred)
    fprint("Warning: `allYTrue` is a list of 1D arrays, repeating it for each trial in allYPred.")

  allYPred = [np.array(yp) for yp in allYPred]
  allYTrue = [np.array(yt) for yt in allYTrue]

  numClasses = len(classes)
  numTrials = len(allYTrue)

  # Get colors from the specified colormap.
  if (cmap is None):
    cmap = "Blues"
  elif (cmap.lower() == "random"):
    cmap = GetRandomCMAPalette()
  # colors = [cmap(i / numClasses) for i in range(numClasses)].
  colors = GetCmapColors(cmap, numClasses)

  # Create figure.
  fig = plt.figure(figsize=figSize)

  # Storage for results.
  resultsDict = {}

  # Common recall values for interpolation.
  meanRecall = np.linspace(0, 1, 100)

  # Process each class.
  for classIdx in range(numClasses):
    className = classes[classIdx]

    # Storage for this class across trials.
    precisions = []
    aps = []

    # Collect PR data from all trials.
    for trialIdx in range(numTrials):
      yTrue = np.array(allYTrue[trialIdx])
      yPred = np.array(allYPred[trialIdx])

      # Check if yTrue is one-hot encoded or class indices.
      if (yTrue.ndim == 1):
        yTrueBinary = (yTrue == classIdx).astype(int)
      else:
        yTrueBinary = yTrue[:, classIdx]

      # Check if the predictions are probabilities or binary, and if binary, convert to probabilities (0 or 1).
      if (yPred.ndim == 1 or yPred.shape[1] == 1):
        yPredClass = (yPred == classIdx).astype(float)
      else:
        yPredClass = yPred[:, classIdx]  # Get predictions for this class.

      yPredClass = yPredClass.astype(np.float32)

      # Validate inputs: remove NaN / Inf entries before calling sklearn routines.
      # sklearn.metrics.precision_recall_curve raises ValueError if y_score contains NaN/Inf.
      finiteMask = np.isfinite(yPredClass) & np.isfinite(yTrueBinary)
      if (not np.any(finiteMask)):
        # Nothing to compute for this trial/class — skip it.
        fprint(f"[PlotMultiTrialPRCurve] Trial {trialIdx} class {classIdx}: all scores are non-finite. Skipping trial.")
        continue
      if (finiteMask.sum() != len(finiteMask)):
        # Warn and filter out non-finite samples.
        nRemoved = len(finiteMask) - finiteMask.sum()
        fprint(
          f"[PlotMultiTrialPRCurve] Trial {trialIdx} class {classIdx}: "
          f"removing {nRemoved} NaN/Inf samples before PR computation."
        )
        yPredClass = yPredClass[finiteMask]
        yTrueBinary = yTrueBinary[finiteMask]

      # Compute PR curve and average precision, but guard against sklearn errors.
      try:
        precision, recall, _ = precision_recall_curve(yTrueBinary, yPredClass)
        ap = average_precision_score(yTrueBinary, yPredClass)
      except Exception as e:
        # If sklearn fails for any reason (e.g., degenerate labels), skip this trial.
        fprint(
          f"[PlotMultiTrialPRCurve] Trial {trialIdx} class {classIdx}: error computing PR curve: {e}. Skipping trial.")
        continue

      # Append results.
      aps.append(ap)

      # Interpolate precision at common recall values.
      # Reverse for interpolation (recall is decreasing). Ensure arrays are non-empty.
      if (recall.size == 0 or precision.size == 0):
        fprint(
          f"[PlotMultiTrialPRCurve] Trial {trialIdx} class {classIdx}: "
          f"empty precision/recall returned. Skipping trial."
        )
        continue
      interpPrecision = np.interp(meanRecall[::-1], recall[::-1], precision[::-1])[::-1]
      precisions.append(interpPrecision)

    # Convert to numpy array.
    precisions = np.array(precisions)
    aps = np.array(aps)

    # Calculate mean and std.
    meanPrecision = np.mean(precisions, axis=0)
    stdPrecision = np.std(precisions, axis=0)
    meanAp = np.mean(aps)
    stdAp = np.std(aps)

    if (which == "CI"):
      # Calculate alpha for confidence intervals.
      alpha = 1 - confidenceLevel
      # Calculate confidence intervals.
      z = stats.norm.ppf(1 - alpha / 2)

      # CI for Precision.
      precisionUpper = np.minimum(meanPrecision + z * stdPrecision / np.sqrt(numTrials), 1.0)
      precisionLower = np.maximum(meanPrecision - z * stdPrecision / np.sqrt(numTrials), 0.0)

      # CI for AP.
      apUpper = meanAp + z * stdAp / np.sqrt(numTrials)
      apLower = meanAp - z * stdAp / np.sqrt(numTrials)

      labelPlot = f"{className} (AP={meanAp:.3f} ± {stdAp:.3f} CI)"
      labelFill = f"{className} {int(confidenceLevel * 100)}% CI"
    else:
      # Use standard deviation as bounds.
      precisionUpper = np.minimum(meanPrecision + stdPrecision, 1.0)
      precisionLower = np.maximum(meanPrecision - stdPrecision, 0.0)
      apUpper = meanAp + stdAp
      apLower = meanAp - stdAp

      labelPlot = f"{className} (AP={meanAp:.3f} ± {stdAp:.3f} SD)"
      labelFill = f"{className} ± 1 SD"

    # Store results.
    resultsDict[className] = {
      "meanAp"          : meanAp,
      "stdAp"           : stdAp,
      "apCiLower"       : apLower,
      "apCiUpper"       : apUpper,
      "meanPrecision"   : meanPrecision,
      "precisionCiLower": precisionLower,
      "precisionCiUpper": precisionUpper,
    }

    # Plot mean PR curve.
    plt.plot(
      meanRecall,
      meanPrecision,
      color=colors[classIdx],
      linewidth=2,
      label=labelPlot,
    )

    # Plot confidence interval.
    plt.fill_between(
      meanRecall,
      precisionLower,
      precisionUpper,
      color=colors[classIdx],
      alpha=0.2,
      label=labelFill,
    )

  # Set labels and title.
  plt.xlabel("Recall", fontsize=fontSize)
  plt.ylabel("Precision", fontsize=fontSize)
  plt.title(f"{title}\n({numTrials} trials)", fontsize=fontSize)

  # Set axis limits.
  plt.xlim([0.0, 1.0])
  plt.ylim([0.0, 1.05])

  # Add grid.
  plt.grid(True, alpha=0.3)

  # Update tick font sizes.
  plt.xticks(fontsize=fontSize * 0.75)
  plt.yticks(fontsize=fontSize * 0.75)

  # Show legend.
  if (showLegend):
    plt.legend(loc="lower left", fontsize=fontSize * 0.65)

  # Tight layout.
  plt.tight_layout()

  # Evaluate the parameter to determine if a zoomed inset is required.
  if (addZoomedInset):
    # Define the precision threshold for identifying high-performance regions.
    precisionThreshold = 0.8
    # Initialize containers for recall and precision values meeting the threshold.
    candidateRecalls = []
    candidatePrecisions = []
    # Iterate through each class to collect high-precision data points.
    for classIdx in range(numClasses):
      # Retrieve the mean precision array for the current class.
      meanPrecision = resultsDict[classes[classIdx]]["meanPrecision"]
      # Create a boolean mask for precision values exceeding the threshold.
      mask = meanPrecision >= precisionThreshold
      # Append valid recall and precision values to the candidate lists.
      if (np.any(mask)):
        candidateRecalls.append(meanRecall[mask])
        candidatePrecisions.append(meanPrecision[mask])
    # Define the default fallback boundaries for the inset axes.
    defaultRecallLower = 0.8
    defaultRecallUpper = 1.0
    defaultPrecisionLower = 0.8
    defaultPrecisionUpper = 1.0
    # Assign default values if no candidate data was collected.
    if (len(candidateRecalls) == 0):
      zoomRecallLower = defaultRecallLower
      zoomRecallUpper = defaultRecallUpper
      zoomPrecisionLower = defaultPrecisionLower
      zoomPrecisionUpper = defaultPrecisionUpper
    else:
      # Concatenate all candidate recall and precision arrays.
      allRecalls = np.concatenate(candidateRecalls)
      allPrecisions = np.concatenate(candidatePrecisions)
      # Calculate adaptive margins based on data spread.
      marginRecall = max(0.02, (allRecalls.max() - allRecalls.min()) * 0.1)
      marginPrecision = max(0.02, (allPrecisions.max() - allPrecisions.min()) * 0.1)
      # Compute the lower and upper recall bounds with margin clamping.
      zoomRecallLower = max(0.0, allRecalls.min() - marginRecall)
      zoomRecallUpper = min(1.0, allRecalls.max() + marginRecall)
      # Compute the lower and upper precision bounds with margin clamping.
      zoomPrecisionLower = max(0.0, allPrecisions.min() - marginPrecision)
      zoomPrecisionUpper = min(1.05, allPrecisions.max() + marginPrecision)
      # Ensure minimum inset width for visibility.
      if ((zoomRecallUpper - zoomRecallLower) < 0.02):
        zoomRecallLower = max(0.0, zoomRecallUpper - 0.2)
      # Limit maximum inset width to avoid full-axis coverage.
      maxInsetRecallWidth = 0.25
      if ((zoomRecallUpper - zoomRecallLower) > maxInsetRecallWidth):
        recallCenter = float(np.median(allRecalls))
        zoomRecallLower = max(0.0, recallCenter - maxInsetRecallWidth / 2.0)
        zoomRecallUpper = min(1.0, recallCenter + maxInsetRecallWidth / 2.0)
    # Define the fixed dimensions for the inset axes.
    insetWidth = 0.25
    insetHeight = 0.25
    # Attempt to compute optimal inset placement avoiding overlaps.
    try:
      # Retrieve the current main axes object.
      ax = plt.gca()
      # Attempt to obtain the figure renderer for coordinate transformations.
      try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
      except Exception:
        renderer = None

      # Define a helper function to convert data coordinates to axes coordinates.
      def _ConvertDataToAxes(dataX, dataY):
        r'''
        Transform data coordinates to display coordinates.

        Parameters:
          dataX (Any): Value supplied by the caller.
          dataY (Any): Value supplied by the caller.

        Examples
        --------
        .. code-block:: python

          # Transform data coordinates to display coordinates (called inside its enclosing scope).
          result = _ConvertDataToAxes(dataX=None, dataY=None)
          print(result)

        '''
        # Transform data coordinates to display coordinates.
        displayCoords = ax.transData.transform((dataX, dataY))
        # Transform display coordinates to axes coordinates.
        return ax.transAxes.inverted().transform(displayCoords)

      # Convert the zoom region boundaries to axes coordinates.
      axesZoomLowerLeft = _ConvertDataToAxes(zoomRecallLower, zoomPrecisionLower)
      axesZoomUpperRight = _ConvertDataToAxes(zoomRecallUpper, zoomPrecisionUpper)
      zoomAxesX0 = min(axesZoomLowerLeft[0], axesZoomUpperRight[0])
      zoomAxesX1 = max(axesZoomLowerLeft[0], axesZoomUpperRight[0])
      zoomAxesY0 = min(axesZoomLowerLeft[1], axesZoomUpperRight[1])
      zoomAxesY1 = max(axesZoomLowerLeft[1], axesZoomUpperRight[1])
      # Attempt to retrieve the legend bounding box if visible.
      legendBbox = None
      legend = ax.get_legend() if (hasattr(ax, "get_legend")) else None
      if (legend is not None and legend.get_visible() and renderer is not None):
        try:
          legendWindow = legend.get_window_extent(renderer)
          legendAxesCoords = ax.transAxes.inverted().transform(legendWindow.get_points())
          legendBbox = (
            min(legendAxesCoords[:, 0]),
            max(legendAxesCoords[:, 0]),
            min(legendAxesCoords[:, 1]),
            max(legendAxesCoords[:, 1])
          )
        except Exception:
          legendBbox = None
      # Define candidate positions for inset placement in axes coordinates.
      candidatePositions = [
        (0.01, 0.74),
        (0.74, 0.74),
        (0.01, 0.01),
        (0.74, 0.01)
      ]

      # Define a helper function to compute overlap area between two rectangles.
      def _ComputeOverlapArea(
        rectLeft, rectBottom, rectWidth, rectHeight,
        otherX0, otherX1, otherY0, otherY1
      ):
        r'''
        Run the compute overlap area step.

        Parameters:
          rectLeft (Any): Value supplied by the caller.
          rectBottom (Any): Value supplied by the caller.
          rectWidth (Any): Value supplied by the caller.
          rectHeight (Any): Value supplied by the caller.
          otherX0 (Any): Value supplied by the caller.
          otherX1 (Any): Value supplied by the caller.
          otherY0 (Any): Value supplied by the caller.
          otherY1 (Any): Value supplied by the caller.

        Examples
        --------
        .. code-block:: python

          # Run the compute overlap area step (called inside its enclosing scope).
          result = _ComputeOverlapArea(rectLeft=None, rectBottom=None, rectWidth=None, rectHeight=None, otherX0=None, otherX1=None, otherY0=None, otherY1=None)
          print(result)

        '''
        rectX0 = rectLeft
        rectX1 = rectLeft + rectWidth
        rectY0 = rectBottom
        rectY1 = rectBottom + rectHeight
        intersectX0 = max(rectX0, otherX0)
        intersectX1 = min(rectX1, otherX1)
        intersectY0 = max(rectY0, otherY0)
        intersectY1 = min(rectY1, otherY1)
        if (intersectX1 <= intersectX0 or intersectY1 <= intersectY0):
          return 0.0
        return (intersectX1 - intersectX0) * (intersectY1 - intersectY0)

      # Initialize variables to track the best placement candidate.
      bestPosition = None
      bestScore = float("inf")
      # Evaluate each candidate position for minimal overlap.
      for candLeft, candBottom in candidatePositions:
        candLeftClamped = min(max(0.0, candLeft), 1.0 - insetWidth)
        candBottomClamped = min(max(0.0, candBottom), 1.0 - insetHeight)
        overlapWithZoom = _ComputeOverlapArea(
          candLeftClamped, candBottomClamped, insetWidth, insetHeight,
          zoomAxesX0, zoomAxesX1, zoomAxesY0, zoomAxesY1
        )
        overlapWithLegend = 0.0
        if (legendBbox is not None):
          lbX0, lbX1, lbY0, lbY1 = legendBbox
          overlapWithLegend = _ComputeOverlapArea(
            candLeftClamped, candBottomClamped, insetWidth, insetHeight,
            lbX0, lbX1, lbY0, lbY1
          )
        score = overlapWithZoom + 10.0 * overlapWithLegend
        zoomCenterX = 0.5 * (zoomAxesX0 + zoomAxesX1)
        zoomCenterY = 0.5 * (zoomAxesY0 + zoomAxesY1)
        candCenterX = candLeftClamped + insetWidth / 2.0
        candCenterY = candBottomClamped + insetHeight / 2.0
        distance = np.hypot(candCenterX - zoomCenterX, candCenterY - zoomCenterY)
        score -= 0.01 * distance
        if (score < bestScore):
          bestScore = score
          bestPosition = (candLeftClamped, candBottomClamped)
      # Assign the optimal inset position or fallback to default.
      if (bestPosition is None):
        insetLeft = 0.01
        insetBottom = 0.01
      else:
        insetLeft, insetBottom = bestPosition
      # Create the inset axes at the computed position.
      axInset = fig.add_axes([insetLeft, insetBottom, insetWidth, insetHeight])
    except Exception:
      # Fallback to a fixed inset position if dynamic placement fails.
      insetLeft = 0.15
      insetBottom = 0.60
      axInset = fig.add_axes([insetLeft, insetBottom, insetWidth, insetHeight])
    # Iterate through each class to render curves in the inset.
    for classIdx in range(numClasses):
      # Retrieve the mean precision values for the current class.
      meanPrecision = resultsDict[classes[classIdx]]["meanPrecision"]
      # Retrieve the lower confidence bound for the current class.
      precisionLower = resultsDict[classes[classIdx]]["precisionCiLower"]
      # Retrieve the upper confidence bound for the current class.
      precisionUpper = resultsDict[classes[classIdx]]["precisionCiUpper"]
      # Render the mean precision-recall curve in the inset.
      axInset.plot(meanRecall, meanPrecision, color=colors[classIdx], linewidth=2)
      # Render the confidence interval region in the inset.
      axInset.fill_between(meanRecall, precisionLower, precisionUpper, color=colors[classIdx], alpha=0.2)
    # Apply the dynamically computed recall limits to the inset horizontal axis.
    axInset.set_xlim(zoomRecallLower, zoomRecallUpper)
    # Apply the dynamically computed precision limits to the inset vertical axis.
    axInset.set_ylim(zoomPrecisionLower, zoomPrecisionUpper)
    # Assign a title to the inset plot.
    axInset.set_title("ZoomedIn", fontsize=fontSize * 0.75)
    # Assign a horizontal axis label to the inset plot.
    axInset.set_xlabel("Recall", fontsize=fontSize * 0.6)
    # Assign a vertical axis label to the inset plot.
    axInset.set_ylabel("Precision", fontsize=fontSize * 0.6)
    # Configure the tick label font size for both axes.
    axInset.tick_params(axis="both", which="major", labelsize=fontSize * 0.5)
    # Activate the grid display for the inset plot.
    axInset.grid(True, alpha=0.3)

  # Save if requested using centralized helper.
  if (save):
    try:
      SaveMatplotlibFigure(
        os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
        show=False, exportPdf=True, exportPng=True
      )
    except Exception as e:
      fprint(f"Error saving plot: {e}")

  # Display if requested.
  if (display):
    plt.show()

  # Close figure if not returning.
  if (not returnFig):
    plt.close(fig)

  # Return results and optionally figure.
  if (returnFig):
    return resultsDict, fig
  else:
    return resultsDict


def PlotCounterfactualOutcomes(
  X,
  classifier,
  treatmentCol=None,
  lowVal=None,
  highVal=None,
  classNames=None,
  title="Counterfactual Outcome Distributions",
  save=False,
  fileName="CounterfactualOutcomePlot.pdf",
  display=True,
  returnPreds=False,
  fontSize=12,
  dpi=720,
):
  r'''
  Plot counterfactual outcome distributions for two treatment scenarios using a histogram.

  Parameters:
    X (pandas.DataFrame): Feature matrix.
    classifier: Trained classifier with predict method.
    treatmentCol (str or None): Name of the treatment column. If None, prints available columns and returns.
    lowVal (numeric or None): Value representing "no/low" treatment. If None, uses min value in column.
    highVal (numeric or None): Value representing "high" treatment. If None, uses max value in column.
    classNames (list or None): List of class names for x-axis ticks. If None, inferred from classifier or predictions.
    title (str): Title of the plot. Default is "Counterfactual Outcome Distributions".
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "CounterfactualOutcomePlot.pdf".
    display (bool): Whether to display the plot. Default is True.
    returnPreds (bool): If True, returns (yPredLow, yPredHigh). Default is False.
    fontSize (int): Font size for labels and title. Default is 12.
    dpi (int): DPI for saving the figure. Default is 720.


  Returns:
    None or tuple: None if returnPreds is False, otherwise (yPredLow, yPredHigh).

  Notes:
    - The function creates two copies of X, sets the treatment column to lowVal and highVal, and predicts outcomes for both scenarios.
    - The results are plotted as overlaid histograms, with x-axis ticks labeled by classNames if provided.
    - The plot is saved to fileName and optionally displayed.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    X = ...  # Load or create your feature DataFrame.
    classifier = ...  # Load or train your classifier.
    classNames = []  # Specify class names.

    pm.PlotCounterfactualOutcomes(
      X, classifier,
      treatmentCol="Inflight Wi-Fi service",
      classNames=classNames,
      title="Counterfactual Outcome Distributions",
      save=True,
      fileName="CounterfactualOutcomePlot.pdf",
      display=True,
      fontSize=14
    )

  '''

  def _PreviewColumnsAndValues(xdf, maxUnique=3):
    r'''
    Print available columns and their unique values for user guidance.

    Parameters:
      xdf (Any): Value supplied by the caller.
      maxUnique (Any, Optional): Value supplied by the caller. Default is 3.

    Examples
    --------
    .. code-block:: python

      # Print available columns and their unique values for user guidance (called inside its enclosing scope).
      result = _PreviewColumnsAndValues(xdf=None)
      print(result)

    '''
    # Print available columns and their unique values for user guidance.
    fprint("Available columns:")
    for col in xdf.columns:
      uniqueVals = xdf[col].unique()
      if (len(uniqueVals) <= maxUnique):
        fprint(f"- {col}: unique values = {uniqueVals}")
      else:
        fprint(
          f"- {col}: {len(uniqueVals)} unique values (showing first {maxUnique}): "
          f"{uniqueVals[:maxUnique]}"
        )

  # Plot counterfactual outcomes for two treatment scenarios.
  if (treatmentCol is None or treatmentCol not in X.columns):
    # If treatmentCol is not specified or invalid, print available columns and return.
    fprint("[Counterfactual Plot] Please specify a valid treatmentCol. Available columns:")
    _PreviewColumnsAndValues(X)
    return None

  # Get sorted unique values in treatment column.
  uniqueVals = np.sort(X[treatmentCol].unique())
  if (len(uniqueVals) < 2):
    # If not enough unique values, print warning and return.
    fprint(f"Not enough unique values in treatment column '{treatmentCol}' to create counterfactuals.")
    return None

  if (lowVal is None or highVal is None):
    # If lowVal or highVal not specified, use min and max and print info.
    if (lowVal is None):
      lowVal = uniqueVals[0]
    if (highVal is None):
      highVal = uniqueVals[-1]
    fprint(f"[Counterfactual Plot] Using lowVal={lowVal}, highVal={highVal}")

  if (hasattr(classifier, "_estimator_type") and classifier._estimator_type == "regressor"):
    # If classifier is a regressor, skip plotting and print warning.
    fprint(
      "[Counterfactual Plot] Classifier is a regressor. "
      "Counterfactual outcome plots are only for classifiers."
    )
    return None

  xLow = X.copy()  # Copy dataframe for low treatment scenario.
  xHigh = X.copy()  # Copy dataframe for high treatment scenario.
  xLow[treatmentCol] = lowVal  # Set treatment column to low value.
  xHigh[treatmentCol] = highVal  # Set treatment column to high value.
  yPredLow = classifier.predict(xLow)  # Predict outcomes for low treatment.
  yPredHigh = classifier.predict(xHigh)  # Predict outcomes for high treatment.

  if (classNames is None):
    # Infer class names if not provided.
    if (hasattr(classifier, "classes_")):
      classNames = [str(c) for c in classifier.classes_]
    else:
      classNames = [str(c) for c in np.unique(np.concatenate([yPredLow, yPredHigh]))]

  if (save or display):
    plt.figure(figsize=(8, 6))  # Create new figure for plot.
    bins = np.arange(-0.5, np.max([yPredLow.max(), yPredHigh.max()]) + 1.5, 1)  # Set histogram bins.

    plt.hist(
      yPredLow,
      bins=bins,
      alpha=0.6,
      label=f"{treatmentCol}={lowVal}",
      color="red",
      rwidth=0.8,
    )  # Plot low treatment histogram.
    plt.hist(
      yPredHigh,
      bins=bins,
      alpha=0.6,
      label=f"{treatmentCol}={highVal}",
      color="blue",
      rwidth=0.8,
    )  # Plot high treatment histogram.

    # Set x-axis label with font size.
    plt.xlabel("Predicted Class", fontsize=fontSize)

    # Set x-ticks to class names if provided.
    if (classNames is not None):
      # If classNames is provided, set x-ticks to class names.
      numClasses = len(classNames)
      plt.xticks(ticks=np.arange(numClasses), labels=classNames, fontsize=fontSize)

    # Set y-axis label with font size.
    plt.ylabel("Number of Samples", fontsize=fontSize)

    if (title and len(title) > 0):
      plt.title(title, fontsize=fontSize + 2)  # Set plot title if provided.
    else:
      # Set plot title with font size.
      plt.title(f"Counterfactual Outcome Plot: {treatmentCol}", fontsize=fontSize + 2)

    plt.legend(fontsize=fontSize)  # Show legend with font size.
    plt.grid(axis="y", alpha=0.3)  # Add grid to y-axis.
    plt.tight_layout()  # Adjust layout.

    # Save the plot if requested.
    if (save):  # Save the plot.
      try:
        ext = os.path.splitext(str(fileName))[1].lower()
      except Exception:
        ext = ""
      SaveMatplotlibFigure(
        os.path.splitext(str(fileName))[0], fig=plt.gcf(), dpi=dpi,
        exportPdf=(ext in (".pdf", ".svg")), exportPng=True
      )

    if (display):
      plt.show()  # Show plot if requested.

    plt.close()  # Close the plot to free memory.

  if (returnPreds):
    return yPredLow, yPredHigh  # Optionally return predictions.

  # print(f"[Counterfactual Plot] Unique values in '{treatmentCol}': {uniqueVals}").
  return None


def PlotInteractionEffect(
  X,
  classifier,
  feature1,
  feature2,
  gridSize=30,
  title="Interaction Effect Plot",
  save=False,
  fileName="InteractionEffectPlot.pdf",
  display=True,
  fontSize=12,
  plotType="surface",  # or "contour"
  backend="matplotlib",  # or "plotly"
  dpi=720,
):
  r'''
  Plot the interaction effect between two features on the predicted outcome using a 3D surface or contour plot.

  Parameters:
    X (pandas.DataFrame): Feature matrix.
    classifier: Trained classifier with predict or predict_proba method.
    feature1 (str): Name of the first feature (x-axis).
    feature2 (str): Name of the second feature (y-axis).
    gridSize (int): Number of grid points for each feature. Default is 30.
    title (str): Title of the plot. Default is "Interaction Effect Plot".
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "InteractionEffectPlot.pdf".
    display (bool): Whether to display the plot. Default is True.
    fontSize (int): Font size for labels and title. Default is 12.
    plotType (str): "surface" for 3D surface plot, "contour" for contour plot. Default is "surface".
    backend (str): "matplotlib" for static plots, "plotly" for interactive HTML. Default is "matplotlib".
    dpi (int): DPI for saving the figure. Default is 720.


  Returns:
    Figure object (matplotlib or plotly) or None.

  Notes:
    - For classifiers with predict_proba, the positive class probability is plotted if binary, otherwise the max probability.
    - For classifiers without predict_proba, the predicted class is plotted.
    - The plot is saved to fileName and optionally displayed.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    X = ...  # Load or create your feature DataFrame.
    classifier = ...  # Load or train your classifier.

    pm.PlotInteractionEffect(
      X, classifier,
      feature1="Flight Distance",
      feature2="Seat Comfort",
      gridSize=30,
      title="Interaction Effect Plot",
      save=True,
      fileName="InteractionEffectPlot.pdf",
      display=True,
      fontSize=14,
      plotType="surface",
      backend="matplotlib"
    )

  '''

  # Check if the specified features exist in the DataFrame.
  if (feature1 not in X.columns or feature2 not in X.columns):
    # Print an error message if features are not found.
    fprint(f"[Interaction Effect Plot] '{feature1}' or '{feature2}' not found in columns.")
    fprint(f"Available columns: {list(X.columns)}")

    return None
  # Get the minimum and maximum values for feature1.
  f1Min, f1Max = X[feature1].min(), X[feature1].max()
  # Get the minimum and maximum values for feature2.
  f2Min, f2Max = X[feature2].min(), X[feature2].max()
  # Create a grid of values for feature1.
  f1Grid = np.linspace(f1Min, f1Max, gridSize)
  # Create a grid of values for feature2.
  f2Grid = np.linspace(f2Min, f2Max, gridSize)
  # Create a meshgrid for the two features.
  f1Mesh, f2Mesh = np.meshgrid(f1Grid, f2Grid)
  # Use the median values of all features as a base row.
  baseRow = X.median().to_dict()
  # Initialize a grid to store predictions.
  Z = np.zeros_like(f1Mesh, dtype=float)

  # Iterate over the grid to compute predictions for each combination.
  for i in range(gridSize):
    # Iterate over the second feature's grid.
    for j in range(gridSize):
      # Copy the base row for each grid point.
      row = baseRow.copy()
      # Set the value for feature1 at this grid point.
      row[feature1] = f1Mesh[i, j]
      # Set the value for feature2 at this grid point.
      row[feature2] = f2Mesh[i, j]
      # Create a DataFrame for prediction.
      rowDf = pd.DataFrame([row])
      # Use predict_proba if available, otherwise use predict.
      if (hasattr(classifier, "predict_proba")):
        # Get the predicted probabilities.
        proba = classifier.predict_proba(rowDf)[0]
        # Use the probability of the positive class if binary, else use the max probability.
        if (len(proba) == 2):
          Z[i, j] = proba[1]
        else:
          Z[i, j] = np.max(proba)
      else:
        # Use the predicted class if predict_proba is not available.

        Z[i, j] = classifier.predict(rowDf)[0]
  # Set the x-axis label.
  xLabel = feature1
  # Set the y-axis label.
  yLabel = feature2
  # Set the z-axis label depending on the classifier type.
  zLabel = "Predicted Probability" if (hasattr(classifier, "predict_proba")) else "Predicted Class"

  # Check which backend to use for plotting.
  if (backend == "matplotlib"):
    # Import matplotlib and 3D plotting toolkit.
    from mpl_toolkits.mplot3d import Axes3D
    # Create a new figure for the plot.
    fig = plt.figure(figsize=(8, 6))
    # Plot a 3D surface if requested.
    if (plotType == "surface"):
      # Add a 3D subplot.
      ax = fig.add_subplot(111, projection="3d")
      # Plot the surface.
      surf = ax.plot_surface(f1Mesh, f2Mesh, Z, cmap="viridis", edgecolor="none", alpha=0.85)
      # Set the x-axis label with font size.
      ax.set_xlabel(xLabel, fontsize=fontSize)
      # Set the y-axis label with font size.
      ax.set_ylabel(yLabel, fontsize=fontSize)
      # Set the z-axis label with font size.
      ax.set_zlabel(zLabel, fontsize=fontSize)
      # Set the plot title with font size.
      ax.set_title(f"Interaction Effect: {feature1} vs {feature2}", fontsize=fontSize + 2)
      # Add a colorbar to the plot.
      fig.colorbar(surf, shrink=0.5, aspect=10)
    else:
      # Plot a filled contour plot if requested.
      cp = plt.contourf(f1Mesh, f2Mesh, Z, cmap="viridis")
      # Set the x-axis label with font size.
      plt.xlabel(xLabel, fontsize=fontSize)
      # Set the y-axis label with font size.
      plt.ylabel(yLabel, fontsize=fontSize)
      # Set the plot title with font size.
      plt.title(f"Interaction Effect: {feature1} vs {feature2}", fontsize=fontSize + 2)
      # Add a colorbar to the plot.

      plt.colorbar(cp)
    # Adjust the layout for better appearance.
    plt.tight_layout()

    if (title and len(title) > 0):
      plt.suptitle(title, fontsize=fontSize + 4)  # Set overall title if provided.
      plt.subplots_adjust(top=0.9)  # Adjust the top to fit the suptitle.

    # Save the plot if requested using centralized helper.
    if (save):
      try:
        SaveMatplotlibFigure(
          os.path.splitext(str(fileName))[0], fig=fig, dpi=dpi,
          show=False, exportPdf=True, exportPng=True
        )
      except Exception as e:
        fprint(f"Error saving plot: {e}")

    # Show the plot if requested.
    if (display):
      plt.show()

    # Close the plot to free memory.
    plt.close(fig)

    # Print a message indicating where the plot was saved.
    fprint(f"[Interaction Effect Plot] Saved to {fileName}")
    # Return the figure object.
    return fig
  else:
    # Import plotly for interactive plotting.
    import plotly.graph_objs as go
    import plotly.io as pio

    # Create a plotly surface plot if requested.
    if (plotType == "surface"):
      fig = go.Figure(data=[go.Surface(z=Z, x=f1Grid, y=f2Grid, colorscale="Viridis")])
    else:
      # Create a plotly contour plot if requested.
      fig = go.Figure(
        data=[
          go.Contour(z=Z, x=f1Grid, y=f2Grid, colorscale="Viridis", contours_coloring="heatmap")
        ]
      )

    # Update the layout with axis labels and font size.
    fig.update_layout(
      title=f"Interaction Effect: {feature1} vs {feature2}",
      scene=dict(
        xaxis_title=xLabel,
        yaxis_title=yLabel,
        zaxis_title=zLabel,
        xaxis=dict(title_font=dict(size=fontSize)),
        yaxis=dict(title_font=dict(size=fontSize)),
        zaxis=dict(title_font=dict(size=fontSize)),
      ),
      font=dict(size=fontSize),
      margin=dict(l=0, r=0, b=0, t=40),
    )

    if (title and len(title) > 0):
      fig.update_layout(title=title)  # Set overall title if provided.

    # Save the plot as an interactive HTML file if requested.
    if (save):
      # Save the plot as an interactive HTML file.
      pio.write_html(fig, file=fileName, auto_open=display)
      # Print a message indicating where the plot was saved.
      fprint(f"[Interaction Effect Plot] Saved to {fileName}")

    if (display):
      fig.show()  # Show the plot if requested.

    # Return the figure object.
    return fig


def PlotCalibrationCurveFromModel(
  classifier,
  X,
  y,
  classNames=None,
  nBins=10,
  strategy="uniform",
  title="Calibration Curve",
  save=False,
  fileName="CalibrationCurve.pdf",
  display=True,
  fontSize=12,
  plotHistogram=False,
  returnFig=False,
  cmap=None,
  dpi=720,
):
  r'''
  Plot calibration curves to evaluate how well predicted probabilities align with observed outcomes.

  Parameters:
    classifier: Trained classifier with predict_proba method.
    X (pandas.DataFrame or numpy.ndarray): Feature matrix.
    y (array-like): True labels.
    classNames (list or None): List of class names. If None, inferred from classifier.
    nBins (int): Number of bins to discretize the [0, 1] interval. Default is 10.
    strategy (str): Binning strategy ("uniform" or "quantile"). Default is "uniform".
    title (str): Title of the plot. Default is "Calibration Curve".
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "CalibrationCurve.pdf".
    display (bool): Whether to display the plot. Default is True.
    fontSize (int): Font size for labels and title. Default is 12.
    plotHistogram (bool): Whether to plot a histogram of predicted probabilities below the calibration curve. Default is False.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    cmap (str or Colormap or None): Colormap to use for the curves. If None, uses "tab10". Default is None.
    dpi (int): DPI for saving the figure. Default is 720.


  Returns:
    None or matplotlib.figure.Figure: The figure object if returnFig is True, otherwise None.

  Notes:
    - For binary classification, plots the calibration curve for the positive class.
    - For multiclass, plots one-vs-rest calibration curves for each class.
    - The plot is saved to fileName and optionally displayed.
    - If plotHistogram is True, a histogram of predicted probabilities is shown below the calibration curve.
    - For best results, use with probabilistic models and sufficient sample size per bin.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    X = ...  # Load or create your feature DataFrame.
    y = ...  # Load or create your true labels.
    classifier = ...  # Load or train your classifier.
    classNames = []  # Specify class names.

    pm.PlotCalibrationCurveFromModel(
      classifier, X, y,
      classNames=classNames,
      nBins=10,
      strategy="uniform",
      title="Calibration Curve",
      save=True,
      fileName="CalibrationCurve.pdf",
      display=True,
      fontSize=14,
      plotHistogram=True,
      returnFig=False,
      cmap="tab20"
    )

  Raises:
    ValueError: See the parameter validation above.

  '''

  from sklearn.calibration import calibration_curve

  # Check if classifier supports predict_proba.
  if (not hasattr(classifier, "predict_proba")):
    raise ValueError("Classifier must support 'predict_proba' for calibration curves.")
  # Check if X and y are not None.
  if (X is None or y is None):
    raise ValueError("X and y must not be None.")
  # Check if X and y are not empty.
  if (len(X) == 0 or len(y) == 0):
    raise ValueError("X and y must not be empty.")

  # Convert y to numpy array.
  y = np.array(y)
  # Get predicted probabilities from classifier.
  yProb = classifier.predict_proba(X)
  # Get number of classes.
  nClasses = yProb.shape[1] if (len(yProb.shape) > 1) else 2
  # Check if there are at least two classes.
  if (nClasses < 2):
    raise ValueError("Calibration curve requires at least two classes.")

  # Infer class names if not provided.
  if (classNames is None):
    if (hasattr(classifier, "classes_")):
      classNames = [str(c) for c in classifier.classes_]
    else:
      classNames = [str(i) for i in range(nClasses)]

  # Prepare figure and axes.
  if (plotHistogram):
    fig, (ax1, ax2) = plt.subplots(
      2, 1,
      figsize=(8, 8),
      gridspec_kw={"height_ratios": [2, 1]},
    )
  else:
    fig, ax1 = plt.subplots(figsize=(8, 6))
    ax2 = None

  # # Get color map for plotting.
  # if (cmap is None):
  # cmapObj = plt.get_cmap("tab10", nClasses).
  # elif (isinstance(cmap, str)):
  # cmapObj = plt.get_cmap(cmap, nClasses).
  # else:
  # cmapObj = cmap.
  #
  # # Pick random colors from the colormap for each class.
  # colorIndices = random.sample(range(cmapObj.N), nClasses) if cmapObj.N >= nClasses else list(range(nClasses)).
  # random.shuffle(colorIndices).
  # colors = [cmapObj(i) for i in colorIndices].

  # Get colors from the specified colormap.
  if (cmap is None):
    cmap = "Blues"
  elif (cmap.lower() == "random"):
    cmap = GetRandomCMAPalette()
  # colors = [cmap(i / numClasses) for i in range(numClasses)].
  colors = GetCmapColors(cmap, nClasses)

  # Initialize lines and labels lists.
  lines = []
  labels = []

  # Plot calibration curve(s).
  for i in range(nClasses):
    # For binary classification, plot only the positive class.
    if (nClasses == 2):
      prob = yProb[:, 1]
      yTrue = (y == classifier.classes_[1]) if (hasattr(classifier, "classes_")) else (y == 1)
      label = f"{classNames[1]} (n={np.sum(yTrue)})" if (len(classNames) > 1) else "Class 1"
      fracPos, meanPred = calibration_curve(yTrue, prob, n_bins=nBins, strategy=strategy)
      line, = ax1.plot(meanPred, fracPos, marker="o", label=label, color=colors[1 % len(colors)])
      lines.append(line)
      labels.append(label)
      if (plotHistogram and ax2 is not None):
        ax2.hist(prob, range=(0, 1), bins=nBins, color=colors[1 % len(colors)], alpha=0.6, label=label)
      break
    else:
      prob = yProb[:, i]
      yTrue = (y == i) if (not hasattr(classifier, "classes_")) else (y == classifier.classes_[i])
      label = f"{classNames[i]} (n={np.sum(yTrue)})"
      fracPos, meanPred = calibration_curve(yTrue, prob, n_bins=nBins, strategy=strategy)
      line, = ax1.plot(meanPred, fracPos, marker="o", label=label, color=colors[i % len(colors)])
      lines.append(line)
      labels.append(label)
      if (plotHistogram and ax2 is not None):
        ax2.hist(prob, range=(0, 1), bins=nBins, color=colors[i % len(colors)], alpha=0.6, label=label)

  # Plot perfectly calibrated line.
  ax1.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
  ax1.set_xlabel("Mean Predicted Probability", fontsize=fontSize)
  ax1.set_ylabel("Fraction of Positives", fontsize=fontSize)
  ax1.set_title("Calibration Curve", fontsize=fontSize + 2)
  ax1.legend(fontsize=fontSize)
  ax1.grid(True, alpha=0.3)

  if (plotHistogram and ax2 is not None):
    ax2.set_xlabel("Predicted Probability", fontsize=fontSize)
    ax2.set_ylabel("Count", fontsize=fontSize)
    ax2.set_title("Predicted Probability Histogram", fontsize=fontSize)
    ax2.legend(fontsize=fontSize)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
  else:
    plt.tight_layout()

  if (title and len(title) > 0):
    plt.suptitle(title, fontsize=fontSize + 4)
    plt.subplots_adjust(top=0.9)

  # Save the plot if requested.
  if (save):  # Save the plot.
    ext = fileName.split(".")[-1]
    if (ext.lower() == "pdf"):
      try:
        fig.savefig(fileName, dpi=dpi, bbox_inches="tight")
      except Exception as e:
        fprint(f"Error saving plot: {e}")
    fig.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

  if (display):
    plt.show()

  plt.close(fig)
  fprint(f"[Calibration Curve] Saved to {fileName}")

  if (returnFig):
    return fig
  return None


def PlotCalibrationCurve(
  probs,
  labels,
  nBins=10,
  title="Calibration Curve",
  fontSize=14,
  figSize=(6, 6),
  display=True,
  save=False,
  fileName="CalibrationCurve.pdf",
  dpi=720,
  returnFig=False,
  color="blue",
):
  r'''
  Plot calibration curve given predicted probabilities and true labels.

  Parameters:
    probs (numpy.ndarray): Predicted probabilities of shape (nSamples, nClasses).
    labels (array-like): True labels of shape (nSamples,).
    nBins (int): Number of bins to discretize the [0, 1] interval. Default is 10.
    title (str): Title of the plot. Default is "Calibration Curve".
    fontSize (int): Font size for labels and title. Default is 14.
    figSize (tuple): Figure size in inches. Default is (6, 6).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "CalibrationCurve.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    color (str): Color of the calibration curve. Default is "blue".


  Returns:
    tuple: (binCenters, accuracy, confidence, support) where:
      - binCenters (numpy.ndarray): Centers of the bins.
      - accuracy (numpy.ndarray): Accuracy in each bin.
      - confidence (numpy.ndarray): Average confidence in each bin.
      - support (numpy.ndarray): Number of samples in each bin.

  Notes:
    - The function computes the calibration data and plots the calibration curve.
    - The plot is saved to fileName and optionally displayed.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    # Example predicted probabilities and true labels.
    probs = np.array([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6], [0.9, 0.1]])
    labels = np.array([1, 0, 1, 0])

    pm.PlotCalibrationCurve(
      probs, labels,
      nBins=5,
      title="Calibration Curve Example",
      fontSize=12,
      figSize=(5, 5),
      display=True,
      save=True,
      fileName="CalibrationCurveExample.pdf",
      dpi=300,
      returnFig=False,
      color="green"
    )

  '''

  # Compute calibration data.
  labels = np.asarray(labels)
  confidences = np.max(probs, axis=1)
  preds = np.argmax(probs, axis=1)
  bins = np.linspace(0.0, 1.0, nBins + 1)
  binCenters = 0.5 * (bins[:-1] + bins[1:])
  acc = np.zeros(nBins)
  conf = np.zeros(nBins)
  support = np.zeros(nBins, dtype=int)
  for i in range(nBins):
    mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
    support[i] = np.sum(mask)

    # Calculate accuracy and confidence for the bin.
    if (support[i] > 0):
      acc[i] = np.mean(preds[mask] == labels[mask])
      conf[i] = np.mean(confidences[mask])
    else:
      acc[i] = np.nan
      conf[i] = np.nan

  # Plotting.
  if (display or save or returnFig):
    plt.figure(figsize=figSize)
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    plt.plot(conf, acc, marker="o", color=color, label="Model")
    plt.xlabel("Confidence", fontsize=fontSize)
    plt.ylabel("Accuracy", fontsize=fontSize)
    plt.title(title, fontsize=fontSize)

    # Add grid, limits, and legend.
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.grid(True)
    plt.legend(fontsize=fontSize)
    plt.tight_layout()

    # Save the plot if requested.
    if (save):
      try:
        ext = os.path.splitext(str(fileName))[1].lower()
      except Exception:
        ext = ""
      SaveMatplotlibFigure(
        os.path.splitext(str(fileName))[0], fig=plt.gcf(), dpi=dpi,
        exportPdf=(ext in (".pdf", ".svg")), exportPng=True
      )

    # Display the plot if requested.
    if (display):
      plt.show()

    # Close the plot to free memory.
    plt.close()

    if (returnFig):
      return plt.gcf(), binCenters, acc, conf, support

  return binCenters, acc, conf, support


def PlotTopKAccuracyCurve(
  probs,
  labels,
  maxK=10,
  title="Top-k Accuracy Curve",
  figSize=(6, 6),
  save=False,
  fileName="TopKAccuracyCurve.pdf",
  display=True,
  fontSize=12,
  returnFig=False,
  dpi=720,
  color="blue",
):
  r'''
  Plot Top-k accuracy curve given predicted probabilities and true labels.

  Parameters:
    probs (numpy.ndarray): Predicted probabilities of shape (nSamples, nClasses).
    labels (array-like): True labels of shape (nSamples,).
    maxK (int): Maximum value of k for Top-k accuracy. Default is 10.
    title (str): Title of the plot. Default is "Top-k Accuracy Curve".
    figSize (tuple): Figure size in inches. Default is (6, 6).
    save (bool): Whether to save the plot to fileName. Default is False.
    fileName (str): File name to save the plot. Default is "TopKAccuracyCurve.pdf".
    display (bool): Whether to display the plot. Default is True.
    fontSize (int): Font size for labels and title. Default is 12.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    dpi (int): DPI for saving the figure. Default is 720.
    color (str): Color of the Top-k accuracy curve. Default is "blue".


  Returns:
    None or matplotlib.figure.Figure: The figure object if returnFig is True, otherwise None.

  Notes:
    - The function computes Top-k accuracy for k=1 to maxK and plots the curve.
    - The plot is saved to fileName and optionally displayed.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    # Example predicted probabilities and true labels.
    probs = np.array([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6], [0.9, 0.1]])
    labels = np.array([1, 0, 1, 0])

    pm.PlotTopKAccuracyCurve(
      probs, labels,
      maxK=2,
      title="Top-k Accuracy Curve Example",
      figSize=(5, 5),
      save=True,
      fileName="TopKAccuracyCurveExample.pdf",
      display=True,
      fontSize=12,
      returnFig=False,
      dpi=300,
      color="green"
    )

  '''

  labels = np.asarray(labels)
  probs = np.asarray(probs)

  N, C = probs.shape
  ks = list(range(1, min(maxK, C) + 1))

  topkAcc = []
  order = np.argsort(probs, axis=1)[:, ::-1]  # Descending.

  for k in ks:
    topk = order[:, :k]
    hits = np.any(topk == labels[:, None], axis=1)
    topkAcc.append(np.mean(hits))

  if (save or display or returnFig):
    plt.figure(figsize=figSize)
    plt.plot(ks, topkAcc, marker="o", color=color)
    plt.xlabel("k", fontsize=fontSize)
    plt.ylabel("Accuracy", fontsize=fontSize)
    plt.title(title, fontsize=fontSize + 2)
    plt.xticks(ks, fontsize=fontSize)
    plt.tight_layout()
    plt.grid(True, linestyle=":", alpha=0.4)

    # Save the plot if requested.
    if (save):
      ext = fileName.split(".")[-1]
      if (ext.lower() == "pdf"):
        try:
          plt.savefig(fileName, dpi=dpi, bbox_inches="tight")
        except Exception as e:
          fprint(f"Error saving plot: {e}")
      plt.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

    # Display the plot if requested.
    if (display):
      plt.show()

    # Close the plot to free memory.
    plt.close()

    if (returnFig):
      return plt.gcf()


def PlotTrainingHistory(
  history,  # Dictionary containing training history.
  title,  # Title of the plot.
  metrics=("loss",),  # Tuple or list of metrics to plot.
  xLabel="Epochs",  # Label for x-axis.
  fontSize=14,  # Font size for labels and title.
  save=False,  # Whether to save the plot.
  savePath=None,  # Path to save the plot.
  dpi=720,  # DPI for saving the figure.
  colors=None,  # Optional dict of colors for each metric.
  labels=None,  # Optional dict of labels for each metric.
  display=True,  # Whether to display the plot.
  figSize=(10, 5),  # Figure size.
  returnFig=False,  # Whether to return the figure object.
  smooth=True,  # Whether to apply smoothing to the curves.
  smoothFactor=0.6,  # Smoothing factor for curves (0 to 1).
):
  r'''
  Plot training history metrics (e.g., loss, accuracy) for train and validation sets.

  Parameters:
    history (dict): Dictionary containing training history with keys like "train_loss", "val_loss", etc.
    title (str): Title of the plot.
    metrics (tuple or list): Metrics to plot (e.g., ("loss", "accuracy")). Default is ("loss",).
    xLabel (str): Label for x-axis. Default is "Epochs".
    fontSize (int): Font size for labels and title. Default is 14.
    save (bool): Whether to save the plot. Default is False.
    savePath (str or None): Path to save the plot. Default is None.
    dpi (int): DPI for saving the figure. Default is 720.
    colors (dict or None): Optional dict mapping metric names to colors.
    labels (dict or None): Optional dict mapping metric names to custom labels.
    display (bool): Whether to display the plot. Default is True.
    figSize (tuple): Figure size in inches. Default is (10, 5).
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    smooth (bool): Whether to apply smoothing to the curves. Default is True.
    smoothFactor (float): Smoothing factor for curves (0 to 1). Default is 0.6.


  Returns:
    matplotlib.figure.Figure or None: The figure object if returnFig is True, otherwise None.

  Notes:
    - Supports plotting multiple metrics for both training and validation.
    - Custom colors and labels can be provided for each metric.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    history = {
      "train_loss": [0.8, 0.6, 0.4],
      "val_loss": [0.9, 0.7, 0.5],
      "train_accuracy": [0.5, 0.7, 0.9],
      "val_accuracy": [0.4, 0.6, 0.8]
    }
    pm.HistoryPlotter(
      history,
      title="Training History",
      metrics=("loss", "accuracy"),
      save=True,
      savePath="HistoryPlot.pdf"
    )

  '''

  # Check if any output action is requested.
  if (save or display or returnFig):
    # Create a new figure with the specified size.
    fig = plt.figure(figsize=figSize)
    # Set default colors if not provided.
    if (colors is None):
      # Define a list of default colors.
      defaultColors = ["blue", "orange", "green", "red", "purple", "brown"]
      # Initialize the colors dictionary.
      colors = {}
      # Iterate over the metrics to assign colors.
      for idx, metric in enumerate(metrics):
        # Assign a color for the training metric.
        colors[f"train_{metric}"] = defaultColors[idx % len(defaultColors)]
        # Assign a color for the validation metric.
        colors[f"val_{metric}"] = defaultColors[(idx + 1) % len(defaultColors)]
    # Set default labels if not provided.
    if (labels is None):
      # Initialize the labels dictionary.
      labels = {}
      # Iterate over the metrics to assign labels.
      for metric in metrics:
        # Assign a label for the training metric.
        labels[f"train_{metric}"] = f"Train {metric.capitalize()}"
        # Assign a label for the validation metric.
        labels[f"val_{metric}"] = f"Validation {metric.capitalize()}"
    # Plot each metric for train and validation.
    for metric in metrics:
      # Construct the key for the training metric.
      trainKey = f"train_{metric}"
      # Construct the key for the validation metric.
      valKey = f"val_{metric}"
      # Get the values for the training metric from history.
      trainValues = history.get(trainKey, [])
      # Get the values for the validation metric from history.
      valValues = history.get(valKey, [])
      # Check if smoothing is requested.
      if (smooth):
        # Apply exponential moving average smoothing to training values.
        if (len(trainValues) > 0):
          # Initialize the smoothed training values with the first element.
          smoothedTrainValues = [trainValues[0]]
          # Iterate over the remaining training values.
          for i in range(1, len(trainValues)):
            # Calculate the smoothed value using the exponential moving average.
            smoothedTrainValues.append(
              smoothFactor * trainValues[i] + (1 - smoothFactor) * smoothedTrainValues[-1]
            )
          # Replace the original training values with the smoothed values.
          trainValues = smoothedTrainValues
        # Apply exponential moving average smoothing to validation values.
        if (len(valValues) > 0):
          # Initialize the smoothed validation values with the first element.
          smoothedValValues = [valValues[0]]
          # Iterate over the remaining validation values.
          for i in range(1, len(valValues)):
            # Calculate the smoothed value using the exponential moving average.
            smoothedValValues.append(
              smoothFactor * valValues[i] + (1 - smoothFactor) * smoothedValValues[-1]
            )
          # Replace the original validation values with the smoothed values.
          valValues = smoothedValValues
      # Check if the training metric exists in the history.
      if (trainKey in history):
        # Plot the training metric.
        plt.plot(
          trainValues,
          label=labels.get(trainKey, trainKey),
          color=colors.get(trainKey, None)
        )
      # Check if the validation metric exists in the history.
      if (valKey in history):
        # Plot the validation metric.
        plt.plot(
          valValues,
          label=labels.get(valKey, valKey),
          color=colors.get(valKey, None)
        )
    # Set the plot title.
    plt.title(title, fontsize=fontSize * 1.2)
    # Set the x-axis label.
    plt.xlabel(xLabel.capitalize(), fontsize=fontSize)
    # Check if there is only one metric to set a specific y-axis label.
    if (len(metrics) == 1):
      # Set the y-axis label to the metric name.
      plt.ylabel(metrics[0].capitalize(), fontsize=fontSize)
    else:
      # Set a generic y-axis label for multiple metrics.
      plt.ylabel("Metric Value", fontsize=fontSize)
    # Tighten the layout to minimize wasted space.
    plt.tight_layout()
    # Add a legend to the plot.
    plt.legend()
    # Add grid lines to the plot.
    plt.grid()
    # Check if the plot needs to be saved.
    if (save and savePath):
      # Get the file extension from the save path.
      ext = savePath.split(".")[-1]
      # Check if the extension is pdf.
      if (ext.lower() == "pdf"):
        # Try to save the plot as a pdf.
        try:
          # Save the figure to the specified path.
          plt.savefig(savePath, dpi=dpi, bbox_inches="tight")
          # Catch any exceptions that occur during saving.
        except Exception as e:
          # Print the error message.
          fprint(f"Error saving plot: {e}")
      # Save the figure as a png as well.
      plt.savefig(savePath.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")
    # Check if the plot needs to be displayed.
    if (display):
      # Display the plot.
      plt.show()
      # Close the plot to free memory.
      plt.close(fig)
    # Check if the figure object needs to be returned.
    if (returnFig):
      # Return the created figure object.
      return fig
    # Return None if the figure object is not requested.
    return None


# Back-compat alias: HistoryPlotter was a function named like a class.
HistoryPlotter = PlotTrainingHistory


def PlotTrainingLossLog(
  history,  # Dictionary containing training history.
  title="Training Loss Log",  # Title of the plot.
  xLabel="Epochs",  # Label for x-axis.
  fontSize=14,  # Font size for labels and title.
  save=False,  # Whether to save the plot.
  savePath=None,  # Path to save the plot.
  dpi=720,  # DPI for saving the figure.
  display=True,  # Whether to display the plot.
  figSize=(10, 5),  # Figure size.
  returnFig=False,  # Whether to return the figure object.
):
  r'''
  Plot training loss on a logarithmic scale.

  Parameters:
    history (dict): Dictionary containing training history with keys like "TrainLoss", "ValLoss", etc.
    title (str): Title of the plot. Default is "Training Loss Log".
    xLabel (str): Label for x-axis. Default is "Epochs".
    fontSize (int): Font size for labels and title. Default is 14.
    save (bool): Whether to save the plot. Default is False.
    savePath (str or None): Path to save the plot. Default is None.
    dpi (int): DPI for saving the figure. Default is 720.
    display (bool): Whether to display the plot. Default is True.
    figSize (tuple): Figure size in inches. Default is (10, 5).
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The axes object, figure object if returnFig is True, otherwise None.

  Notes:
    - The function plots training and validation loss on a logarithmic scale for better visualization of loss trends.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    history = {
      "TrainLoss": [0.8, 0.6, 0.4],
      "ValLoss": [0.9, 0.7, 0.5]
    }
    pm.PlotTrainingLossLog(
      history,
      title="Training Loss Log",
      save=True,
      savePath="TrainingLossLog.pdf"
    )

  '''
  # Get the training loss values from the history dictionary.
  trainValues = history.get("TrainLoss", [])
  # Get the validation loss values from the history dictionary.
  valValues = history.get("ValLoss", [])
  # Check if there is data to plot.
  if (len(trainValues) == 0 and len(valValues) == 0):
    # Print a warning message if no data is found.
    fprint("No loss data found in history.")
    # Return None since there is nothing to plot.
    return None
  # Create a new figure with the specified size.
  fig = plt.figure(figsize=figSize)
  # Plot the training loss on a logarithmic scale.
  if (len(trainValues) > 0):
    # Plot the training loss values.
    plt.plot(trainValues, label="Train Loss", color="blue")
  # Plot the validation loss on a logarithmic scale.
  if (len(valValues) > 0):
    # Plot the validation loss values.
    plt.plot(valValues, label="Validation Loss", color="orange")
  # Set the y-axis to a logarithmic scale.
  plt.yscale("log")
  # Set the plot title with the specified font size.
  plt.title(title, fontsize=fontSize)
  # Set the x-axis label with the specified font size.
  plt.xlabel(xLabel, fontsize=fontSize)
  # Set the y-axis label.
  plt.ylabel("Loss (Log Scale)", fontsize=fontSize)
  # Add a legend to the plot.
  plt.legend(fontsize=fontSize)
  # Add grid lines to the plot.
  plt.grid(True, which="both", linestyle="--", linewidth=0.5)
  # Tighten the layout to minimize wasted space.
  plt.tight_layout()
  # Check if the plot needs to be saved.
  if (save and savePath):
    # Get the file extension from the save path.
    ext = savePath.split(".")[-1]
    # Check if the extension is pdf.
    if (ext.lower() == "pdf"):
      # Try to save the plot as a pdf.
      try:
        # Save the figure to the specified path.
        plt.savefig(savePath, dpi=dpi, bbox_inches="tight")
        # Catch any exceptions that occur during saving.
      except Exception as e:
        # Print the error message.
        fprint(f"Error saving plot: {e}")
      # Save the figure as a png as well.
      plt.savefig(savePath.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")
  # Check if the plot needs to be displayed.
  if (display):
    # Display the plot.
    plt.show()
    # Close the plot to free memory.
    plt.close(fig)
  # Check if the figure object needs to be returned.
  if (returnFig):
    # Return the current figure object.
    return fig
  # Return None if the figure object is not requested.
  return None


def PlotMetricCurve(
  dataToPlot,  # Data to plot.
  xData=None,  # X-axis data.
  title="Metric Curve",  # Title of the plot.
  xLabel="X",  # X-axis label.
  yLabel="Y",  # Y-axis label.
  fontSize=15,  # Font size.
  xTicks=None,  # X-axis ticks.
  yTicks=None,  # Y-axis ticks.
  xTicksRotation=0,  # X-axis ticks rotation.
  yTicksRotation=0,  # Y-axis ticks rotation.
  save=False,  # Whether to save the plot.
  savePath=None,  # Path to save the plot.
  dpi=720,  # DPI for saving the figure.
  display=True,  # Whether to display the plot.
  figSize=(5, 5),  # Figure size.
  returnFig=False,  # Whether to return the figure object.
):
  r'''
  Plot a metric curve given data and optional x-axis values.

  Parameters:
    dataToPlot (array-like): Data to plot on the y-axis.
    xData (array-like or None): Data for the x-axis. If None, uses indices of dataToPlot. Default is None.
    title (str): Title of the plot. Default is "Metric Curve".
    xLabel (str): Label for the x-axis. Default is "X".
    yLabel (str): Label for the y-axis. Default is "Y".
    fontSize (int): Font size for labels and title. Default is 15.
    xTicks (array-like or None): Ticks for the x-axis. Default is None.
    yTicks (array-like or None): Ticks for the y-axis. Default is None.
    xTicksRotation (int): Rotation angle for x-axis ticks. Default is 0.
    yTicksRotation (int): Rotation angle for y-axis ticks. Default is 0.
    save (bool): Whether to save the plot. Default is False.
    savePath (str or None): Path to save the plot. Default is None.
    dpi (int): DPI for saving the figure. Default is 720.
    display (bool): Whether to display the plot. Default is True.
    figSize (tuple): Figure size in inches. Default is (5, 5).
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The figure object if returnFig is True, otherwise None

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import PlotMetricCurve

    # Plot a metric curve given data and optional x-axis values.
    result = PlotMetricCurve(dataToPlot=[1, 2, 3])
    print(result)

  '''

  # Get old font size.
  oldFontSize = plt.rcParams.get("font.size")

  # Update the overall font size.
  plt.rcParams.update({"font.size": fontSize})

  # Create a figure.
  plt.figure(1, figsize=figSize)

  # Plot the data.
  if (xData is None):
    xData = np.arange(len(dataToPlot))

  # Plot the data.
  plt.plot(xData, dataToPlot)

  # Set the x- and y-labels.
  plt.xlabel(xLabel, fontsize=fontSize)
  plt.ylabel(yLabel, fontsize=fontSize)

  # Set the title of the plot.
  plt.title(title, fontsize=fontSize)

  # Set the x- and y-ticks.
  if (xTicks is not None):
    plt.xticks(xTicks, rotation=xTicksRotation, fontsize=fontSize)
  if (yTicks is not None):
    plt.yticks(yTicks, rotation=yTicksRotation, fontsize=fontSize)

  plt.grid()  # Show the grid.
  plt.tight_layout()  # Tight the layout to ignore wasted spaces.

  # Save the plot if requested.
  if (save and savePath):  # Save plot.
    ext = savePath.split(".")[-1]
    if (ext.lower() == "pdf"):
      try:
        plt.savefig(savePath, dpi=dpi, bbox_inches="tight")
      except Exception as e:
        fprint(f"Error saving plot: {e}")
    plt.savefig(savePath.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

  # Display the plot if requested.
  if (display):  # Display plot.
    plt.show()

  plt.close()  # Close the plot.

  # Restore the old font size.
  plt.rcParams.update({"font.size": oldFontSize})

  # Return the figure or axes object if requested.
  if (returnFig):
    return plt.gcf()  # Return figure object.


def PlotCumulativeGainLiftChart(
  yTrue,
  yScores,
  posLabel=1,
  title="Cumulative Gain & Lift Chart",
  classNames=None,
  figsize=(10, 5),
  fontSize=14,
  display=True,
  save=False,
  fileName="CumulativeGainLiftChart.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot Cumulative Gain and Lift charts to visualize model effectiveness for ranking tasks.

  Parameters:
    yTrue (array-like): True binary labels.
    yScores (array-like): Target scores/probabilities for the positive class.
    posLabel (int or str): The label of the positive class. Default is 1.
    title (str): Plot title. Default is "Cumulative Gain & Lift Chart".
    classNames (list or None): Optional class names for legend. Default is None.
    figsize (tuple): Figure size. Default is (10, 5).
    fontSize (int): Font size for labels and title. Default is 14.
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "CumulativeGainLiftChart.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object(s) if returnFig is True, otherwise None.

  Notes:
    - The Cumulative Gain chart shows the proportion of positives captured as more samples are included, sorted by model score.
    - The Lift chart shows the improvement over random selection at each proportion of the sample.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    yTrue = [0, 1, 1, 0, 1, 0, 1, 0, 1, 0]
    yScores = [0.1, 0.8, 0.7, 0.2, 0.9, 0.3, 0.6, 0.4, 0.5, 0.05]
    pm.PlotCumulativeGainLiftChart(
      yTrue, yScores,
      title="Model Ranking Effectiveness",
      display=True,
      save=False
    )

  '''

  # Convert the inputs to numpy arrays.
  yTrue = np.array(yTrue)
  yScores = np.array(yScores)

  # Find the number of samples and sort by predicted scores.
  numSamples = len(yTrue)
  order = np.argsort(-yScores)
  # Sort true labels according to the order of predicted scores.
  yTrueSorted = yTrue[order]
  # Calculate cumulative positives and proportions.
  positives = (yTrueSorted == posLabel).astype(int)
  cumPositives = np.cumsum(positives)
  # Calculate total positives, proportion of samples, and proportion of positives captured.
  totalPositives = np.sum(positives)
  percSamples = np.arange(1, numSamples + 1) / numSamples
  percPositives = cumPositives / totalPositives

  # Cumulative Gain Chart.
  fig, ax1 = plt.subplots(figsize=figsize)
  ax1.plot(percSamples, percPositives, label="Model", color="blue", lw=2)
  ax1.plot([0, 1], [0, 1], "--", color="gray", label="Random", lw=1.5)
  ax1.set_xlabel("Proportion of Samples", fontsize=fontSize)
  ax1.set_ylabel("Proportion of Positives Captured", fontsize=fontSize)
  ax1.set_title(f"{title} - Cumulative Gain", fontsize=fontSize + 2)
  ax1.legend(fontsize=fontSize * 0.9)
  ax1.grid(axis="y", alpha=0.2)
  plt.tight_layout()

  # Save the Cumulative Gain chart if requested.
  if (save):
    ext = fileName.split(".")[-1]
    if (ext.lower() == "pdf"):
      try:
        fig.savefig(fileName.replace(f".{ext}", "_CumulativeGain.pdf"), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        fprint(f"Error saving plot: {e}")
    fig.savefig(fileName.replace(f".{ext}", "_CumulativeGain.png"), dpi=dpi, bbox_inches="tight")

  # Display the Cumulative Gain chart if requested.
  if (display):
    plt.show()

  plt.close(fig)

  # Lift Chart.
  # Calculate lift, avoiding division by zero.
  lift = percPositives / percSamples
  lift[0] = lift[1]  # avoid inf at 0.

  # Create Lift chart.
  fig2, ax2 = plt.subplots(figsize=figsize)
  ax2.plot(percSamples, lift, label="Model", color="green", lw=2)
  ax2.axhline(1, color="gray", linestyle="--", label="Random")
  ax2.set_xlabel("Proportion of Samples", fontsize=fontSize)
  ax2.set_ylabel("Lift", fontsize=fontSize)
  ax2.set_title(f"{title} - Lift Chart", fontsize=fontSize + 2)
  ax2.legend(fontsize=fontSize * 0.9)
  ax2.grid(True, alpha=0.3)
  plt.tight_layout()

  # Save the Lift chart if requested.
  if (save):
    ext = fileName.split(".")[-1]
    if (ext.lower() == "pdf"):
      try:
        fig2.savefig(fileName.replace(".{ext}", "_Lift.pdf"), dpi=dpi, bbox_inches="tight")
      except Exception as e:
        fprint(f"Error saving plot: {e}")
    fig2.savefig(fileName.replace(".{ext}", "_Lift.png"), dpi=dpi, bbox_inches="tight")

  # Display the Lift chart if requested.
  if (display):
    plt.show()

  plt.close(fig2)

  if (returnFig):
    return fig, fig2

  return None


def PlotErrorAnalysis(
  yTrue,
  yPred,
  X=None,
  classNames=None,
  maxExamples=5,
  fontSize=12,
  figsize=(14, 10),
  display=True,
  save=False,
  fileName="ErrorAnalysis.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot error analysis showing examples of false positives, false negatives, true positives, and true negatives.

  Parameters:
    yTrue (array-like): True labels.
    yPred (array-like): Predicted labels.
    X (array-like, DataFrame, or None): Optional input samples to display. Default is None.
    classNames (list or None): Optional class names for display. Default is None.
    maxExamples (int): Max examples per error type to show. Default is 5.
    fontSize (int): Font size for text. Default is 12.
    figsize (tuple): Figure size. Default is (14, 10).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "ErrorAnalysis.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Shows up to `maxExamples` for each of FP, FN, TP, TN, with sample indices and optionally sample data.
    - Column widths are dynamically calculated based on actual content (class names, indices, samples).
    - Useful for qualitative error analysis and debugging.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    yTrue = [0, 1, 1, 0, 1, 0, 1, 0, 1, 0]
    yPred = [0, 1, 0, 0, 1, 1, 1, 0, 0, 0]
    PlotErrorAnalysis(
      yTrue, yPred,
      maxExamples=5,
      display=True,
      save=False
    )

  '''

  # Import required modules.
  import numpy as np
  import matplotlib.pyplot as plt
  from matplotlib.patches import Rectangle

  # Convert inputs to numpy arrays.
  yTrue = np.array(yTrue)
  yPred = np.array(yPred)

  # Set default class names for binary classification.
  if (classNames is None and len(np.unique(yTrue)) == 2):
    classNames = ["Negative", "Positive"]
  elif (classNames is None):
    classNames = [str(c) for c in np.unique(yTrue)]

  # Binary only for now.
  FPIdx = np.where((yTrue == 0) & (yPred == 1))[0]
  FNIdx = np.where((yTrue == 1) & (yPred == 0))[0]
  TPIdx = np.where((yTrue == 1) & (yPred == 1))[0]
  TNIdx = np.where((yTrue == 0) & (yPred == 0))[0]

  # Define error types with labels, indices, and background colors.
  types = [
    ("False Positives", FPIdx, "#FFCCCC"),
    ("False Negatives", FNIdx, "#FFE5B4"),
    ("True Positives", TPIdx, "#CCFFCC"),
    ("True Negatives", TNIdx, "#CCE5FF"),
  ]
  # Count errors for each type.
  errorCounts = [len(FPIdx), len(FNIdx), len(TPIdx), len(TNIdx)]
  # Define error labels for bar chart.
  errorLabels = ["FP", "FN", "TP", "TN"]
  # Define error colors for bar chart.
  errorColors = ["#FF6666", "#FFB266", "#66FF66", "#66B2FF"]
  # Define border colors for each block.
  borderColors = ["#CC0000", "#CC6600", "#00CC00", "#0066CC"]

  # Calculate dynamic column widths based on actual content.
  # Idx column width based on maximum index number.
  allIdxs = np.concatenate([FPIdx, FNIdx, TPIdx, TNIdx]) if (
    len(FPIdx) + len(FNIdx) + len(TPIdx) + len(TNIdx) > 0) else np.array([0])
  colWidthIdx = max(len(str(max(allIdxs))), 3) + 2
  # True/Pred column width based on maximum class name length.
  if (classNames is not None):
    maxClassNameLen = max(len(str(name)) for name in classNames)
    colWidthClass = maxClassNameLen * 0.9
  else:
    colWidthClass = 10
  # Sample column width if X is provided.
  colWidthSample = 40 if (X is not None) else 0

  # Create figure if saving, displaying, or returning.
  if (save or display or returnFig):
    # Create figure with specified size.
    fig = plt.figure(figsize=figsize)
    # Create grid specification with 3 rows and 2 columns.
    gs = fig.add_gridspec(3, 2, height_ratios=[0.6, 1.1, 1.1], hspace=0.35, wspace=0.25)

    # Top: summary bar chart.
    axBar = fig.add_subplot(gs[0, :])
    # Create bar chart with error counts.
    axBar.bar(errorLabels, errorCounts, color=errorColors, edgecolor="black", linewidth=1.5)
    # Add count labels on top of each bar.
    for i, count in enumerate(errorCounts):
      axBar.text(
        i, count + max(errorCounts) * 0.02,
        str(count),
        ha="center",
        va="bottom",
        fontsize=fontSize + 2,
        fontweight="bold"
      )
    # Set y-axis label.
    axBar.set_ylabel("Count", fontsize=fontSize, fontweight="bold")
    # Set title for bar chart.
    axBar.set_title("Error Type Counts", fontsize=fontSize + 4, fontweight="bold", pad=10)
    # Hide top and right spines.
    axBar.spines["top"].set_visible(False)
    axBar.spines["right"].set_visible(False)
    # Add grid lines for y-axis.
    axBar.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    # Set y-axis limit for better spacing.
    axBar.set_ylim(0, max(errorCounts) * 1.15 if max(errorCounts) > 0 else 1)

    # 2x2 grid for error examples.
    axes = [
      fig.add_subplot(gs[1, 0]),
      fig.add_subplot(gs[1, 1]),
      fig.add_subplot(gs[2, 0]),
      fig.add_subplot(gs[2, 1]),
    ]

    # Iterate over each error type.
    for i, (label, idxs, color) in enumerate(types):
      ax = axes[i]
      # Limit examples to maxExamples.
      n = min(maxExamples, len(idxs))
      # Get short label for title.
      shortLabel = errorLabels[i]
      # Set title with centered text and background color.
      ax.set_title(
        f"{shortLabel}: {label} (n={len(idxs)})",
        fontsize=fontSize + 2,
        fontweight="bold",
        backgroundcolor=color,
        pad=12,
        loc="center"
      )
      # Turn off axis.
      ax.axis("off")
      # Set background color for the block.
      ax.set_facecolor(color)

      # Add rectangle border around each block.
      rect = Rectangle(
        # (x, y) position of the rectangle in axes coordinates (0 to 1).
        (0.02, 0.02), 0.98, 0.98,
        fill=False,
        edgecolor=borderColors[i],
        linewidth=2,
        transform=ax.transAxes,
        clip_on=False
      )
      ax.add_patch(rect)

      # Handle case with no examples.
      if (n == 0):
        ax.text(0.5, 0.5, "None", ha="center", va="center", fontsize=fontSize, color="gray", fontweight="bold")
        continue

      # Calculate max class name length for this specific error type for row alignment.
      maxTrueLen = colWidthClass
      maxPredLen = colWidthClass
      for j in range(n):
        idx = idxs[j]
        tval = yTrue[idx]
        pval = yPred[idx]
        if (classNames is not None and len(classNames) > max(tval, pval)):
          maxTrueLen = max(maxTrueLen, len(str(classNames[tval])))
          maxPredLen = max(maxPredLen, len(str(classNames[pval])))

      # Build table header with dynamic column alignment.
      header = f"{'Idx':^{colWidthIdx}} | {'True':^{maxTrueLen}} | {'Pred':^{maxPredLen}}"
      if (X is not None):
        header += f" | {'Sample':<{colWidthSample}}"

      # Draw header background box.
      ax.text(
        0.03, 0.97, header,
        fontsize=fontSize * 0.90,
        fontweight="bold",
        va="top",
        family="monospace",
      )

      # Add each example row.
      for j in range(n):
        idx = idxs[j]
        tval = yTrue[idx]
        pval = yPred[idx]

        # Convert to class names if available.
        if (classNames is not None and len(classNames) > max(tval, pval)):
          tvalStr = str(classNames[tval])
          pvalStr = str(classNames[pval])
        else:
          tvalStr = str(tval)
          pvalStr = str(pval)

        # Format row text with dynamic column alignment based on content.
        row = f"{idx:^{colWidthIdx}} | {tvalStr:^{maxTrueLen}} | {pvalStr:^{maxPredLen}}"
        # Add sample data if X is provided.
        if (X is not None):
          sample = X.iloc[idx] if (hasattr(X, "iloc")) else X[idx]
          sampleStr = str(sample)

          # Limit sample string length for readability.
          if (len(sampleStr) > colWidthSample - 3):
            sampleStr = sampleStr[:colWidthSample - 6] + "..."
          row += f" | {sampleStr:<{colWidthSample}}"

        # Calculate row y-position.
        rowY = 0.88 - j * 0.10

        # Add row text with subtle background.
        ax.text(
          0.03, rowY, row,
          fontsize=fontSize * 0.90,
          va="top",
          family="monospace",
        )

    # Add main title.
    fig.suptitle("Error Analysis: FP, FN, TP, TN", fontsize=fontSize + 8, fontweight="bold", y=0.98)

    # Adjust layout.
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save the plot if requested.
    if (save):
      # Get file extension.
      ext = fileName.split(".")[-1]
      # Save as PDF if extension is pdf.
      if (ext.lower() == "pdf"):
        try:
          fig.savefig(fileName, dpi=dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
        except Exception as e:
          fprint(f"Error saving plot: {e}")
      # Also save as PNG.
      fig.savefig(
        fileName.replace(f".{ext}", ".png"),
        dpi=dpi, bbox_inches="tight",
        facecolor="white", edgecolor="none"
      )

    # Display the plot if requested.
    if (display):
      plt.show()

    # Close the figure.
    plt.close(fig)

    # Return figure if requested.
    if (returnFig):
      return fig

  return None


def PlotClasswisePRFBar(
  cm,
  classNames=None,
  title="Classwise Performance Metrics",
  fontSize=14,
  figsize=(8, 5),
  display=True,
  save=False,
  fileName="ClasswisePRFBar.pdf",
  dpi=720,
  returnFig=False,
  xAxisRotation=45,
):
  r'''
  Plot classwise Precision, Recall, and F1-score as a grouped bar chart.

  Parameters:
    cm (array-like): Confusion matrix (2D array).
    classNames (list or None): List of class names. If None, uses class indices.
    title (str): Plot title. Default is "Classwise Performance Metrics".
    fontSize (int): Font size for labels and title. Default is 14.
    figsize (tuple): Figure size. Default is (8, 5).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "ClasswisePRFBar.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.
    xAxisRotation (int): Rotation angle for x-axis labels. Default is 45.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Computes precision, recall, and F1-score from the confusion matrix.
    - Displays a grouped bar chart for each class.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    cm = [[50, 2, 1],
          [10, 45, 5],
          [0, 3, 47]]
    classNames = ["Class A", "Class B", "Class C"]
    pm.PlotClasswisePRFBar(
      cm, classNames=classNames,
      fontSize=12,
      figsize=(9, 6),
      display=True,
      save=True,
      fileName="ClasswisePRFBar.pdf",
      dpi=300,
      returnFig=False
    )

  '''

  cm = np.array(cm)
  numClasses = cm.shape[0]

  if (classNames is None):
    classNames = [str(i) for i in range(numClasses)]

  pm = CalculatePerformanceMetrics(
    cm,  # Confusion matrix (2D list or numpy array).
    eps=1e-10,  # Small value to avoid division by zero.
    addWeightedAverage=True,  # Whether to include weighted averages in the output.
    addPerClass=True,  # Whether to include per-class metrics in the output.
  )
  precision, recall, f1, specificity, accuracy, bac = [], [], [], [], [], []
  for i in range(numClasses):
    precision.append(pm[f"Class {i} Precision"])
    recall.append(pm[f"Class {i} Recall"])
    f1.append(pm[f"Class {i} F1"])
    specificity.append(pm[f"Class {i} Specificity"])
    accuracy.append(pm[f"Class {i} Accuracy"])
    bac.append(pm[f"Class {i} BAC"])

  metrics = np.vstack([precision, recall, f1, specificity, accuracy, bac])
  labels = ["Precision", "Recall", "F1", "Specificity", "Accuracy", "BAC"]

  x = np.arange(numClasses)
  width = 0.15

  fig, ax = plt.subplots(figsize=figsize)

  for i in range(metrics.shape[0]):
    ax.bar(
      x + i * width,  # Shift x position for each metric.
      metrics[i],  # Metric values for each class.
      width,  # Bar width.
      label=labels[i],  # Label for legend.
      edgecolor="black"  # Add border around bars.
    )

  ax.set_xticks(x + width * 2.5)  # Center x-ticks between groups.
  ax.set_xticklabels(classNames, fontsize=fontSize, rotation=xAxisRotation)  # Set x-tick labels and rotation.
  ax.set_ylim(0, 1.05)  # Set y-axis limit to show bars fully.
  ax.set_ylabel("Score", fontsize=fontSize)  # Set y-axis label.
  ax.set_title(title, fontsize=fontSize + 2)  # Set title.
  ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)  # Add horizontal grid lines.
  ax.legend(fontsize=fontSize * 0.85)  # Add legend with smaller font size.
  plt.tight_layout()  # Tight layout to minimize wasted space.

  # Save the plot if requested.
  if (save):  # Save the plot.
    ext = fileName.split(".")[-1]
    if (ext.lower() == "pdf"):
      try:
        fig.savefig(fileName, dpi=dpi, bbox_inches="tight")
      except Exception as e:
        fprint(f"Error saving plot: {e}")
    fig.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

  if (display):
    plt.show()

  plt.close(fig)

  if (returnFig):
    return fig

  return None


def PlotErrorMatrix(
  cm,
  classNames=None,
  fontSize=14,
  figsize=(7, 6),
  display=True,
  save=False,
  fileName="ErrorMatrix.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot confusion matrix (error matrix) with highlighted most common errors.

  Parameters:
    cm (array-like): Confusion matrix (2D array).
    classNames (list or None): List of class names. If None, uses class indices.
    fontSize (int): Font size for labels and title. Default is 14.
    figsize (tuple): Figure size. Default is (7, 6).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "ErrorMatrix.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Highlights the most common misclassifications in red.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm
    import numpy as np

    cm = np.array([[50, 2, 1],
                   [10, 45, 5],
                   [0, 3, 47]])
    classNames = ["Class A", "Class B", "Class C"]
    pm.PlotErrorMatrix(
      cm, classNames=classNames,
      fontSize=12,
      figsize=(8, 7),
      display=True,
      save=True,
      fileName="ErrorMatrix.pdf",
      dpi=300,
      returnFig=False
    )

  '''

  cm = np.array(cm)
  numClasses = cm.shape[0]
  if (classNames is None):
    classNames = [str(i) for i in range(numClasses)]

  fig, ax = plt.subplots(figsize=figsize)
  im = ax.imshow(cm, cmap="Blues")
  ax.set_xticks(np.arange(numClasses))
  ax.set_yticks(np.arange(numClasses))
  ax.set_xticklabels(classNames, fontsize=fontSize)
  ax.set_yticklabels(classNames, fontsize=fontSize)
  plt.xlabel("Predicted", fontsize=fontSize)
  plt.ylabel("True", fontsize=fontSize)
  plt.title("Error Matrix (Confusion Matrix)", fontsize=fontSize + 2)

  # Highlight most common errors (off-diagonal max per row).
  for i in range(numClasses):
    for j in range(numClasses):
      color = "red" if (i != j and cm[i, j] == np.max(np.delete(cm[i], i))) else "white"
      ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=fontSize * 0.9)

  plt.colorbar(im, ax=ax)
  plt.tight_layout()

  if (save):
    fig.savefig(fileName, dpi=dpi, bbox_inches="tight")

  if (display):
    plt.show()

  plt.close(fig)

  if (returnFig):
    return fig
  return None


def PlotMisclassificationExamples(
  yTrue,
  yPred,
  X=None,
  maxExamples=5,
  fontSize=12,
  figsize=(10, 5),
  display=True,
  save=False,
  fileName="MisclassificationExamples.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot most frequent misclassifications with example indices and optional sample data.

  Parameters:
    yTrue (array-like): True labels.
    yPred (array-like): Predicted labels.
    X (array-like, DataFrame, or None): Optional input samples to display. Default is None.
    maxExamples (int): Max misclassification types to show. Default is 5.
    fontSize (int): Font size for text. Default is 12.
    figsize (tuple): Figure size. Default is (10, 5).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "MisclassificationExamples.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Shows the most frequent misclassification pairs (true, predicted) with counts and optional samples.
    - Useful for qualitative error analysis and debugging.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm
    import numpy as np

    yTrue = np.array([0, 1, 1, 0, 1, 0, 1])
    yPred = np.array([0, 1, 0, 0, 1, 1, 1])
    X = np.array(["sample1", "sample2", "sample3", "sample4", "sample5", "sample6", "sample7"])
    pm.PlotMisclassificationExamples(
      yTrue, yPred, X=X,
      maxExamples=3,
      fontSize=12,
      figsize=(9, 6),
      display=True,
      save=True,
      fileName="MisclassificationExamples.pdf",
      dpi=300,
      returnFig=False
    )

  '''

  yTrue = np.array(yTrue)
  yPred = np.array(yPred)
  mask = yTrue != yPred
  errors = list(zip(yTrue[mask], yPred[mask]))
  counter = Counter(errors)
  mostCommon = counter.most_common(maxExamples)

  fig, ax = plt.subplots(figsize=figsize)
  ax.axis("off")
  lines = []

  for idx, ((t, p), count) in enumerate(mostCommon):
    line = f"{idx + 1}. True: {t}  Pred: {p}  Count: {count}"
    if (X is not None):
      sampleIdxs = np.where((yTrue == t) & (yPred == p))[0][:1]
      for si in sampleIdxs:
        line += f" | Sample idx: {si} | Sample: {X[si] if not hasattr(X, 'iloc') else X.iloc[si]}"
    lines.append(line)

  text = "\n".join(lines) if lines else "No misclassifications."
  ax.text(0, 1, text, fontsize=fontSize, va="top")
  plt.title("Most Frequent Misclassifications", fontsize=fontSize + 2)
  plt.tight_layout()

  if (save):
    fig.savefig(fileName, dpi=dpi, bbox_inches="tight")

  if (display):
    plt.show()

  plt.close(fig)

  if (returnFig):
    return fig

  return None


def PlotPredictionConfidenceHistogram(
  yPredProba,
  yPred=None,
  fontSize=14,
  figsize=(8, 5),
  bins=20,
  display=True,
  save=False,
  fileName="PredictionConfidenceHistogram.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot histogram of prediction confidences (predicted probabilities).

  Parameters:
    yPredProba (array-like): Predicted probabilities (2D array for multi-class).
    yPred (array-like or None): Optional predicted classes. If None, uses argmax of yPredProba.
    fontSize (int): Font size for labels and title. Default is 14.
    figsize (tuple): Figure size. Default is (8, 5).
    bins (int): Number of bins for histogram. Default is 20.
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "PredictionConfidenceHistogram.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Shows histogram of predicted probabilities for the predicted class.
    - Useful for assessing model confidence and calibration.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm
    import numpy as np

    yPredProba = np.array([[0.1, 0.7, 0.2],
                          [0.8, 0.1, 0.1],
                          [0.3, 0.4, 0.3],
                          [0.2, 0.2, 0.6]])
    yPred = np.array([1, 0, 1, 2])
    pm.PlotPredictionConfidenceHistogram(
      yPredProba, yPred=yPred,
      fontSize=12,
      figsize=(9, 6),
      bins=10,
      display=True,
      save=True,
      fileName="PredictionConfidenceHistogram.pdf",
      dpi=300,
      returnFig=False
    )

  '''

  yPredProba = np.array(yPredProba)

  if (yPred is None):
    yPred = np.argmax(yPredProba, axis=1)

  confidences = yPredProba[np.arange(len(yPred)), yPred]
  fig, ax = plt.subplots(figsize=figsize)
  ax.hist(confidences, bins=bins, color="skyblue", edgecolor="black", alpha=0.8)
  ax.set_xlabel("Predicted Probability (Confidence)", fontsize=fontSize)
  ax.set_ylabel("Count", fontsize=fontSize)
  ax.set_title("Prediction Confidence Histogram", fontsize=fontSize + 2)
  plt.tight_layout()

  if (save):
    fig.savefig(fileName, dpi=dpi, bbox_inches="tight")

  if (display):
    plt.show()
  plt.close(fig)
  if returnFig:
    return fig
  return None


def PlotClassificationResiduals(
  yTrue,
  yPred,
  fontSize=14,
  figsize=(8, 5),
  display=True,
  save=False,
  fileName="ClassificationResiduals.pdf",
  dpi=720,
  returnFig=False,
):
  r'''
  Plot residuals for classification tasks (true - predicted).

  Parameters:
    yTrue (array-like): True labels.
    yPred (array-like): Predicted labels.
    fontSize (int): Font size for labels and title. Default is 14.
    figsize (tuple): Figure size. Default is (8, 5).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "ClassificationResiduals.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    yTrue = [0, 1, 1, 0, 1, 0, 1]
    yPred = [0, 1, 0, 0, 1, 1, 1]
    pm.PlotClassificationResiduals(
      yTrue, yPred,
      fontSize=12,
      figsize=(9, 6),
      display=True,
      save=True,
      fileName="ClassificationResiduals.pdf",
      dpi=300,
      returnFig=False
    )

  '''

  import seaborn as sns

  yTrue = np.array(yTrue)
  yPred = np.array(yPred)
  residuals = yTrue - yPred

  fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=figsize,
    gridspec_kw={"height_ratios": [2, 1]}
  )

  # Histogram of residuals.
  bins = np.arange(residuals.min() - 0.5, residuals.max() + 1.5, 1)
  ax1.hist(
    residuals,
    bins=bins,
    color="purple",
    edgecolor="black",
    alpha=0.7,
    rwidth=0.85
  )
  ax1.set_xlabel("Residual (True - Predicted)", fontsize=fontSize)
  ax1.set_ylabel("Count", fontsize=fontSize)
  ax1.set_title("Classification Residuals", fontsize=fontSize + 2)
  ax1.grid(axis="y", alpha=0.3)

  # Swarm plot of residuals (shows distribution and outliers).
  sns.swarmplot(
    x=residuals,
    ax=ax2,
    color="purple",
    size=6
  )
  ax2.set_xlabel("Residual (True - Predicted)", fontsize=fontSize)
  ax2.set_yticks([])
  ax2.set_ylabel("")
  ax2.set_title("Residuals Distribution (Swarm Plot)", fontsize=fontSize)

  # Summary statistics.
  meanRes = np.mean(residuals)
  stdRes = np.std(residuals)
  minRes = np.min(residuals)
  maxRes = np.max(residuals)
  textstr = f"Mean: {meanRes:.2f} | Std: {stdRes:.2f} | Min: {minRes} | Max: {maxRes}"
  ax1.text(
    0.98, 0.98, textstr,
    transform=ax1.transAxes,
    fontsize=fontSize * 0.85,
    verticalalignment="top",
    horizontalalignment="right",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="gray", alpha=0.7)
  )

  plt.tight_layout()

  # Save the plot if requested.
  if (save):  # Save the plot.
    ext = fileName.split(".")[-1]
    if (ext.lower() == "pdf"):
      try:
        fig.savefig(fileName, dpi=dpi, bbox_inches="tight")
      except Exception as e:
        fprint(f"Error saving plot: {e}")
    fig.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

  if (display):
    plt.show()

  plt.close(fig)

  if (returnFig):
    return fig

  return None


def PlotFeatureImportance(
  model,
  featureNames,
  title="Feature Importance",
  fontSize=14,
  figsize=(8, 5),
  display=True,
  save=False,
  fileName="FeatureImportance.pdf",
  dpi=720,
  returnFig=False,
  topN=None,
):
  r'''
  Plot feature importance from a trained model.

  Parameters:
    model: Trained model with `feature_importances_` or `coef_` attribute.
    featureNames (list): List of feature names.
    title (str): Title of the plot. Default is "Feature Importance".
    fontSize (int): Font size for labels and title. Default is 14.
    figsize (tuple): Figure size. Default is (8, 5).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "FeatureImportance.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.
    topN (int or None): If specified, show only the top N features. Default is None (show all).


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - Supports models with `feature_importances_` (e.g., tree-based) or `coef_` (e.g., linear models).
    - Displays a bar chart of feature importances.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    from sklearn.datasets import load_iris

    data = load_iris
    X = data.data
    y = data.target
    featureNames = data.feature_names

    model = RandomForestClassifier
    model.fit(X, y)
    pm.PlotFeatureImportance(
      model, featureNames,
      title="Iris Feature Importance",
      fontSize=12,
      figsize=(9, 6),
      display=True,
      save=True,
      fileName="IrisFeatureImportance.pdf",
      dpi=300,
      returnFig=False,
      topN=3
    )

  Raises:
    ValueError: See the parameter validation above.

  '''

  if (hasattr(model, "feature_importances_")):
    importances = model.feature_importances_
  elif (hasattr(model, "coef_")):
    importances = np.abs(model.coef_.ravel())
  else:
    raise ValueError("Model does not have feature_importances_ or coef_ attribute.")

  try:
    indices = np.argsort(importances)[::-1]
    if (topN is not None):
      indices = indices[:topN]

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(range(len(indices)), importances[indices], color="royalblue")
    ax.set_xticks(range(len(indices)))
    ax.set_xticklabels(
      np.array(featureNames)[indices],
      rotation=45,
      ha="right",
      fontsize=fontSize * 0.8,
    )
    ax.set_ylabel("Importance", fontsize=fontSize)
    ax.set_title(title, fontsize=fontSize + 2)
    plt.tight_layout()

    # Save the plot if requested.
    if (save):  # Save the plot.
      ext = fileName.split(".")[-1]
      if (ext.lower() == "pdf"):
        try:
          fig.savefig(fileName, dpi=dpi, bbox_inches="tight")
        except Exception as e:
          fprint(f"Error saving plot: {e}")
      fig.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

    if (display):
      plt.show()

    plt.close(fig)

    if (returnFig):
      return fig

    return None
  except Exception as e:
    fprint(f"Error plotting feature importance: {e}")
    return None


def SampleMonteCarloDirichletFromProbs(probs, T=100, concentration=50.0, rng=None):
  r'''
  Create T Monte Carlo softmax probability samples for each row in probs
  by sampling from a Dirichlet distribution with concentration proportional
  to the provided probs.

  Parameters:
    probs (numpy.ndarray): 2D array of shape (N, C) with base probabilities.
    T (int): Number of Monte Carlo samples to draw per instance. Default is 100.
    concentration (float): Concentration parameter for the Dirichlet distribution. Higher values lead to samples closer to the base probs.
    rng (numpy.random.Generator or None): Optional random number generator for reproducibility. If None, a new generator is created.


  Returns:
    numpy.ndarray: 3D array of shape (T, N, C) with Monte Carlo probability samples.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    probs = np.array([[0.7, 0.2, 0.1],
                      [0.1, 0.8, 0.1]])
    T = 500
    samples = pm.SampleMonteCarloDirichletFromProbs(probs, T=T, concentration=30.0)
    fprint(samples.shape)  # Should be (500, 2, 3).

  Raises:
    ValueError: See the parameter validation above.

  '''

  if (rng is None):
    rng = np.random.default_rng()

  probs = np.asarray(probs)

  if (probs.ndim != 2):
    raise ValueError("`probs` must be a 2D array of shape (N, C).")

  N, C = probs.shape
  samples = np.empty((T, N, C), dtype=float)

  for i in range(N):
    # Alpha proportional to probs; add small epsilon to avoid zeros.
    alpha = probs[i] * float(concentration) + 1e-8
    # Draw T samples for this instance.
    samples[:, i, :] = rng.dirichlet(alpha, size=T)
  return samples


def ComputeMonteCarloUncertaintyMeasures(probsMC, eps=1e-12):
  r'''
  Given Monte Carlo probability samples, compute useful uncertainty measures.

  Parameters:
    probsMC (numpy.ndarray): 3D array of shape (T, N, C) with Monte Carlo probability samples.
    eps (float): Small value to avoid log(0). Default is 1e-12.


  Returns:
    dict: Dictionary containing the following keys:
      - "predictiveMean": (N, C) array of predictive mean probabilities.
      - "predictiveEntropy": (N,) array of predictive entropy values.
      - "expectedEntropy": (N,) array of expected entropy values.
      - "mutualInformation": (N,) array of mutual information values (epistemic uncertainty).
      - "varTop": (N,) array of variance of top class probabilities across T samples.
      - "predictedIdx": (N,) array of predicted class indices from predictive mean.
      - "predictedConfidence": (N,) array of predicted class confidences from predictive mean.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    probs = np.array([[0.7, 0.2, 0.1],
                      [0.1, 0.8, 0.1]])
    T = 500
    probsMC = pm.SampleMonteCarloDirichletFromProbs(probs, T=T, concentration=30.0)
    uncertaintyMeasures = pm.ComputeMonteCarloUncertaintyMeasures(probsMC)
    fprint(uncertaintyMeasures["predictiveMean"]) # Should be close to original probs.

  Raises:
    ValueError: See the parameter validation above.

  '''

  probsMC = np.asarray(probsMC)

  if (probsMC.ndim != 3):
    raise ValueError("`probsMC` must have shape (T, N, C).")

  T, N, C = probsMC.shape

  # Predictive mean (expected predictive distribution).
  predictiveMean = probsMC.mean(axis=0)  # (N, C).

  # Predictive entropy H[ p(y|x, D) ].
  predictiveEntropy = -np.sum(predictiveMean * np.log(predictiveMean + eps), axis=1)

  # Expected entropy E_t[ H[ p_t(y|x) ] ].
  entropyPerT = -np.sum(probsMC * np.log(probsMC + eps), axis=2)  # (T, N).
  expectedEntropy = entropyPerT.mean(axis=0)  # (N,).

  # Mutual information = predictiveEntropy - expectedEntropy (epistemic uncertainty).
  mutualInformation = predictiveEntropy - expectedEntropy

  # Variance of the top class probability across T samples (another epistemic proxy).
  topProbsPerT = np.max(probsMC, axis=2)  # (T, N).
  varTop = np.var(topProbsPerT, axis=0)

  # Predicted label and confidence from predictive mean.
  predictedIdx = predictiveMean.argmax(axis=1)
  predictedConfidence = predictiveMean[np.arange(N), predictedIdx]

  return {
    "predictiveMean"     : predictiveMean,
    "predictiveEntropy"  : predictiveEntropy,
    "expectedEntropy"    : expectedEntropy,
    "mutualInformation"  : mutualInformation,
    "varTop"             : varTop,
    "predictedIdx"       : predictedIdx,
    "predictedConfidence": predictedConfidence,
  }


def ComputeECE(probabilities, labels, binCount: int = 15, nBins: int | None = None) -> float:
  r'''
  Compute Expected Calibration Error (ECE).

  This function accepts either:
    - a 2D array of per-class probabilities (N x C) with integer class labels.
    - a 1D array of confidences (N,) with labels as 0/1 correctness indicators or class labels.

  The optional legacy keyword `nBins` is DEPRECATED: it still overrides binCount when
  provided, but it will be removed in a future release; pass `binCount` instead.

  Parameters:
    probabilities (list or numpy.ndarray): List/array of predicted probabilities or confidences.
    labels (list or numpy.ndarray): List/array of true labels or correctness indicators.
    binCount (int): Number of bins to use. Default is 15.
    nBins (int or None): Legacy argument name for number of bins. If provided, overrides binCount.


  Returns:
    float: Expected Calibration Error (ECE) value.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import ComputeECE

    # Compute Expected Calibration Error (ECE).
    result = ComputeECE(
      probabilities=np.zeros((4, 4)),
      labels=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Normalize bin count allowing legacy argument name.
  if (nBins is not None):
    bins = int(nBins)
  else:
    bins = int(binCount)

  # Coerce inputs to numpy arrays.
  probsArr = np.asarray(probabilities)
  labelsArr = np.asarray(labels)

  # Return zero for empty inputs.
  if (probsArr.size == 0 or labelsArr.size == 0):
    return 0.0

  # Handle 2D per-class probability arrays by deriving confidences and predictions.
  if (probsArr.ndim == 2):
    confidences = probsArr.max(axis=1)
    predictions = probsArr.argmax(axis=1)
    if (labelsArr.shape[0] != confidences.shape[0]):
      return 0.0
    trueMask = (predictions == labelsArr)
  else:
    # Handle 1D confidences where labels may be correctness indicators or class labels.
    confidences = probsArr.ravel()
    if (labelsArr.shape[0] != confidences.shape[0]):
      return 0.0
    uniqueLabels = set(np.unique(labelsArr))
    if (uniqueLabels.issubset({0, 1})):
      # Labels represent correctness directly.
      trueMask = (labelsArr.astype(int) == 1)
    else:
      # Fallback: convert confidences to binary predictions at 0.5 threshold.
      preds = (confidences >= 0.5).astype(int)
      trueMask = (preds == labelsArr.astype(int))

  # Compute ECE by binning confidences and comparing average confidence vs accuracy per bin.
  ece = 0.0
  boundaries = np.linspace(0.0, 1.0, bins + 1)
  n = len(confidences)
  for i in range(bins):
    lo, hi = boundaries[i], boundaries[i + 1]
    if (i == 0):
      inBin = (confidences >= lo) & (confidences <= hi)
    else:
      inBin = (confidences > lo) & (confidences <= hi)
    cnt = np.sum(inBin)
    if (cnt == 0):
      continue
    accInBin = np.mean(trueMask[inBin].astype(float))
    avgConfInBin = np.mean(confidences[inBin])
    ece += (cnt / n) * np.abs(accInBin - avgConfInBin)

  return float(ece)


def ComputeECEPlotReliability(
  confidences,
  predictions,
  labels,
  nBins=15,
  title="Expected Calibration Error (ECE)",
  fontSize=14,
  figSize=(6, 6),
  display=True,
  save=False,
  fileName="ECE.pdf",
  dpi=720,
  returnFig=False,
  cmap="Blues",
  applyXYLimits=True,
):
  r'''
  Compute Expected Calibration Error (ECE) and plot reliability diagram.

  Parameters:
    confidences (list or numpy.ndarray): List/array of predicted confidences (max class prob).
    predictions (list or numpy.ndarray): List/array of predicted labels.
    labels (list or numpy.ndarray): List/array of true labels.
    nBins (int): number of bins to use.
    title (str): Title of the plot. Default is "Expected Calibration Error (ECE)".
    fontSize (int): Font size for labels and title. Default is 14.
    figSize (tuple): Figure size. Default is (6, 6).
    display (bool): Whether to display the plot. Default is True.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "ECE.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    returnFig (bool): Whether to return the figure object. Default is False.
    cmap (str): Colormap for the plot. Default is "Blues".
    applyXYLimits (bool): Whether to apply x and y limits [0, 1]. Default is True.


  Returns:
    ece (float): Expected calibration error.
    binAcc (list): List of accuracies per bin.
    binConf (list): List of average confidences per bin.
    binCounts (list): List of sample counts per bin.
    fig (matplotlib.figure.Figure, optional): The matplotlib figure object if returnFig is True.

  Notes:
    - ECE quantifies the difference between predicted confidence and actual accuracy.
    - The reliability diagram visualizes calibration across confidence bins.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    # You would typically get confidences and correctness from model predictions.
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    T = 500
    probsMC = pm.SampleMonteCarloDirichletFromProbs(probs, T=T, concentration=30.0)
    uncertaintyMeasures = pm.ComputeMonteCarloUncertaintyMeasures(probsMC)
    confidences = uncertaintyMeasures["predictedConfidence"]
    predictions = uncertaintyMeasures["predictedIdx"]
    labels = np.array([0, 1])  # True labels for the examples.

    # Sample data for demonstration:
    # confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    # predictions = np.array([1, 0, 1, 1, 0])
    # labels = np.array([1, 0, 0, 1, 0])

    ece, binAcc, binConf, binCounts = pm.ComputeECEPlotReliability(
      confidences,
      predictions,
      labels,
      nBins=5,
      title="ECE Example",
      fontSize=14,
      figSize=(6, 6),
      display=True,
      save=False,
      fileName="ECE_Example.pdf",
      dpi=300,
      returnFig=False,
      cmap="Blues",
      applyXYLimits=True
    )
    fprint(f"ECE: {ece}")
    fprint(f"Bin Accuracies: {binAcc}")
    fprint(f"Bin Confidences: {binConf}")
    fprint(f"Bin Counts: {binCounts}")

  Raises:
    ValueError: See the parameter validation above.

  '''

  # Ensure inputs are numpy arrays for safe indexing operations.
  confidences = np.asarray(confidences)
  predictions = np.asarray(predictions).astype(int)
  labels = np.asarray(labels).astype(int)

  # Build bin edges and initialize accumulators.
  binEdges = np.linspace(0.0, 1.0, nBins + 1)
  ece = 0.0
  binAcc = []
  binConf = []
  binCounts = []
  nSamples = len(confidences)

  # Validate input lengths to avoid silent errors.
  if ((len(predictions) != nSamples) or (len(labels) != nSamples)):
    raise ValueError(
      "ComputeECEPlotReliability: confidences, predictions and labels must have the same length."
    )

  # Iterate over bins and compute accuracy and average confidence per bin.
  for i in range(nBins):
    low = binEdges[i]
    high = binEdges[i + 1]

    # Include left edge but handle the last bin inclusively on both ends.
    if (i < nBins - 1):
      mask = (confidences > low) & (confidences <= high)
    else:
      mask = (confidences >= low) & (confidences <= high)

    count = int(np.sum(mask))
    if (count == 0):
      binAcc.append(0.0)
      binConf.append(0.0)
      binCounts.append(0)
      continue

    # Compute accuracy and mean confidence for samples in this bin.
    acc = float(np.mean(predictions[mask] == labels[mask]))
    avgConf = float(np.mean(confidences[mask]))
    binAcc.append(acc)
    binConf.append(avgConf)
    binCounts.append(count)

    # Accumulate weighted calibration gap to compute ECE.
    ece += (count / float(nSamples)) * abs(avgConf - acc)

  # Create bin centers for plotting if needed.
  bins = np.arange(len(binAcc)) + 0.5

  # Get colors from the specified colormap.
  if (cmap is None):
    cmap = "Blues"
  elif (cmap.lower() == "random"):
    cmap = GetRandomCMAPalette()
  cmapColors = GetCmapColors(
    cmap,
    noColors=10,
    darkColorsOnly=True,
    darknessThreshold=0.6
  )
  rndThreeIdxs = np.random.choice(len(cmapColors), size=3, replace=False)
  cmapColors = [cmapColors[i] for i in rndThreeIdxs]
  firstColor = cmapColors[0]
  secondColor = cmapColors[1]
  thirdColor = cmapColors[2]

  if (save or display or returnFig):
    # Create a figure.
    fig = plt.figure(figsize=figSize)

    # Plot bars for difference between acc and conf.
    plt.plot(
      [0, 1], [0, 1],
      linestyle="--",
      color=firstColor,
      label="Perfectly Calibrated"
    )

    # Plot accuracy bars.
    plt.bar(
      bins / float(nBins),
      binAcc,
      width=1.0 / nBins,
      alpha=0.7,
      color=secondColor,
      edgecolor="black",
      label="Accuracy",
    )
    # Plot confidence line.
    plt.plot(
      bins / float(nBins),
      binConf,
      marker="o",
      color=thirdColor,
      label="Confidence",
      alpha=0.9,
    )

    # Apply limits if requested.
    if (applyXYLimits):
      # Set limits and labels.
      plt.xlim([-0.05, 1.05])
      plt.ylim([-0.05, 1.05])

    plt.xlabel("Confidence", fontsize=fontSize)
    plt.ylabel("Accuracy", fontsize=fontSize)
    plt.title(title, fontsize=fontSize + 2)

    # Update the font of tick labels.
    plt.xticks(fontsize=fontSize * 0.75)
    plt.yticks(fontsize=fontSize * 0.75)

    # Add legend.
    plt.legend(fontsize=fontSize * 0.75)

    # Save the plot if requested.
    if (save):  # Save the plot.
      ext = fileName.split(".")[-1]
      if (ext.lower() == "pdf"):
        try:
          fig.savefig(fileName, dpi=dpi, bbox_inches="tight")
        except Exception as e:
          fprint(f"Error saving plot: {e}.")
      fig.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

    if (display):
      # Display the plot if requested.
      plt.show()

    plt.close(fig)  # Close the plot.

    if (returnFig):
      return ece, binAcc, binConf, binCounts, fig

  return ece, binAcc, binConf, binCounts


# Plot risk-coverage curve and compute AUC for selective prediction.
def RiskCoverageCurve(
  confidences,
  correctness,
  title="Risk-Coverage (Accuracy vs Coverage)",
  fontSize=14,
  figSize=(6, 6),
  display=True,
  save=False,
  fileName="RiskCoverage.pdf",
  dpi=720,
  returnFig=False,
  color="blue",
):
  r'''
  Compute and plot risk (error) vs coverage curve sorted by confidence. The risk-coverage
  curve shows accuracy as a function of coverage when rejecting low-confidence predictions.
  The more area under the curve (AUC), the better the selective prediction performance.
  For example, a model that is perfectly calibrated and accurate will have AUC=1.0,
  while a random model will have AUC close to the accuracy level.

  Parameters:
    confidences (numpy.ndarray): 1D array of prediction confidences.
    correctness (numpy.ndarray): 1D boolean array of correctness (True=correct).
    title (str): Plot title.
    fontSize (int): Font size for plot.
    figSize (tuple): Figure size.
    display (bool): Whether to display the plot.
    save (bool): Whether to save the plot.
    fileName (str): File name to save the plot.
    dpi (int): DPI for saved figure.
    returnFig (bool): Whether to return the figure object.
    color (str): Color for the plot line.


  Returns:
    coverage (numpy.ndarray): coverage levels.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    # You would typically get confidences and correctness from model predictions.
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    T = 500
    probsMC = pm.SampleMonteCarloDirichletFromProbs(probs, T=T, concentration=30.0)
    uncertaintyMeasures = pm.ComputeMonteCarloUncertaintyMeasures(probsMC)
    confidences = uncertaintyMeasures["predictedConfidence"]
    predictions = uncertaintyMeasures["predictedIdx"]
    labels = np.array([0, 1])  # True labels.
    correctness = (predictions == labels).astype(int)

    # Sample data for demonstration:
    # confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    # correctness = np.array([1, 0, 1, 1, 0]) # 1=correct, 0=incorrect.

    coverage, accuracy, aucVal, fig = pm.RiskCoverageCurve(
      confidences,
      correctness,
      title="Risk-Coverage (Accuracy vs Coverage)",
      fontSize=14,
      figSize=(6, 6),
      display=True,
      save=False,
      fileName="RiskCoverage.pdf",
      dpi=720,
      returnFig=False,
      color="blue"
    )

  '''

  confidences = np.asarray(confidences)
  correctness = np.asarray(correctness).astype(bool)
  order = np.argsort(-confidences)
  sortedCorrect = correctness[order]
  n = len(sortedCorrect)
  cumCorrect = np.cumsum(sortedCorrect)
  coverage = np.arange(1, n + 1) / float(n)
  accuracy = cumCorrect / np.arange(1, n + 1)

  # Compute AUC under accuracy vs coverage.
  aucVal = SafeTrapz(accuracy, coverage)

  if (save or display or returnFig):
    fig = plt.figure(figsize=figSize)
    plt.plot(
      coverage,
      accuracy,
      label=f"AUC={aucVal:.3f}",
      color=color,
      linewidth=2,
    )

    plt.xlabel("Coverage", fontsize=fontSize)
    plt.ylabel("Accuracy", fontsize=fontSize)
    plt.title(title, fontsize=fontSize + 2)

    # Update the font of tick labels.
    plt.xticks(fontsize=fontSize * 0.75)
    plt.yticks(fontsize=fontSize * 0.75)

    plt.legend()  # Add legend.
    plt.tight_layout()  # Adjust layout.

    # Save the plot if requested.
    if (save):  # Save the plot.
      ext = fileName.split(".")[-1]
      if (ext.lower() == "pdf"):
        try:
          fig.savefig(fileName, dpi=dpi, bbox_inches="tight")
        except Exception as e:
          fprint(f"Error saving plot: {e}.")
      fig.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")

    if (display):
      # Display the plot if requested.
      plt.show()

    plt.close(fig)  # Close the plot.

    if (returnFig):
      return coverage, accuracy, aucVal, fig

  return coverage, accuracy, aucVal


def ComputeBrierScore(confidences: List[float], correctness: List[float]) -> float:
  r'''
  Compute Brier Score given prediction confidences and correctness indicators.
  Compute Brier score = mean((conf - correct)^2).

  Parameters:
    confidences (list or numpy.ndarray): List/array of predicted confidences (0.0 to 1.0).
    correctness (list or numpy.ndarray): List/array of correctness indicators (0.0 or 1.0).


  Returns:
    float: Brier score value, or None if inputs are invalid.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import HMB.PerformanceMetrics as pm

    confidences = [0.9, 0.8, 0.7, 0.6, 0.5]
    correctness = [1, 0, 1, 1, 0]
    brierScore = pm.ComputeBrierScore(confidences, correctness)
    fprint(f"Brier Score: {brierScore}")

  '''

  # Validate input lengths and types.
  if ((len(confidences) <= 0) or (len(confidences) != len(correctness))):
    fprint("Error: `confidences` and `correctness` must be of the same length.")
    return None

  # Ensure that inputs are numpy arrays for vectorized operations.
  confidences = np.asarray(confidences, dtype=float)
  correctness = np.asarray(correctness, dtype=float)

  # Drop rows where either operand became non-finite (failed predictions store None confidences).
  validMask = np.isfinite(confidences) & np.isfinite(correctness)
  if (not bool(np.all(validMask))):
    # Keep only the finite pairs so one failed prediction cannot poison the whole score.
    confidences = confidences[validMask]
    correctness = correctness[validMask]
    if (len(confidences) <= 0):
      # Return None when no valid pair remains.
      return None

  try:
    diffs = [(c - y) ** 2 for c, y in zip(confidences, correctness)]
    return float(np.mean(diffs))
  except Exception as e:
    fprint(f"Error computing Brier score: {e}")
    return None


def PlotMetricRadar(
  metricsDict,  # Dictionary containing metric names and values.
  title="Metric Radar",  # Title of the plot.
  figSize=(6, 6),  # Figure size in inches.
  fontSize=14,  # Font size for labels and title.
  save=False,  # Whether to save the plot.
  fileName="MetricRadar.pdf",  # File name to save the plot.
  dpi=720,  # DPI for saving the figure.
  display=True,  # Whether to display the plot.
  returnFig=False,  # Whether to return the figure object.
  lineColor="blue",  # Color for the radar line.
  fillColor="blue",  # Color for the radar fill.
):
  r'''
  Plot a radar chart to visualize multiple metric values.

  Parameters:
    metricsDict (dict): Dictionary containing metric names and their corresponding values.
    title (str): Title of the plot. Default is "Metric Radar".
    figSize (tuple): Figure size in inches. Default is (6, 6).
    fontSize (int): Font size for labels and title. Default is 14.
    save (bool): Whether to save the plot. Default is False.
    fileName (str): File name to save the plot. Default is "MetricRadar.pdf".
    dpi (int): DPI for saving the figure. Default is 720.
    display (bool): Whether to display the plot. Default is True.
    returnFig (bool): Whether to return the matplotlib figure object. Default is False.
    lineColor (str): Color for the radar line. Default is "blue".
    fillColor (str): Color for the radar fill. Default is "blue".


  Returns:
    matplotlib.figure.Figure or None: The matplotlib figure object if returnFig is True, otherwise None.

  Notes:
    - The function plots the provided metrics on a polar axis to create a radar chart.
    - The y-axis is fixed between 0 and 1, so all metric values should be normalized.
    - Saving and displaying the plot are optional and controlled by parameters.

  Examples
  --------
  .. code-block:: python

    import HMB.PerformanceMetrics as pm

    metricsDict = {
      "Precision": 0.85,
      "Recall": 0.90,
      "F1Score": 0.87,
      "Accuracy": 0.88
    }
    pm.PlotMetricRadar(
      metricsDict,
      title="Model Performance Radar",
      save=True,
      fileName="ModelRadar.pdf"
    )

  '''
  # Extract the metric names from the dictionary keys.
  labels = list(metricsDict.keys())
  # Extract the metric values from the dictionary values.
  values = list(metricsDict.values())
  # Determine the total number of metrics to plot.
  numMetrics = len(labels)
  # Check if there are any metrics to plot.
  if (numMetrics == 0):
    # Print a warning message if the dictionary is empty.
    fprint("No metrics found in the provided dictionary.")
    # Return None since there is nothing to plot.
    return None
  # Compute the angles for each metric in radians.
  angles = np.linspace(0, 2 * np.pi, numMetrics, endpoint=False).tolist()
  # Close the polygon by appending the first value to the end.
  values = values + values[:1]
  # Close the angles by appending the first angle to the end.
  angles = angles + angles[:1]
  # Build the figure with the specified size and polar projection.
  figure, axes = plt.subplots(figsize=figSize, subplot_kw=dict(polar=True))
  # Plot the radar line connecting the metric values.
  axes.plot(angles, values, "o-", linewidth=2, color=lineColor)
  # Fill the area inside the radar polygon with transparency.
  axes.fill(angles, values, alpha=0.25, color=fillColor)
  # Set the x-axis ticks to the computed angles.
  axes.set_xticks(angles[:-1])
  # Set the x-axis tick labels to the metric names.
  axes.set_xticklabels(labels, fontsize=fontSize)
  # Set the y-axis limits to range from zero to one.
  axes.set_ylim([0, 1])
  # Set the title of the radar plot with the specified font size.
  axes.set_title(title, y=1.08, fontsize=fontSize + 2)
  # Apply tight layout to minimize wasted space around the figure.
  figure.tight_layout()
  # Check if the plot needs to be saved to a file.
  if (save):
    # Get the file extension from the specified file name.
    ext = fileName.split(".")[-1]
    # Check if the file extension is pdf.
    if (ext.lower() == "pdf"):
      # Try to save the figure as a pdf file.
      try:
        # Save the figure to the specified path with the given dpi.
        figure.savefig(fileName, dpi=dpi, bbox_inches="tight")
        # Catch any exceptions that occur during the saving process.
      except Exception as e:
        # Print the error message to the console.
        fprint(f"Error saving plot: {e}")
      # Save the figure as a png file with the same base name.
      figure.savefig(fileName.replace(f".{ext}", ".png"), dpi=dpi, bbox_inches="tight")
  # Check if the plot needs to be displayed on the screen.
  if (display):
    # Display the plot using the matplotlib backend.
    plt.show()
    # Close the figure to free up memory.
    plt.close(figure)
  # Check if the figure object needs to be returned to the caller.
  if (returnFig):
    # Return the created matplotlib figure object.
    return figure
  # Return None if the figure object is not requested.
  return None


def ComputeEqualWidthEce(confidences, correctness, numBins=15):
  r'''
  Compute the bin-fraction-weighted expected calibration error (equal-width bins).

  The confidence axis is split into equal-width bins over the unit interval;
  within every populated bin the gap between the mean confidence and the
  observed correctness is weighted by the bin's row fraction. This is the
  scalar building block behind the reliability curves.

  Parameters:
    confidences (array-like): Predicted confidences in [0, 1] of shape [n].
    correctness (array-like): Binary correctness indicators (1 when the
      argmax prediction matches the label) of shape [n].
    numBins (int, optional): Number of equal-width bins. Default is 15.

  Returns:
    float: The mass-weighted expected calibration error in [0, 1].

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ComputeEqualWidthEce

    # Compute the bin-fraction-weighted expected calibration error (equal-width bins).
    result = ComputeEqualWidthEce(
      confidences=[1, 2, 3],
      correctness=[1, 2, 3],
    )
    print(result)

  '''

  # Coerce the confidences and correctness to float arrays.
  confidences = np.asarray(confidences, dtype=np.float64)
  # Coerce the correctness indicators.
  correctness = np.asarray(correctness, dtype=np.float64)
  # Compute the equal-width bin edges over the unit interval.
  edges = np.linspace(0.0, 1.0, numBins + 1)
  # Digitise the confidence values into the bins.
  binIdx = np.clip(np.digitize(confidences, edges) - 1, 0, numBins - 1)
  # Accumulate the bin populations with a single bincount pass.
  counts = np.bincount(binIdx, minlength=numBins).astype(float)
  # Accumulate the confidence totals per bin.
  confSums = np.bincount(binIdx, weights=confidences, minlength=numBins)
  # Accumulate the correctness totals per bin.
  corrSums = np.bincount(binIdx, weights=correctness, minlength=numBins)
  # Resolve the per-bin mass.
  masses = counts / max(float(counts.sum()), 1.0)
  # Resolve the per-bin mean confidence.
  binConf = np.divide(confSums, np.maximum(counts, 1.0))
  # Resolve the per-bin accuracy.
  binAcc = np.divide(corrSums, np.maximum(counts, 1.0))
  # Return the weighted absolute gap.
  return float(np.sum(masses * np.abs(binConf - binAcc)))


def ComputePerClassReliability(probas, labels, classIndex, numBins=15):
  r'''
  Compute the one-vs-all reliability summary of a single class.

  The class-conditional probability column is binned over [0, 1]; within
  every populated bin the mean predicted probability is compared against the
  observed class frequency, and the mass-weighted absolute gap aggregates
  into a class-level ECE. This exposes per-class miscalibration that the
  global top-confidence reliability curve averages away (a model can be
  perfectly calibrated on the head classes while saturating on a tail
  class).

  Parameters:
    probas (array-like): Predicted probability matrix of shape [n, classes].
    labels (array-like): Integer ground-truth labels of shape [n].
    classIndex (int): The class to summarize.
    numBins (int, optional): Number of equal-width bins. Default is 15.

  Returns:
    dict: Reliability record with keys:
      - "BinConfidence" (list): Mean predicted probability per populated bin.
      - "BinObserved" (list): Observed class frequency per populated bin.
      - "BinMass" (list): Row fraction of every populated bin.
      - "ClassEce" (float): Mass-weighted class-level ECE.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import ComputePerClassReliability

    # A perfectly calibrated binary predictor.
    probas = np.array([[0.8, 0.2]] * 10 + [[0.2, 0.8]] * 10)
    labels = np.array([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)
    record = ComputePerClassReliability(probas, labels, classIndex=0)
    print(record["ClassEce"])  # Near zero for the calibrated head class.

  '''

  # Coerce the probability matrix to a float array.
  probas = np.asarray(probas, dtype=np.float64)
  # Coerce the labels to an integer array.
  labels = np.asarray(labels, dtype=np.int64)
  # Extract the class-conditional probability column.
  classProb = probas[:, classIndex]
  # Build the binary indicator of the class membership.
  isClass = (labels == classIndex).astype(float)
  # Build the bin edges over the observed probability support.
  edges = np.linspace(0.0, 1.0, numBins + 1)
  # Digitise the class probabilities into the bins.
  binIdx = np.clip(np.digitize(classProb, edges) - 1, 0, numBins - 1)
  # Count the rows per bin.
  counts = np.bincount(binIdx, minlength=numBins).astype(float)
  # Sum the predicted probabilities per bin.
  confSums = np.bincount(binIdx, weights=classProb, minlength=numBins)
  # Sum the observed class indicators per bin.
  obsSums = np.bincount(binIdx, weights=isClass, minlength=numBins)
  # Keep only the populated bins.
  populated = counts > 0
  # Resolve the mean predicted probability per populated bin.
  binConf = np.divide(confSums[populated], counts[populated])
  # Resolve the observed class frequency per populated bin.
  binObs = np.divide(obsSums[populated], counts[populated])
  # Compute the per-bin row masses of the populated bins.
  masses = counts[populated] / float(len(classProb))
  # Compute the mass-weighted absolute gap of the class.
  classEce = float(np.sum(masses * np.abs(binConf - binObs)))
  # Return the reliability curve and the class-level ECE.
  return {"BinConfidence": binConf.tolist(), "BinObserved": binObs.tolist(), "BinMass": masses.tolist(),
          "ClassEce"     : classEce}


def ComputeRegionWiseEce(probas, labels, numBins=15):
  r'''
  Compute the ECE of the top confidence within each argmax simplex region.

  Every row is assigned to the simplex region of its argmax class, and the
  expected calibration error of the top confidence is computed within each
  region separately. Region-wise ECE localizes miscalibration to the class
  regions where it lives (a model can be well calibrated in the dominant
  region while saturating in a rare-class region), which the pooled global
  ECE hides.

  Parameters:
    probas (array-like): Predicted probability matrix of shape [n, classes].
    labels (array-like): Integer ground-truth labels of shape [n].
    numBins (int, optional): Number of equal-width bins per region.
      Default is 15.

  Returns:
    dict: Per-region record keyed "Region_<classIndex>" with keys "NumRows",
      "Ece", "MeanConfidence", and "RegionAccuracy" per region.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import ComputeRegionWiseEce

    # A confident 3-class predictor.
    rng = np.random.default_rng(0)
    probas = rng.dirichlet([2.0, 1.0, 1.0], size=500)
    labels = rng.integers(0, 3, size=500)
    report = ComputeRegionWiseEce(probas, labels)
    print(report["Region_0"]["NumRows"], report["Region_0"]["Ece"])

  '''

  # Coerce the probability matrix to a float array.
  probas = np.asarray(probas, dtype=np.float64)
  # Coerce the labels to an integer array.
  labels = np.asarray(labels, dtype=np.int64)
  # Resolve the argmax prediction of every row.
  predictions = np.argmax(probas, axis=1)
  # Resolve the top confidence of every row.
  topConf = probas[np.arange(len(predictions)), predictions]
  # Resolve the correctness indicator of every row.
  correctness = (predictions == labels).astype(float)
  # Initialise the per-region record.
  regionReport = {}
  # Iterate over every class index as a simplex region.
  for classIndex in range(probas.shape[1]):
    # Select the rows predicted into the current region.
    mask = (predictions == classIndex)
    # Record empty regions without scoring.
    if (int(mask.sum()) == 0):
      # Record the empty region.
      regionReport[f"Region_{classIndex}"] = {"NumRows": 0, "Ece": 0.0, "MeanConfidence": 0.0, "RegionAccuracy": 0.0}
      # Continue to the next region.
      continue
    # Compute the region-level ECE over the region rows.
    regionEce = ComputeEqualWidthEce(topConf[mask], correctness[mask], numBins)
    # Compute the region-level mean confidence.
    meanConf = float(np.mean(topConf[mask]))
    # Compute the region-level accuracy.
    regionAcc = float(np.mean(predictions[mask] == labels[mask]))
    # Record the region summary.
    regionReport[f"Region_{classIndex}"] = {"NumRows"       : int(mask.sum()), "Ece": regionEce,
                                            "MeanConfidence": meanConf, "RegionAccuracy": regionAcc}
  # Return the per-region record.
  return regionReport


def ComputeMulticlassBrierScore(yTrue, yProb, numClasses=None):
  r'''
  Compute the multiclass Brier score from a full probability matrix.

  The score is the mean squared difference between the predicted probability
  vector and the one-hot ground-truth vector, summed over classes: a score of
  0.0 is a perfect deterministic prediction and the naive baseline of the
  class prior sits at (1 - sum(prior^2)). This is the matrix form of
  :func:`ComputeBrierScore`, which consumes (confidence, correctness) pairs.

  Parameters:
    yTrue (array-like): Integer ground-truth labels of shape [n].
    yProb (array-like): Predicted probability matrix of shape [n, classes].
    numClasses (int, optional): Explicit class count. When None it is read
      from the probability matrix width. Default is None.

  Returns:
    float: The multiclass Brier score (lower is better).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import ComputeMulticlassBrierScore

    # A perfect confident prediction and a hedged prediction.
    yTrue = np.array([0, 1])
    yProb = np.array([[0.9, 0.1], [0.5, 0.5]])
    print(ComputeMulticlassBrierScore(yTrue, yProb))  # 0.01 + 0.5 averaged.

  '''

  # Coerce the labels to an int64 array.
  yTrue = np.asarray(yTrue, dtype=np.int64)
  # Coerce the probability matrix to a float32 array.
  yProb = np.asarray(yProb, dtype=np.float32)
  # Infer the number of classes when not provided.
  if (numClasses is None):
    # Read the class count from the probability matrix.
    numClasses = yProb.shape[1]
  # Build the one-hot ground truth.
  oneHot = np.zeros_like(yProb)
  # Set the one-hot entries of the true classes.
  oneHot[np.arange(yTrue.shape[0]), yTrue] = 1.0
  # Compute the mean squared error summed over classes.
  brier = np.mean(np.sum((yProb - oneHot) ** 2, axis=1))
  # Return the Brier score.
  return float(brier)


def ComputeAUCPR(yTrue, yScore, numClasses=None):
  r'''
  Compute the macro-averaged one-vs-rest AUC-PR in pure NumPy.

  Every class is scored one-vs-rest; the precision-recall curve is built by
  sorting the scores descending with ties handled at the tie boundary (the
  whole tie group enters the curve at its final index, so tied scores never
  produce the sawtooth artifacts of row-wise stepping), and the area is the
  trapezoidal integral. Classes without positives are skipped; the result is
  the macro mean over the scorable classes.

  Parameters:
    yTrue (array-like): Integer ground-truth labels of shape [n].
    yScore (array-like): Score matrix of shape [n, classes] (or a score
      vector for binary problems).
    numClasses (int, optional): Explicit class count. When None it is read
      from the score matrix width (binary when the vector is 1-D).
      Default is None.

  Returns:
    float: The macro one-vs-rest AUC-PR in [0, 1]; 0.0 when no class is
      scorable.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import ComputeAUCPR

    # A well-separated 3-class problem.
    yTrue = np.array([0, 0, 1, 1, 2, 2])
    yScore = np.array([
      [0.8, 0.1, 0.1], [0.7, 0.2, 0.1],
      [0.1, 0.8, 0.1], [0.2, 0.7, 0.1],
      [0.1, 0.2, 0.7], [0.1, 0.1, 0.8],
    ])
    print(ComputeAUCPR(yTrue, yScore))  # 1.0 for the separable case.

  '''

  # Coerce the labels to an array.
  yTrue = np.asarray(yTrue)
  # Coerce the scores to a float64 array.
  yScore = np.asarray(yScore, dtype=np.float64)
  # Infer the number of classes when not provided.
  if (numClasses is None):
    # Read the class count from the score matrix width (binary when 1-D).
    numClasses = yScore.shape[1] if (yScore.ndim == 2) else 2
  # Initialise the per-class accumulator.
  aucs = []
  # Iterate over each class.
  for c in range(numClasses):
    # Build the binary label vector.
    binaryLabel = (yTrue == c).astype(np.int32)
    # Skip classes with no positives.
    if (binaryLabel.sum() == 0):
      # Skip this class.
      continue
    # Build the binary score vector.
    binaryScore = yScore[:, c] if (yScore.ndim == 2) else yScore
    # Sort the scores in descending order (mergesort keeps ties deterministic).
    order = np.argsort(-binaryScore, kind="mergesort")
    # Reorder the scores.
    sortedScore = binaryScore[order]
    # Reorder the labels.
    sortedLabel = binaryLabel[order]
    # Accumulate the true positives down the sorted rows.
    tps = np.cumsum(sortedLabel)
    # Accumulate the false positives down the sorted rows.
    fps = np.cumsum(1 - sortedLabel)
    # Locate the final index of each tie group.
    endIdx = np.concatenate([np.flatnonzero(np.diff(sortedScore)), [sortedScore.size - 1]])
    # Compute precision at the tie boundaries (with a leading sentinel of 1.0).
    precision = np.concatenate([[1.0], tps[endIdx] / (tps[endIdx] + fps[endIdx] + 1e-12)])
    # Compute recall at the tie boundaries (with a leading sentinel of 0.0).
    recall = np.concatenate([[0.0], tps[endIdx] / max(tps[-1], 1)])
    # Append the trapezoidal area of the tie-aware curve (SafeTrapz works on.
    # every NumPy generation: trapezoid on >= 2.0, trapz on older releases).
    aucs.append(float(SafeTrapz(precision, recall)))
  # Return zero when no class was scorable.
  if (len(aucs) == 0):
    # Report an uninformative score.
    return 0.0
  # Return the macro-averaged AUC.
  return float(np.mean(aucs))


class PlattCalibrator:
  r'''
  Platt-style calibrator mapping raw scores to calibrated probabilities.

  A multinomial logistic regression is fitted on (sanitized) raw logits
  against the integer labels, learning per-class affine corrections that
  map over/under-confident score scales onto calibrated probabilities. The
  calibrator is hardened for research pipelines: non-finite logits are
  sanitized before the fit (diverged neural learners emit NaN/inf logits
  that would otherwise abort LogisticRegression), degenerate single-class
  calibration sets degrade to a one-hot mapping, and a failed logistic fit
  degrades to an identity row-normalization instead of raising.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import PlattCalibrator

    # Over-confident logits of a 3-class model.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=300)
    logits = rng.normal(0, 3, size=(300, 3)) * 4  # Wildly scaled scores.
    calibrator = PlattCalibrator.Fit(logits, y)
    print(calibrator.Transform(logits)[:3])

  '''

  def __init__(self):
    r'''
    Initialize the instance.

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import PlattCalibrator

      # Initialize the platt calibrator instance.
      instance = PlattCalibrator()
      print(instance)

    '''
    # Initialise the underlying logistic model.
    self.model = None
    # Initialise the degenerate single-class holder.
    self.singleClass = None
    # Initialise the class count.
    self.numClasses = None
    # Initialise the identity-fallback flag used when the logistic fit fails.
    self.identityFallback = False

  @staticmethod
  def SanitizeScores(scores):
    r'''
    Replace non-finite score entries with safe finite values.

    Diverged neural learners can emit NaN or infinite logits; feeding those
    into LogisticRegression aborts the whole run. Every entry is mapped to a
    finite, numerically safe range first.

    Parameters:
      scores (array-like): Raw score matrix of shape [n, classes].

    Returns:
      numpy.ndarray: Sanitized float32 scores clipped to [-1e6, 1e6].

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import PlattCalibrator

      # Replace non-finite score entries with safe finite values.
      instance = PlattCalibrator()

      result = instance.SanitizeScores(scores=[1, 0, 1, 0])
      print(result)

    '''

    # Coerce the scores to a float32 array.
    scores = np.asarray(scores, dtype=np.float32)
    # Replace NaN with zero and infinities with large finite caps.
    scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
    # Clip to the numerically safe range.
    return np.clip(scores, -1e6, 1e6).astype(np.float32)

  def Fit(self, logits, labels):
    r'''
    Fit the calibrator on validation scores.

    Parameters:
      logits (array-like): Raw score matrix of shape [n, classes].
      labels (array-like): Integer labels of shape [n].

    Returns:
      PlattCalibrator: self, for chaining.

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import PlattCalibrator

      # Fit the calibrator on validation scores.
      instance = PlattCalibrator()

      result = instance.Fit(
      logits=[1, 0, 1, 0],
      labels=[0, 1, 1, 0],
      )
      print(result)

    '''

    # Sanitise the incoming scores so non-finite entries cannot abort the fit.
    logits = self.SanitizeScores(logits)
    # Coerce the labels to an int64 array.
    labels = np.asarray(labels, dtype=np.int64)
    # Store the number of classes.
    self.numClasses = int(logits.shape[1])
    # Keep only the rows whose labels fall inside the score-matrix width.
    validMask = (labels >= 0) & (labels < self.numClasses)
    # Resolve the distinct valid labels.
    uniqueLabels = np.unique(labels[validMask])
    # Handle a degenerate single-class calibration set.
    if (uniqueLabels.size < 2):
      # Record the only observed class (or the neutral default).
      self.singleClass = int(uniqueLabels[0]) if (uniqueLabels.size == 1) else 0
      # Return without fitting a model.
      return self
    # Import the logistic regression calibrator.
    from sklearn.linear_model import LogisticRegression
    # Build the calibrator without the deprecated multi_class argument.
    calibrator = LogisticRegression(max_iter=1000)
    # Attempt the fit on the sanitised, label-valid rows.
    try:
      # Fit the calibrator.
      calibrator.fit(logits[validMask], labels[validMask])
      # Adopt the fitted calibrator.
      self.model = calibrator
    except Exception as exc:
      # Report the failure and fall back to identity calibration.
      print(f"PlattCalibrator: calibration fit failed ({exc}); falling back to identity calibration.")
      # Enable the identity fallback so Transform never raises.
      self.identityFallback = True
    # Return self for chaining.
    return self

  def Transform(self, logits):
    r'''
    Calibrate raw scores to probabilities.

    Parameters:
      logits (array-like): Raw score matrix of shape [n, classes].

    Returns:
      numpy.ndarray: Calibrated row-normalized probabilities of shape
      [n, classes].

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import PlattCalibrator

      # Calibrate raw scores to probabilities.
      instance = PlattCalibrator()

      result = instance.Transform(logits=[1, 0, 1, 0])
      print(result)

    '''

    # Sanitise the incoming scores so non-finite entries cannot poison the output.
    logits = self.SanitizeScores(logits)
    # Branch on the identity fallback adopted when the logistic fit failed.
    if (self.identityFallback):
      # Row-normalize the clamped scores through the canonical sanitizer.
      return SanitizeProbabilityMatrix(np.clip(logits, 0.0, None))
    # Return a one-hot distribution for the degenerate single-class case.
    if (self.model is None):
      # Build a zero probability matrix.
      probs = np.zeros((logits.shape[0], self.numClasses), dtype=np.float32)
      # Assign unit mass to the only observed class.
      probs[:, min(self.singleClass, self.numClasses - 1)] = 1.0
      # Return the degenerate distribution.
      return probs
    # Query the fitted logistic model.
    probs = np.asarray(self.model.predict_proba(logits), dtype=np.float32)
    # Sanitize through the canonical probability helper.
    return SanitizeProbabilityMatrix(probs)


class TemperatureScaler:
  r'''
  Post-fusion temperature scaler with a deterministic grid search and LBFGS refinement.

  The temperature is fitted on validation logits by a deterministic 161-point
  grid search over the log-temperature space, followed (when torch is
  available) by an LBFGS refinement initialized at the grid optimum; the
  refinement is adopted only when it verifiably reduces the validation
  negative log-likelihood. Guards keep the fit valid on real corpora: a
  sharpening floor of 0.05 bounds the logit amplification at twenty-fold
  (informative boundary fits are clamped to the floor, signal-free flat
  landscapes reset to the neutral temperature), over-flattening fits above
  1e4 reset to neutral, and the fitted value and its provenance are printed
  so regressions are visible in run logs.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import TemperatureScaler

    # Over-confident logits: the fitted temperature exceeds 1 (flattening).
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=300)
    correct = (rng.random(300) < 0.6).astype(int)
    logits = np.full((300, 3), -8.0)
    logits[np.arange(300), y] = 8.0 * correct + rng.normal(0, 1, 300) * 2
    scaler = TemperatureScaler.Fit(logits, y)
    print(scaler.temperature, scaler.Transform(logits)[:2])

  '''

  def __init__(self):
    r'''
    Initialize the instance.

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import TemperatureScaler

      # Initialize the temperature scaler instance.
      instance = TemperatureScaler()
      print(instance)

    '''
    # Initialise the temperature parameter at the neutral value.
    self.temperature = 1.0

  def Fit(self, logits, labels):
    r'''
    Fit the temperature parameter on validation logits.

    Parameters:
      logits (array-like): Raw logits of shape [n, classes].
      labels (array-like): Integer labels of shape [n].

    Returns:
      TemperatureScaler: self, for chaining.

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import TemperatureScaler

      # Fit the temperature parameter on validation logits.
      instance = TemperatureScaler()

      result = instance.Fit(
      logits=[1, 0, 1, 0],
      labels=[0, 1, 1, 0],
      )
      print(result)

    '''

    # Coerce the logits to a float32 array and replace non-finite entries.
    logits = np.nan_to_num(np.asarray(logits, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    # Coerce the labels to an int64 array.
    labels = np.asarray(labels, dtype=np.int64)
    # Keep only the rows whose labels fall inside the logit-matrix width.
    validMask = (labels >= 0) & (labels < logits.shape[1])
    # Filter the logits to the valid rows.
    logits = logits[validMask]
    # Filter the labels to the valid rows.
    labels = labels[validMask]
    # Fall back to the neutral temperature when no valid rows remain.
    if (logits.shape[0] == 0):
      # Store the neutral temperature.
      self.temperature = 1.0
      # Return self for chaining.
      return self

    # Define the deterministic NLL evaluator shared by the grid and the refinement check.
    def ComputeNll(temperature):
      r'''
      Scale the logits by the candidate temperature.

      Parameters:
        temperature (Any): Value supplied by the caller.

      Examples
      --------
      .. code-block:: python

        # Scale the logits by the candidate temperature (called inside its enclosing scope).
        result = ComputeNll(temperature=None)
        print(result)

      '''
      # Scale the logits by the candidate temperature.
      scaled = logits / float(temperature)
      # Shift by the row-wise maximum for numerical stability.
      shifted = scaled - scaled.max(axis=1, keepdims=True)
      # Compute the log-sum-exp of every row.
      logSumExp = np.log(np.exp(shifted).sum(axis=1) + 1e-12)
      # Gather the shifted logit of the true class per row.
      pickedShifted = shifted[np.arange(labels.shape[0]), labels]
      # Return the mean cross-entropy against the integer labels.
      return float(np.mean(logSumExp - pickedShifted))

    # Build the log-spaced candidate grid spanning sharpening to flattening temperatures.
    grid = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 161)).astype(np.float32)
    # Initialise the best NLL.
    bestNll = None
    # Initialise the best temperature at the neutral value.
    fittedTemperature = 1.0
    # Iterate over the candidate temperatures.
    for candidate in grid:
      # Evaluate the candidate NLL.
      loss = ComputeNll(float(candidate))
      # Track the best candidate.
      if ((bestNll is None) or (loss < bestNll)):
        # Store the best loss.
        bestNll = loss
        # Store the best temperature.
        fittedTemperature = float(candidate)
    # Record the source of the fitted temperature.
    temperatureSource = "grid"

    # Refine with LBFGS only when torch is available and the grid found a finite optimum.
    try:
      # Probe torch availability.
      import torch
      # Import the torch functional namespace.
      import torch.nn.functional as nnFunctional
      # Refine only on a finite grid optimum.
      if ((bestNll is not None) and (np.isfinite(bestNll))):
        # Convert the logits to a torch tensor.
        logitsTensor = torch.from_numpy(logits)
        # Convert the labels to a torch tensor.
        labelsTensor = torch.from_numpy(labels)
        # Parameterise the temperature through its logarithm so it stays strictly positive.
        logTemperatureParam = torch.nn.Parameter(torch.log(torch.ones(1) * fittedTemperature))
        # Build the optimiser on the log-temperature parameter.
        optimiser = torch.optim.LBFGS([logTemperatureParam], lr=0.05, max_iter=50)

        # Define the LBFGS closure.
        def closure():
          r'''
          Zero the gradients.

          Examples
          --------
          .. code-block:: python

            # Zero the gradients (called inside its enclosing scope).
            result = closure()
            print(result)

          '''
          # Zero the gradients.
          optimiser.zero_grad()
          # Recover the strictly positive temperature.
          temperature = torch.exp(logTemperatureParam)
          # Scale the logits.
          scaled = logitsTensor / temperature
          # Compute the cross-entropy loss.
          loss = nnFunctional.cross_entropy(scaled, labelsTensor)
          # Backpropagate.
          loss.backward()
          # Return the loss.
          return loss

        # Run the optimization.
        optimiser.step(closure)
        # Read the refined temperature from the exponentiated parameter.
        refinedTemperature = float(torch.exp(logTemperatureParam).item())
        # Adopt the refinement only when it is finite, positive, and verifiably reduces the NLL.
        if (np.isfinite(refinedTemperature) and (refinedTemperature > 0.0) and (
          ComputeNll(refinedTemperature) <= bestNll)):
          # Adopt the refined temperature.
          fittedTemperature = refinedTemperature
          # Record the refined source.
          temperatureSource = "grid+lbfgs"
        else:
          # Report the rejected refinement instead of silently keeping a stale value.
          print(
            f"TemperatureScaler: LBFGS refinement rejected (T={refinedTemperature:.6g}); keeping the grid optimum {fittedTemperature:.6g}.")
    except ImportError:
      # Skip the refinement when torch is unavailable.
      pass
    except Exception as exc:
      # Report the failure without aborting the fit.
      print(f"TemperatureScaler: LBFGS refinement failed ({exc}); keeping the grid optimum {fittedTemperature:.6g}.")

    # Define the sharpening floor that bounds the accepted logit amplification at twenty-fold.
    sharpeningFloor = 0.05
    # Guard against a non-finite fit.
    if (not (np.isfinite(fittedTemperature))):
      # Report the degenerate fit.
      print(f"TemperatureScaler: degenerate fit ({fittedTemperature}); resetting to 1.0.")
      # Reset to the neutral temperature.
      fittedTemperature = 1.0
    # Guard against an over-flattening fit.
    elif (fittedTemperature > 1e4):
      # Report the degenerate fit.
      print(f"TemperatureScaler: degenerate fit ({fittedTemperature}); resetting to 1.0.")
      # Reset to the neutral temperature.
      fittedTemperature = 1.0
    # Handle a sharpening fit that wants more amplification than the floor allows.
    elif (fittedTemperature < sharpeningFloor):
      # Measure the validation NLL at the safety floor.
      nllAtFloor = ComputeNll(sharpeningFloor)
      # Measure the validation NLL at the neutral temperature.
      nllAtNeutral = ComputeNll(1.0)
      # Distinguish an informative boundary fit from a flat, signal-free landscape.
      if ((nllAtNeutral - nllAtFloor) > 1e-3):
        # Clamp the informative fit to the safety floor instead of neutralising it.
        print(
          f"TemperatureScaler: boundary fit (T={fittedTemperature:.6g}) clamped to the {sharpeningFloor:g} sharpening floor (validation NLL {nllAtNeutral:.6g} -> {nllAtFloor:.6g}).")
        # Adopt the floored temperature.
        fittedTemperature = sharpeningFloor
        # Record the clamped provenance.
        temperatureSource = f"{temperatureSource}+floor"
      else:
        # Report the degenerate fit on the flat landscape.
        print(f"TemperatureScaler: degenerate fit ({fittedTemperature}); resetting to 1.0.")
        # Reset to the neutral temperature.
        fittedTemperature = 1.0
    # Store the fitted temperature.
    self.temperature = fittedTemperature
    # Report the fitted provenance so silent regressions are visible in the run logs.
    print(
      f"TemperatureScaler: fitted T = {fittedTemperature:.6g} (source: {temperatureSource}, validation NLL = {ComputeNll(fittedTemperature):.6g}).")
    # Return self for chaining.
    return self

  def Transform(self, logits):
    r'''
    Apply the fitted temperature scaling to logits.

    Parameters:
      logits (array-like): Raw logits of shape [n, classes].

    Returns:
      numpy.ndarray: Temperature-scaled softmax probabilities of shape
      [n, classes].

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import TemperatureScaler

      # Apply the fitted temperature scaling to logits.
      instance = TemperatureScaler()

      result = instance.Transform(logits=[1, 0, 1, 0])
      print(result)

    '''

    # Coerce the logits to a float32 array and replace non-finite entries.
    logits = np.nan_to_num(np.asarray(logits, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    # Resolve the effective temperature with a positivity guard.
    temperature = self.temperature if ((np.isfinite(self.temperature)) and (self.temperature > 0.0)) else 1.0
    # Scale the logits by the fitted temperature.
    scaledLogits = logits / temperature
    # Compute the row-wise maximum.
    maxLogits = np.max(scaledLogits, axis=1, keepdims=True)
    # Compute the shifted exponentials.
    expLogits = np.exp(scaledLogits - maxLogits)
    # Return the normalised probabilities.
    return expLogits / np.sum(expLogits, axis=1, keepdims=True)


def SafeParseProbabilities(inputVar: str) -> Any:
  r'''
  Parse a probabilities object into a Python list of floats robustly.

  Handling order (best-effort):
    - None -> [].
    - numeric scalar -> [float].
    - list/tuple/ndarray -> list of floats.
    - JSON string (e.g. "[0.1, 0.9]").
    - Python literal string (e.g. "[0.1, 0.9]").
    - strings containing NaN/nan -> handled (uses np.nan when numpy available).

  Returns an empty list on unrecoverable parse errors.

  Parameters:
    inputVar (Any): The input variable to parse as probabilities. This can be of various types, including None,
      numeric scalars, lists, tuples, numpy arrays, or strings representing lists of probabilities.


  Returns:
    list: A list of floats representing the parsed probabilities. If the input cannot be parsed, an empty list is returned. The function is designed to be robust and handle a wide range of input formats gracefully, making it suitable for parsing user input or configuration values that may be provided in different forms.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import SafeParseProbabilities

    # Parse a probabilities object into a Python list of floats robustly.
    result = SafeParseProbabilities(inputVar="example")
    print(result)

  '''

  # Import the standard json module for string decoding.
  import json
  # Import the standard ast module for literal evaluation.
  import ast
  # Import the standard re module for pattern matching.
  import re
  # Import the numpy module under an alias for optional dependency.
  import numpy as np

  # Check if the provided input variable is exactly None.
  if (inputVar is None):
    # Provide an empty list as the result for null inputs.
    return []

  # Verify if the input variable is a boolean type before numeric checks.
  if (isinstance(inputVar, bool)):
    # Exclude boolean values from numeric processing and return an empty list.
    return []

  # Determine if the input variable is a numeric integer or floating point value.
  if (isinstance(inputVar, (int, float))):
    # Attempt to safely cast the numeric value to a standard float.
    try:
      # Wrap the converted float in a list and return it immediately.
      return [float(inputVar)]
      # Catch any unexpected errors during the type conversion process.
    except Exception:
      # Provide an empty list when the numeric conversion fails.
      return []

  # Check if numpy is available and if the input is a numpy array.
  if (isinstance(inputVar, np.ndarray)):
    # Attempt to transform the numpy array into a standard python list.
    try:
      # Convert each array element to a float and return the new list.
      return [float(arrayElement) for arrayElement in inputVar.tolist()]
      # Handle any failures that occur during the array conversion.
    except Exception:
      # Provide an empty list when the array processing fails.
      return []

  # Identify if the input variable is a native list or tuple sequence.
  if (isinstance(inputVar, (list, tuple))):
    # Create an empty container to hold the successfully parsed values.
    convertedList = []
    # Loop through every element contained within the input sequence.
    for listElement in inputVar:
      # Attempt to cast the current element to a floating point number.
      try:
        # Store the successfully converted float in a temporary variable.
        convertedValue = float(listElement)
        # Add the converted value to the accumulation container.
        convertedList.append(convertedValue)
        # Capture any errors that arise from invalid element types.
      except Exception:
        # Skip the problematic element and continue processing the sequence.
        continue
    # Output the fully populated list of converted probability values.
    return convertedList

  # Evaluate whether the input variable is a string type requiring parsing.
  if (isinstance(inputVar, str)):
    # Strip all leading and trailing whitespace characters from the string.
    trimmedString = inputVar.strip()
    # Begin the first parsing attempt using the json decoder.
    try:
      # Decode the json formatted text into a corresponding python object.
      parsedObject = json.loads(trimmedString)
      # Verify if the decoded object represents a sequence of values.
      if (isinstance(parsedObject, (list, tuple))):
        # Convert every item in the decoded sequence to a float.
        return [float(sequenceItem) for sequenceItem in parsedObject]
      # Wrap the single decoded value in a list after float conversion.
      return [float(parsedObject)]
      # Proceed past this block when json decoding raises an exception.
    except Exception:
      # Continue execution to the next parsing strategy.
      pass
    # Begin the second parsing attempt using the abstract syntax tree evaluator.
    try:
      # Safely evaluate the string as a python literal structure.
      parsedObject = ast.literal_eval(trimmedString)
      # Confirm whether the evaluated result forms a sequence.
      if (isinstance(parsedObject, (list, tuple))):
        # Transform each sequence component into a floating point number.
        return [float(sequenceItem) for sequenceItem in parsedObject]
      # Convert the singular evaluated result to a float and return it.
      return [float(parsedObject)]
      # Proceed past this block when literal evaluation raises an exception.
    except Exception:
      # Continue execution to the next parsing strategy.
      pass
    # Prepare the string for safe evaluation by replacing nan tokens.
    cleanedString = re.sub(r"\bNaN\b|\bnan\b", "float(\"nan\")", trimmedString, flags=re.IGNORECASE)
    # Initiate the final parsing attempt using restricted evaluation.
    try:
      # Execute the cleaned string within a constrained namespace.
      evaluatedResult = eval(cleanedString, {"__builtins__": {}, "NumpyModule": np}, {})
      # Check if the evaluation produced a sequence of values.
      if (isinstance(evaluatedResult, (list, tuple))):
        # Map each sequence element to float while preserving nan states.
        return [float(itemValue) if (itemValue is not None) else float("nan") for itemValue in evaluatedResult]
      # Convert the single evaluation result to a float and return it.
      return [float(evaluatedResult)]
      # Catch any remaining errors from the evaluation process.
    except Exception:
      # Provide an empty list when all parsing strategies have failed.
      return []

  # Return an empty list when the input type is entirely unsupported.
  return []


if __name__ == "__main__":
  # Example confusion matrix for a 3-class classification problem.
  confMatrix = [
    [50, 2, 1],
    [5, 45, 0],
    [0, 3, 47]
  ]

  # Calculate metrics and include weighted averages in the output.
  metrics = CalculatePerformanceMetrics(confMatrix, addWeightedAverage=True)

  # Print each metric name and its rounded value.
  for key, value in metrics.items():
    fprint(f"{key}: {np.round(value, 4)}")

  # Define class labels for the confusion matrix.
  classLabels = ["Class 0", "Class 1", "Class 2"]


# Plot and display the confusion matrix with annotations.
# To save the figure, set save=True and provide a fileName.
# To get the figure object, set returnFig=True.
# PlotConfusionMatrix(
# confMatrix, # Confusion matrix to plot.
# classes=classLabels, # Class labels for the axes.
# normalize=False, # Set to True to normalize the matrix.
# title="Confusion Matrix", # Title of the plot.
# annotate=True, # Annotate cells with values.
# fontSize=12, # Font size for labels and annotations.
# figSize=(6, 6), # Size of the figure.
# colorbar=True, # Show colorbar.
# display=True, # Display the figure.
# save=False, # Set to True to save the figure.
# ).

# Test the PlotCumulativeGainLiftChart.
# yTrue = [0, 1, 1, 0, 1, 0, 1, 0, 1, 0].
# yScores = [0.1, 0.8, 0.7, 0.2, 0.9, 0.3, 0.6, 0.4, 0.5, 0.05].
# PlotCumulativeGainLiftChart(
# yTrue, yScores,
# title="Cumulative Gain & Lift Chart Example",
# display=True,
# save=False,
# ).

# # Test the PlotErrorAnalysis.
# yTrue = [0, 1, 1, 0, 1, 0, 1, 0, 1, 0].
# yPred = [0, 1, 0, 0, 1, 1, 1, 0, 0, 0].
# PlotErrorAnalysis(
# yTrue, yPred,
# maxExamples=5,
# display=True,
# save=False.
# ).

# # Test the PlotClasswisePRFBar.
# cm = [
# [50, 2, 1],
# [10, 45, 5],
# [0, 3, 47].
# ].
# classNames = ["Class A", "Class B", "Class C"].
# PlotClasswisePRFBar(
# cm, classNames=classNames,
# fontSize=12,
# figsize=(9, 6),
# display=True,
# save=False,
# fileName="ClasswisePRFBar.pdf",
# dpi=300,
# returnFig=False.
# ).

# # Test the PlotErrorMatrix.
# PlotErrorMatrix(
# cm, classNames=classNames,
# fontSize=12,
# figsize=(7, 6),
# display=True,
# save=False,
# fileName="ErrorMatrix.pdf",
# dpi=300,
# returnFig=False.
# ).

# # Test the PlotMisclassificationExamples.
# yTrue = [0, 1, 1, 0, 1, 0, 1].
# yPred = [0, 1, 0, 0, 1, 1, 1].
# PlotMisclassificationExamples(
# yTrue, yPred,
# maxExamples=3,
# display=True,
# save=False.
# ).

# # Test the PlotPredictionConfidenceHistogram.
# yPredProba = [
# [0.9, 0.1],
# [0.2, 0.8],
# [0.6, 0.4],
# [0.3, 0.7],
# [0.95, 0.05],
# [0.4, 0.6],
# [0.1, 0.9].
# ].
# PlotPredictionConfidenceHistogram(
# yPredProba,
# fontSize=12,
# figsize=(8, 5),
# bins=10,
# display=True,
# save=False.
# ).

# # Test the PlotClassificationResiduals.
# yTrue = [0, 1, 1, 0, 1, 0, 1].
# yPred = [0, 1, 0, 0, 1, 1, 1].
# PlotClassificationResiduals(
# yTrue, yPred,
# fontSize=12,
# figsize=(8, 5),
# display=True,
# save=False.
# ).


def BalancedAccuracyScore(yTrue, yPred):
  r'''
  Compute the balanced accuracy (macro-averaged recall over classes present in the labels).

  Parameters:
    yTrue (sequence): Ground-truth class labels.
    yPred (sequence): Predicted class labels.


  Returns:
    float: Balanced accuracy in [0, 1].

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import BalancedAccuracyScore

    # Compute the balanced accuracy (macro-averaged recall over classes present in the labels).
    result = BalancedAccuracyScore(
      yTrue=[1, 0, 1, 1],
      yPred=[1, 0, 1, 0],
    )
    print(result)

  '''

  # Delegate to scikit-learn's balanced accuracy implementation.
  from sklearn.metrics import balanced_accuracy_score
  # Compute and return the score for the label arrays.
  return float(balanced_accuracy_score(yTrue, yPred))


def CohenKappaScore(yTrue, yPred, weights=None):
  r'''
  Compute Cohen's kappa, a chance-corrected agreement measure between predictions and labels.

  Parameters:
    yTrue (sequence): Ground-truth class labels.
    yPred (sequence): Predicted class labels.
    weights (str, Optional): None for unweighted, "linear", or "quadratic" weighting. Default is None.


  Returns:
    float: Cohen's kappa score (1 = perfect agreement, 0 = chance level).

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import CohenKappaScore

    # Compute Cohen's kappa, a chance-corrected agreement measure between predictions and labels.
    result = CohenKappaScore(
      yTrue=[1, 0, 1, 1],
      yPred=[1, 0, 1, 0],
    )
    print(result)

  '''

  # Delegate to scikit-learn's Cohen kappa implementation.
  from sklearn.metrics import cohen_kappa_score
  # Compute and return the score with the requested weighting.
  return float(cohen_kappa_score(yTrue, yPred, weights=weights))


def MatthewsCorrelationCoefficient(yTrue, yPred):
  r'''
  Compute the Matthews correlation coefficient (MCC) for binary or multiclass labels.

  MCC is a balanced measure that accounts for all four quadrants of the
  confusion matrix and is robust to class imbalance; it ranges from -1
  (total disagreement) through 0 (chance) to +1 (perfect prediction).

  Parameters:
    yTrue (sequence): Ground-truth class labels.
    yPred (sequence): Predicted class labels.


  Returns:
    float: Matthews correlation coefficient in [-1, 1].

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import MatthewsCorrelationCoefficient
    MatthewsCorrelationCoefficient([0, 1, 1, 0], [0, 1, 0, 0])

  '''

  # Delegate to scikit-learn's MCC implementation.
  from sklearn.metrics import matthews_corrcoef
  # Compute and return the coefficient.
  return float(matthews_corrcoef(yTrue, yPred))


def ROCAUCScore(yTrue, yScore):
  r'''
  Compute the area under the ROC curve from true labels and continuous scores.

  Parameters:
    yTrue (sequence): Ground-truth binary labels (0/1 or False/True).
    yScore (sequence): Target scores (probabilities or decision values).


  Returns:
    float: ROC AUC in [0, 1].

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ROCAUCScore
    ROCAUCScore([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])

  '''

  # Delegate to scikit-learn's ROC AUC implementation.
  from sklearn.metrics import roc_auc_score
  # Compute and return the area under the curve.
  return float(roc_auc_score(yTrue, yScore))


def F1Score(yTrue, yPred, average="binary"):
  r'''
  Compute the F1 score (harmonic mean of precision and recall).

  Parameters:
    yTrue (sequence): Ground-truth labels.
    yPred (sequence): Predicted labels.
    average (str, Optional): Averaging for multilabel/multiclass: "binary", "micro", "macro", "weighted", or None. Default is "binary".


  Returns:
    float or numpy.ndarray: F1 score (or per-class array when average is None).

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import F1Score
    F1Score([0, 1, 1], [0, 1, 0])

  '''

  # Delegate to scikit-learn's F1 implementation.
  from sklearn.metrics import f1_score
  # Compute and return the score with the requested averaging.
  result = f1_score(yTrue, yPred, average=average)
  if (average is None):
    return np.asarray(result, dtype=float)
  return float(result)


def PrecisionScore(yTrue, yPred, average="binary"):
  r'''
  Compute the precision (positive predictive value) of a classifier.

  Parameters:
    yTrue (sequence): Ground-truth labels.
    yPred (sequence): Predicted labels.
    average (str, Optional): Averaging for multilabel/multiclass: "binary", "micro", "macro", "weighted", or None. Default is "binary".


  Returns:
    float or numpy.ndarray: Precision (or per-class array when average is None).

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import PrecisionScore
    PrecisionScore([0, 1, 1], [0, 1, 0])

  '''

  # Delegate to scikit-learn's precision implementation.
  from sklearn.metrics import precision_score
  # Compute and return the score with the requested averaging.
  result = precision_score(yTrue, yPred, average=average)
  if (average is None):
    return np.asarray(result, dtype=float)
  return float(result)


def RecallScore(yTrue, yPred, average="binary"):
  r'''
  Compute the recall (sensitivity, true positive rate) of a classifier.

  Parameters:
    yTrue (sequence): Ground-truth labels.
    yPred (sequence): Predicted labels.
    average (str, Optional): Averaging for multilabel/multiclass: "binary", "micro", "macro", "weighted", or None. Default is "binary".


  Returns:
    float or numpy.ndarray: Recall (or per-class array when average is None).

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import RecallScore
    RecallScore([0, 1, 1], [0, 1, 0])

  '''

  # Delegate to scikit-learn's recall implementation.
  from sklearn.metrics import recall_score
  # Compute and return the score with the requested averaging.
  result = recall_score(yTrue, yPred, average=average)
  if (average is None):
    return np.asarray(result, dtype=float)
  return float(result)


def ComputeRegressionMetrics(yTrue, yPred):
  r'''
  Compute the standard regression metrics in one call.

  Returns mean squared error, root mean squared error, mean absolute error,
  mean absolute percentage error, and the coefficient of determination
  (R-squared) as a flat dictionary, so regression experiments can log a
  single object instead of five separate calls.

  Parameters:
    yTrue (sequence): Ground-truth numeric values.
    yPred (sequence): Predicted numeric values (same length as yTrue).


  Returns:
    dict: Keys "mse", "rmse", "mae", "mape", and "r2" (all floats; MAPE is
    NaN when any true value is zero).


  Raises:
    ValueError: If the sequences differ in length.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ComputeRegressionMetrics
    ComputeRegressionMetrics([3.0, 5.0], [2.5, 5.5])

  '''

  # Import sklearn lazily to keep module import light.
  from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

  # Convert and validate the inputs once.
  trueArr = np.asarray(yTrue, dtype=float)
  predArr = np.asarray(yPred, dtype=float)
  if (trueArr.shape != predArr.shape):
    raise ValueError(f"yTrue and yPred must have the same length, got {trueArr.size} and {predArr.size}")
  # Mean absolute percentage error is undefined around zero targets.
  if (np.any(trueArr == 0)):
    mape = float("nan")
  else:
    mape = float(np.mean(np.abs((trueArr - predArr) / trueArr)) * 100)
  # Delegate the standard metrics to sklearn.
  mse = float(mean_squared_error(trueArr, predArr))
  return {
    "mse" : mse,
    "rmse": float(np.sqrt(mse)),
    "mae" : float(mean_absolute_error(trueArr, predArr)),
    "mape": mape,
    "r2"  : float(r2_score(trueArr, predArr)),
  }


def ComputeClassificationReport(yTrue, yPred, targetNames=None, outputDict=True):
  r'''
  Build a per-class classification report in one call.

  Wraps scikit-learn's classification report with per-class precision,
  recall, F1, support, plus the accuracy and macro/weighted averages, either
  as a dictionary (for logging) or as a formatted string (for reports).

  Parameters:
    yTrue (sequence): Ground-truth labels.
    yPred (sequence): Predicted labels (same length as yTrue).
    targetNames (sequence, Optional): Display names for the label indices. Default is None.
    outputDict (bool, Optional): Return a dict when True, a formatted string when False. Default is True.


  Returns:
    dict or str: The classification report.


  Raises:
    ValueError: If the sequences differ in length.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ComputeClassificationReport
    report = ComputeClassificationReport(yTrue, yPred)

  '''

  # Import sklearn lazily to keep module import light.
  from sklearn.metrics import classification_report

  # Convert and validate the inputs once.
  trueArr = np.asarray(yTrue)
  predArr = np.asarray(yPred)
  if (trueArr.shape != predArr.shape):
    raise ValueError(f"yTrue and yPred must have the same length, got {trueArr.size} and {predArr.size}")
  # Delegate to sklearn with the requested output form.
  return classification_report(trueArr, predArr, target_names=targetNames, output_dict=outputDict, zero_division=0)


def ComputeAUROCMultiClass(yTrue, yScores, average="macro"):
  r'''
  Compute one-vs-rest ROC-AUC scores for a multi-class classifier.

  Returns the per-class AUC (each class against the rest), plus the macro and
  weighted averages, from an (N, C) array of class scores (probabilities or
  logits). Classes missing from the labels are skipped with a NaN entry.

  Parameters:
    yTrue (sequence of int): Ground-truth class indices in [0, C).
    yScores (array-like): (N, C) score matrix, one row per sample.
    average (str, Optional): Not used for the return dict; kept for API symmetry. Default is "macro".


  Returns:
    dict: {"perClass": list of per-class AUC (NaN when undefined), "macro": float, "weighted": float}.


  Raises:
    ValueError: If the shapes are inconsistent or fewer than two classes are present.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ComputeAUROCMultiClass
    ComputeAUROCMultiClass(labels, softmaxScores)

  '''

  # Import sklearn lazily to keep module import light.
  from sklearn.metrics import roc_auc_score

  # Convert and validate the inputs once.
  trueArr = np.asarray(yTrue, dtype=int)
  scoreArr = np.asarray(yScores, dtype=float)
  if (scoreArr.ndim != 2 or scoreArr.shape[0] != trueArr.size):
    raise ValueError(f"yScores must be (N, C) with N={trueArr.size}, got shape {scoreArr.shape}")
  numClasses = scoreArr.shape[1]
  present = np.unique(trueArr)
  if (len(present) < 2):
    raise ValueError("At least two classes must be present to compute an AUC")
  # Per-class one-vs-rest AUC; classes absent from the labels get NaN.
  perClass = []
  for cls in range(numClasses):
    if (cls not in present):
      perClass.append(float("nan"))
      continue
    binary = (trueArr == cls).astype(int)
    perClass.append(float(roc_auc_score(binary, scoreArr[:, cls])))
  # Macro and weighted averages over the definable classes.
  valid = [(c, a) for c, a in zip(range(numClasses), perClass) if not np.isnan(a)]
  macro = float(np.mean([a for _, a in valid]))
  weights = np.array([np.sum(trueArr == c) for c, _ in valid], dtype=float)
  weighted = float(np.average([a for _, a in valid], weights=weights))
  return {"perClass": perClass, "macro": macro, "weighted": weighted}


def PlotPrecisionRecallMultiClass(yTrue, yScores, outputDirectory, fileName="PrecisionRecallMultiClass",
                                  classNames=None, dpi=720):
  r'''
  Plot one-vs-rest precision-recall curves for every class of a multi-class classifier.

  Each class gets its own curve with its average precision (AP) in the
  legend, and the figure is saved in both PNG and PDF formats following the
  package's publication conventions.

  Parameters:
    yTrue (sequence of int): Ground-truth class indices in [0, C).
    yScores (array-like): (N, C) score matrix, one row per sample.
    outputDirectory (str or Path): Directory for the figure files (created when missing).
    fileName (str, Optional): Base file name without extension. Default is "PrecisionRecallMultiClass".
    classNames (sequence, Optional): Display name per class index. Default is "Class 0..C-1".
    dpi (int, Optional): Output resolution. Default is 720.


  Returns:
    dict: Per-class average precision keyed by class index.


  Raises:
    ValueError: If the shapes are inconsistent or fewer than two classes are present.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import PlotPrecisionRecallMultiClass
    aps = PlotPrecisionRecallMultiClass(labels, scores, "figs/")

  '''

  # Import sklearn lazily to keep module import light.
  from sklearn.metrics import precision_recall_curve, average_precision_score
  from pathlib import Path as _Path

  # Convert and validate the inputs once.
  trueArr = np.asarray(yTrue, dtype=int)
  scoreArr = np.asarray(yScores, dtype=float)
  if (scoreArr.ndim != 2 or scoreArr.shape[0] != trueArr.size):
    raise ValueError(f"yScores must be (N, C) with N={trueArr.size}, got shape {scoreArr.shape}")
  present = np.unique(trueArr)
  if (len(present) < 2):
    raise ValueError("At least two classes must be present to plot PR curves")
  numClasses = scoreArr.shape[1]
  classNames = list(classNames) if (classNames is not None) else [f"Class {i}" for i in range(numClasses)]
  # Create the destination directory when missing.
  outputPath = _Path(outputDirectory)
  outputPath.mkdir(parents=True, exist_ok=True)
  # Draw one curve per class present in the labels.
  apByClass = {}
  plt.figure(figsize=(7, 6))
  for cls in present:
    binary = (trueArr == cls).astype(int)
    precision, recall, _ = precision_recall_curve(binary, scoreArr[:, cls])
    ap = float(average_precision_score(binary, scoreArr[:, cls]))
    apByClass[int(cls)] = ap
    label = classNames[cls] if (cls < len(classNames)) else f"Class {cls}"
    plt.plot(recall, precision, lw=2, label=f"{label} (AP = {ap:.3f})")
  plt.xlabel("Recall")
  plt.ylabel("Precision")
  plt.title("One-vs-Rest Precision-Recall Curves")
  plt.legend(loc="best")
  plt.grid(True, alpha=0.3)
  # Save in both formats and release the figure.
  plt.savefig(outputPath / f"{fileName}.png", dpi=dpi, bbox_inches="tight")
  plt.savefig(outputPath / f"{fileName}.pdf", dpi=dpi, bbox_inches="tight")
  plt.close()
  return apByClass


def CohensKappa(yTrue, yPred, weights=None):
  r'''
  Cohen's kappa inter-rater agreement, plain or weighted.

  Parameters:
    yTrue (array-like): Ground-truth labels.
    yPred (array-like): Predicted labels.
    weights (str, optional): ``None`` (plain kappa), ``"linear"``, or
    ``"quadratic"``. Default is ``None``.


  Returns:
    dict: ``{"kappa", "weights"}`` rounded to 6 decimals.


  Raises:
    ValueError: If the label vectors have different lengths or no labels.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import CohensKappa
    CohensKappa([0, 1, 1, 0], [0, 1, 1, 1])["kappa"]
    # 0.5

  '''
  from sklearn.metrics import cohen_kappa_score
  if (len(yTrue) != len(yPred)):
    raise ValueError("CohensKappa requires equally sized label vectors.")
  if (len(yTrue) == 0):
    raise ValueError("CohensKappa requires at least one labeled sample.")
  kappa = cohen_kappa_score(yTrue, yPred, weights=weights)
  return {"kappa": round(float(kappa), 6), "weights": weights}


def BalancedAccuracy(yTrue, yPred):
  r'''
  Balanced accuracy (macro recall) and the balanced error rate.

  Balanced accuracy averages the per-class recalls, so class imbalance does
  not inflate the score the way plain accuracy does.

  Parameters:
    yTrue (array-like): Ground-truth labels.
    yPred (array-like): Predicted labels.


  Returns:
    dict: ``{"balancedAccuracy", "balancedErrorRate"}``.


  Raises:
    ValueError: If the label vectors have different lengths or no labels.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import BalancedAccuracy
    result = BalancedAccuracy([0, 0, 0, 1], [0, 0, 1, 1])
    round(result["balancedAccuracy"], 4)
    # 0.8333

  '''
  from sklearn.metrics import balanced_accuracy_score
  if (len(yTrue) != len(yPred)):
    raise ValueError("BalancedAccuracy requires equally sized label vectors.")
  if (len(yTrue) == 0):
    raise ValueError("BalancedAccuracy requires at least one labeled sample.")
  score = float(balanced_accuracy_score(yTrue, yPred))
  return {"balancedAccuracy": round(score, 6), "balancedErrorRate": round(1.0 - score, 6)}


def ComputeCalibrationMetrics(yTrue, yProb, nBins=10):
  r'''
  Expected calibration error, Brier score, and negative log-likelihood.

  Parameters:
    yTrue (array-like): Binary ground truth (0/1).
    yProb (array-like): Predicted probabilities of the positive class.
    nBins (int, optional): Bins for the ECE estimate. Default is 10.


  Returns:
    dict: ``{"ece", "brier", "nll"}`` plus ``nBins`` for reference.


  Raises:
    ValueError: If the vectors have different lengths or no samples.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ComputeCalibrationMetrics
    result = ComputeCalibrationMetrics([0, 1], [0.2, 0.8])
    result["brier"] < 0.1
    # True

  '''
  import numpy as np
  if (len(yTrue) != len(yProb)):
    raise ValueError("ComputeCalibrationMetrics requires equally sized vectors.")
  if (len(yTrue) == 0):
    raise ValueError("ComputeCalibrationMetrics requires at least one sample.")
  truth = np.asarray(yTrue, dtype=float)
  probs = np.asarray(yProb, dtype=float)
  # Expected calibration error: |mean confidence - accuracy| per bin.
  edges = np.linspace(0.0, 1.0, nBins + 1)
  ece = 0.0
  for lo, hi in zip(edges[:-1], edges[1:]):
    inBin = (probs > lo) & (probs <= hi) if (lo > 0) else ((probs >= lo) & (probs <= hi))
    if (inBin.sum() == 0):
      continue
    ece += (inBin.sum() / probs.size) * abs(truth[inBin].mean() - probs[inBin].mean())
  brier = float(np.mean((probs - truth) ** 2))
  # NLL with a tiny floor so perfect/confident predictions stay finite.
  eps = 1e-10
  nll = float(-np.mean(truth * np.log(probs + eps) + (1 - truth) * np.log(1 - probs + eps)))
  return {"ece"  : round(float(ece), 6), "brier": round(float(brier), 6), "nll": round(float(nll), 6),
          "nBins": int(nBins)}


def TopKAccuracy(yTrue, yScores, k=5):
  r'''
  Top-k accuracy for a score matrix.

  Parameters:
    yTrue (array-like): Integer class indices, one per sample.
    yScores (array-like): ``(nSamples, nClasses)`` score matrix.
    k (int, optional): Rank cutoff. Default is 5.


  Returns:
    dict: ``{"topK", "k", "nSamples"}``.


  Raises:
    ValueError: If shapes do not match or ``k`` is below 1.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import TopKAccuracy
    result = TopKAccuracy([0, 1], [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], k=2)
    result["topK"]
    # 1.0

  '''
  import numpy as np
  if (k < 1):
    raise ValueError("TopKAccuracy requires k >= 1.")
  truth = np.asarray(yTrue, dtype=int).ravel()
  scores = np.asarray(yScores, dtype=float)
  if (scores.ndim != 2 or scores.shape[0] != truth.size):
    raise ValueError("yScores must be (nSamples, nClasses) aligned with yTrue.")
  effK = min(k, scores.shape[1])
  # argpartition gives the unsorted top-effK indices per row.
  top = np.argpartition(-scores, effK - 1, axis=1)[:, :effK]
  hits = sum(int(truth[i]) in set(top[i].tolist()) for i in range(truth.size))
  return {"topK": round(hits / truth.size, 6), "k": int(k), "nSamples": int(truth.size)}


def ComputeDetectionMetrics(predBoxes, gtBoxes, iouThresholds=(0.5,), labels=None):
  r'''
  Precision/recall/F1 for detection boxes at multiple IoU thresholds.

  Greedy matching pairs each ground-truth box with its highest-IoU unused
  prediction; unmatched predictions count as false positives.

  Parameters:
    predBoxes (list): List of ``(x1, y1, x2, y2)`` predicted boxes.
    gtBoxes (list): List of ground-truth boxes in the same format.
    iouThresholds (sequence of float, optional): IoU cutoffs. Default ``(0.5,)``.
    labels (list, optional): Per-box class labels; boxes of different labels
    never match. Default is ``None`` (label-agnostic matching).


  Returns:
    dict: One entry per IoU threshold: ``{"0.5": {"tp", "fp", "fn",
    "precision", "recall", "f1"}}``.


  Raises:
    ValueError: If the box lists are empty or malformed.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import ComputeDetectionMetrics
    result = ComputeDetectionMetrics([(0, 0, 2, 2)], [(0, 0, 2, 2)])
    result["0.5"]["f1"]
    # 1.0

  '''
  if (not predBoxes or not gtBoxes):
    raise ValueError("ComputeDetectionMetrics needs non-empty box lists.")
  preds = [tuple(map(float, b)) for b in predBoxes]
  gts = [tuple(map(float, b)) for b in gtBoxes]
  predLabels = list(labels) if (labels is not None) else [None] * len(preds)
  gtLabels = list(labels) if (labels is not None) else [None] * len(gts)
  if (len(predLabels) != len(preds) or len(gtLabels) != len(gts)):
    raise ValueError("labels must align with the box lists.")

  def iou(a, b):
    r'''
    Intersection-over-union of two boxes; 0.0 when the union is empty.

    Examples
    --------
    .. code-block:: python

      from HMB.PerformanceMetrics import iou

      # Intersection-over-union of two boxes; 0.0 when the union is empty.
      iou(
      a=None,
      b=None,
      )

    '''
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter) if ((areaA + areaB - inter) > 0) else 0.0

  out = {}
  for threshold in iouThresholds:
    usedGt = set()
    tp = 0
    for p, pl in zip(preds, predLabels):
      bestIou, bestIdx = 0.0, -1
      for j, (g, gl) in enumerate(zip(gts, gtLabels)):
        if (j in usedGt or (pl is not None and pl != gl)):
          continue
        score = iou(p, g)
        if (score > bestIou):
          bestIou, bestIdx = score, j
      if (bestIou >= threshold and bestIdx >= 0):
        usedGt.add(bestIdx)
        tp += 1
    fp = len(preds) - tp
    fn = len(gts) - tp
    precision = tp / (tp + fp) if ((tp + fp) > 0) else 0.0
    recall = tp / (tp + fn) if ((tp + fn) > 0) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if ((precision + recall) > 0) else 0.0
    out[f"{threshold:g}"] = {
      "tp"       : tp, "fp": fp, "fn": fn,
      "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6),
    }
  return out


def RocCurveData(yTrue, yScores):
  r'''
  Raw ROC curve arrays (TPR/FPR/thresholds) without plotting.

  Parameters:
    yTrue (array-like): Binary ground truth (0/1).
    yScores (array-like): Positive-class scores.


  Returns:
    dict: ``{"fpr", "tpr", "thresholds", "auc"}`` — the arrays are plain
    lists so the result is JSON-ready.


  Raises:
    ValueError: If only one class is present in ``yTrue``.

  Examples
  --------
  .. code-block:: python

    from HMB.PerformanceMetrics import RocCurveData
    result = RocCurveData([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    round(result["auc"], 4)
    # 0.75

  '''
  import numpy as np
  from sklearn.metrics import roc_curve, roc_auc_score
  truth = np.asarray(yTrue, dtype=int).ravel()
  scores = np.asarray(yScores, dtype=float).ravel()
  if (len(set(truth.tolist())) < 2):
    raise ValueError("RocCurveData requires both classes present in yTrue.")
  fpr, tpr, thresholds = roc_curve(truth, scores)
  aucValue = float(roc_auc_score(truth, scores))
  return {
    "fpr"       : fpr.tolist(),
    "tpr"       : tpr.tolist(),
    "thresholds": thresholds.tolist(),
    "auc"       : round(aucValue, 6),
  }


def TemperatureScaling(logits, labels, maxIter=100, learningRate=0.01):
  r'''
  Calibrate classifier confidence by fitting a single temperature.

  Implements Guo et al. (2017), "On Calibration of Modern Neural
  Networks": a scalar temperature T is fitted on held-out logits by
  minimizing the negative log-likelihood of the softmax outputs, and the
  returned temperature can then divide future logits so that the softmax
  confidence matches the observed accuracy. Well-suited to the reliability
  diagrams produced by ``PlotCalibrationCurve``.

  Parameters:
    logits (array-like): Raw, un-normalized scores of shape [samples, classes] or [samples].
    labels (array-like): Integer class labels of shape [samples].
    maxIter (int, optional): Maximum number of optimization steps. Default is 100.
    learningRate (float, optional): Gradient-descent step size for the temperature. Default is 0.01.

  Returns:
    dict: A dictionary with keys "temperature" (the fitted T), "nll" (the
    final negative log-likelihood), and "iterations" (the number of steps
    actually taken).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import TemperatureScaling

    logits = np.array([[4.0, 0.0], [0.0, 4.0], [3.0, 1.0], [1.0, 3.0]])
    labels = np.array([0, 1, 0, 1])
    result = TemperatureScaling(logits, labels, maxIter=200)
    result["temperature"] > 1.0
    # True

  '''
  import numpy as np
  # Materialize the logits and labels as arrays.
  logits = np.asarray(logits, dtype=float)
  labels = np.asarray(labels, dtype=int).ravel()
  # Treat 1-D logits as a two-class problem of shape [n, 1].
  if (logits.ndim == 1):
    logits = np.stack([-logits, logits], axis=1)
  # Guard against inconsistent sample counts.
  if (logits.shape[0] != labels.size):
    raise ValueError("TemperatureScaling requires one label per logits row.")
  # Guard against a degenerate class set.
  if (len(np.unique(labels).tolist()) < 2):
    raise ValueError("TemperatureScaling requires at least two classes in labels.")

  # One-hot encode the labels for the NLL.
  classCount = logits.shape[1]
  oneHot = np.zeros((labels.size, classCount))
  oneHot[np.arange(labels.size), labels] = 1.0

  # Define the temperature-scaled NLL.
  def NllWithTemperature(temperature):
    r'''
    Scale the logits and compute the stable softmax.

    Parameters:
      temperature (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Scale the logits and compute the stable softmax (called inside its enclosing scope).
      result = NllWithTemperature(temperature=None)
      print(result)

    '''
    # Scale the logits and compute the stable softmax.
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    probs = exp / exp.sum(axis=1, keepdims=True)
    # Mean cross-entropy against the one-hot labels.
    return float(-np.mean(np.sum(oneHot * np.log(np.clip(probs, 1e-12, None)), axis=1)))

  # Gradient descent on log-temperature for stability.
  logT = 0.0
  temperature = 1.0
  nll = NllWithTemperature(temperature)
  for iteration in range(maxIter):
    # Numerical gradient of the NLL w.r.t. log-temperature.
    epsilon = 1e-4
    up = NllWithTemperature(np.exp(logT + epsilon))
    down = NllWithTemperature(np.exp(logT - epsilon))
    gradient = (up - down) / (2.0 * epsilon)
    # Take a step against the gradient and clip the temperature positive.
    logT = logT - learningRate * gradient
    temperature = float(np.exp(logT))
    temperature = max(temperature, 1e-3)
    logT = float(np.log(temperature))
    # Track the current NLL.
    nll = NllWithTemperature(temperature)
  return {
    "temperature": temperature,
    "nll"        : nll,
    "iterations" : maxIter,
  }


def ComputeYoudensJ(yTrue, yScores, stepCount=100):
  r'''
  Find the ROC operating point that maximizes Youden's J statistic.

  Sweeps candidate thresholds across the ROC curve and picks the one whose
  J statistic (sensitivity + specificity - 1, equivalent to the maximum
  vertical distance between the ROC curve and the diagonal) is largest.
  The result carries the chosen threshold plus the confusion-matrix
  figures at that point, ready to be used for a decision-rule cut-off.

  Parameters:
    yTrue (array-like): Binary ground-truth labels (0/1) of shape [samples].
    yScores (array-like): Binary-classifier scores or probabilities of shape [samples].
    stepCount (int, optional): Number of candidate thresholds to sweep. Default is 100.

  Returns:
    dict: A dictionary with keys "j" (the maximum J statistic), "threshold"
    (the threshold achieving it), "sensitivity", "specificity", and
    "accuracy" at that operating point.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import ComputeYoudensJ

    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.35, 0.6, 0.9])
    result = ComputeYoudensJ(labels, scores)
    result["j"] > 0.5
    # True

  '''
  import numpy as np
  from sklearn.metrics import roc_curve
  # Materialize the inputs as flat arrays.
  yTrue = np.asarray(yTrue).ravel()
  yScores = np.asarray(yScores, dtype=float).ravel()
  # Guard against a single-class ground truth.
  if (len(set(np.asarray(yTrue).ravel().tolist())) < 2):
    raise ValueError("ComputeYoudensJ requires both classes present in yTrue.")
  # Sweep the full ROC curve with the requested resolution.
  fpr, tpr, thresholds = roc_curve(yTrue, yScores)
  # Youden's J along the curve.
  jStats = tpr - fpr
  # Pick the operating point with the largest J.
  bestIndex = int(np.argmax(jStats))
  threshold = float(thresholds[bestIndex])
  # Compute the confusion-matrix figures at the chosen threshold.
  predictions = (yScores >= threshold).astype(int)
  tp = int(np.sum((predictions == 1) & (yTrue == 1)))
  tn = int(np.sum((predictions == 0) & (yTrue == 0)))
  fp = int(np.sum((predictions == 1) & (yTrue == 0)))
  fn = int(np.sum((predictions == 0) & (yTrue == 1)))
  sensitivity = (tp / (tp + fn)) if ((tp + fn) > 0) else 0.0
  specificity = (tn / (tn + fp)) if ((tn + fp) > 0) else 0.0
  accuracy = (tp + tn) / max(len(yTrue), 1)
  return {
    "j"          : round(float(jStats[bestIndex]), 6),
    "threshold"  : round(threshold, 6),
    "sensitivity": round(float(sensitivity), 6),
    "specificity": round(float(specificity), 6),
    "accuracy"   : round(float(accuracy), 6),
  }


def SanitizeProbabilityMatrix(probas):
  r'''
  Sanitize a probability matrix into finite, clipped, row-normalized form.

  Non-finite entries are mapped to safe values (NaN to 0, +inf to 1, -inf to
  0), the result is clipped to the valid probability range, and every row is
  renormalized to sum to one, so a numerically diverged learner can never
  poison downstream calibration or stacking. This is the canonical
  probability sanitizer; the calibrators, the unified probability accessor,
  and the ridge-stacking meta learner all delegate here instead of
  re-deriving the idiom.

  Parameters:
    probas (array-like): Probability matrix of shape [rows, classes].

  Returns:
    numpy.ndarray: A sanitized float32 probability matrix whose rows each
    sum to 1.0.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.PerformanceMetrics import SanitizeProbabilityMatrix

    # A diverged learner's output still becomes a valid distribution.
    poisoned = np.array([[np.nan, np.inf], [-np.inf, 2.0]])
    clean = SanitizeProbabilityMatrix(poisoned)
    print(clean.sum(axis=1))  # [1. 1.].

  '''

  # Coerce the input to a float32 array.
  probs = np.asarray(probas, dtype=np.float32)
  # Replace non-finite entries with safe values.
  probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
  # Clip to the valid probability range.
  probs = np.clip(probs, 0.0, 1.0)
  # Renormalize every row with a floor on the row sum.
  rowSums = probs.sum(axis=1, keepdims=True) + 1e-12
  # Return the sanitized matrix.
  return (probs / rowSums).astype(np.float32)
