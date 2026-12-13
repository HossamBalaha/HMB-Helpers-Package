# Import the required libraries.
import os  # Standard library for file and directory operations.
import yaml  # PyYAML library for YAML file parsing.
import pickle  # Pickle library for object serialization.
import json  # JSON library for JSON file parsing.
import csv  # CSV library for reading and writing CSV files.
import numpy  # NumPy library for numerical operations.
import logging  # Logging library for logging messages.
from typing import Any, Callable, Iterable, Optional, Union  # Type hints for annotations.
from pathlib import Path  # Path support for file parameters.


def ReadProjectConfig(configFilePath: str) -> Any:
  r'''
  Read the project configuration from the file. This function loads a configuration
  file in either YAML or JSON format and returns its contents as a dictionary.

  Parameters:
    configFilePath (str): Path to the configuration file.


  Returns:
    dict: Parsed configuration dictionary.


  Raises:
    ValueError: If the file format is not supported (not YAML or JSON).
  Examples
  --------
  .. code-block:: python

    import HMB.Utils as utils

    config = utils.ReadProjectConfig("config.yaml")
    print(config["projectName"])
  '''

  # Check if the configuration file exists.
  assert os.path.exists(configFilePath), f"Configuration file not found: {configFilePath}"

  # Extract the file extension from the configuration file path.
  extension = configFilePath.split(".")[-1]
  # Check if the file extension is YAML or JSON.
  if (extension not in ["yaml", "yml", "json"]):
    # Raise an error if the file is not a YAML or JSON file.
    raise ValueError(f"Unsupported configuration file format: {extension}. Supported formats are YAML and JSON.")

  # If the file is a YAML file, parse it using PyYAML.
  if (extension in ["yaml", "yml"]):
    # Open the YAML configuration file in read mode.
    with open(configFilePath, "r") as file:
      # Parse the YAML file and load its contents into a dictionary.
      config = yaml.safe_load(file)
  # If the file is a JSON file, parse it using the json library.
  elif (extension == "json"):
    # Open the JSON configuration file in read mode.
    with open(configFilePath, "r") as file:
      # Parse the JSON file and load its contents into a dictionary.
      text = file.read().strip()
      if (text == ""):
        raise ValueError("Configuration file is empty.")
      config = json.loads(text)
  # Validate empty content
  if (config is None):
    raise ValueError("Configuration file is empty or invalid.")
  # Return the parsed configuration dictionary.
  return config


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
  '''

  import cv2  # OpenCV library for image processing.
  import numpy as np  # NumPy library for numerical operations.

  # Normalize contour to numpy int32 shape (N,1,2)
  cnt = np.array(contour, dtype=np.int32)
  if cnt.ndim == 2 and cnt.shape[1] == 2:
    cnt = cnt.reshape((-1, 1, 2))
  # If "point" is actually a polygon, compute convex intersection area>0 with contour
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
    point (tuple): The point to check.
    anListCoords (list): List of coordinates of annotations. Each set of coordinates represents a contour where
      the first element is the x-coordinate and the second element is the y-coordinate.


  Returns:
    bool: True if the point intersects with any contour, False otherwise.
  '''

  # Handle None and degenerate
  for polygon in contours:
    if polygon is None:
      continue
    if IsPointInsideContour(pointOrPolygon, polygon):
      return True
  return False


def WritePickleFile(filePath: str, data: Any) -> None:
  r'''
  Write data to a pickle file.

  Parameters:
    filePath (str): Path to the pickle file.
    data (Any): Data to be written to the file.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Open the file in write-binary mode.
  with open(filePath, "wb") as f:
    # Serialize and write the data to the file using pickle.
    pickle.dump(data, f)


def ReadPickleFile(filePath: str) -> Any:
  r'''
  Read data from a pickle file.

  Parameters:
    filePath (str): Path to the pickle file.


  Returns:
    object: The data read from the pickle file. Data type can be any Python object that was previously serialized and saved using pickle.


  Raises:
    AssertionError: If the specified file does not exist.
 '''

  # Check if the file exists.
  assert os.path.exists(filePath), f"File not found: {filePath}"

  # Open the file in read-binary mode.
  with open(filePath, "rb") as f:
    # Deserialize and load the data from the file using pickle.
    data = pickle.load(f)
  # Return the loaded data.
  return data


def WriteTextFile(filePath: str, text: Any) -> None:
  r'''
  Write text to a file.

  Parameters:
    filePath (str): Path to the text file.
    text (str): Text to be written to the file.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Open the file in write mode with explicit UTF-8 encoding so non-ASCII
  # text round-trips consistently across platforms.
  with open(filePath, "w", encoding="utf-8") as f:
    # Write the text to the file.
    f.write(text)


def ConvertToJsonSerializable(obj: Iterable) -> Any:
  r'''
  Convert an object to a JSON-serializable format.
  This function attempts to convert various types of objects into formats that can be serialized to JSON.
  It handles common data types such as NumPy arrays, PyTorch tensors, TensorFlow tensors, bytes, and objects
  with __dict__ attributes. If an object cannot be converted to a JSON-serializable format, it falls back to
  using the string representation of the object. The function is designed to be robust and handle exceptions
  gracefully, ensuring that it can process a wide range of input types without crashing. It also includes
  structured representations for tensors to preserve data and metadata when possible, while providing fallback
  options when conversions fail. This makes it suitable for use in scenarios where you need to serialize complex
  objects to JSON, such as logging, configuration saving, or data interchange between systems that may include
  machine learning models and their parameters.

  Parameters:
    obj (Any): The object to be converted to a JSON-serializable format.


  Returns:
    Any: A JSON-serializable representation of the input object. The return type can vary depending on the input:
      - For NumPy arrays, it returns a dictionary containing the data as a list, shape, and data type.
      - For PyTorch tensors, it returns a dictionary with similar structure to preserve tensor information.
      - For TensorFlow tensors, it also returns a structured dictionary with data, shape, and data type.
      - For bytes and bytearrays, it attempts to decode them as UTF-8 strings, and if that fails, it returns their hexadecimal representation.
      - For objects with a __dict__ attribute, it returns a dictionary of their attributes, attempting to serialize each attribute directly or converting it to a string if it is not JSON-serializable.
      - For all other types of objects, it returns their string representation as a last resort. If the string conversion also fails, it returns None.
  '''

  # Probe optional frameworks with importlib so the variables keep a stable type.
  import importlib
  # Resolve numpy, torch, and tensorflow without hard imports (they are optional).
  def _ProbeOptionalModule(moduleName):
    try:
      return importlib.import_module(moduleName)
    except Exception:
      return None
  # Probe each optional framework once.
  numpyModule: Any = _ProbeOptionalModule("numpy")
  torchModule: Any = _ProbeOptionalModule("torch")
  tensorflowModule: Any = _ProbeOptionalModule("tensorflow")
  # Handle torch device and dtype objects.
  try:
    # Check if torchModule is available.
    if (torchModule is not None):
      # Check if obj is a torch device or dtype.
      if (
        isinstance(obj, torchModule.device) or
        isinstance(obj, torchModule.dtype)
      ):
        # Return the string representation of the object.
        return str(obj)
  except Exception:
    # Pass silently if torch checks fail.
    pass
  # Handle torch Size and Python sets.
  try:
    # Check if torchModule is available.
    if (torchModule is not None):
      # Check if obj is a torch Size or a set.
      if (
        isinstance(obj, torchModule.Size) or
        isinstance(obj, set)
      ):
        # Return the list representation of the object.
        return list(obj)
  except Exception:
    # Pass silently if torch checks fail.
    pass
  # Handle torch Tensor objects.
  try:
    # Check if torchModule is available.
    if (torchModule is not None):
      # Check if obj is a torch Tensor.
      if (isinstance(obj, torchModule.Tensor)):
        # Move tensor to CPU and detach to avoid GPU issues.
        try:
          # Detach and move tensorObj to CPU.
          tensorObj = obj.detach().cpu()
        except Exception:
          # Assign obj to tensorObj if detach fails.
          tensorObj = obj
        # Attempt to convert tensor to list for data preservation.
        try:
          # Convert tensorObj to list format.
          dataList = tensorObj.tolist()
          # Return structured dict for reconstruction capability.
          return {"__Tensor__": True, "Data": dataList, "Shape": list(tensorObj.shape), "Dtype": str(tensorObj.dtype)}
        except Exception:
          # Return string representation if list conversion fails.
          return str(tensorObj)
  except Exception:
    # Pass silently if torch tensor checks fail.
    pass
  # Handle TensorFlow Tensor and Variable objects.
  try:
    # Check if tensorflowModule is available.
    if (tensorflowModule is not None):
      # Check if obj is a TensorFlow Tensor or Variable.
      if (
        isinstance(obj, tensorflowModule.Tensor) or
        isinstance(obj, tensorflowModule.Variable)
      ):
        # Attempt to convert to numpy array.
        try:
          # Convert tensorflow object to numpy array.
          numpyArray = obj.numpy()
          # Convert numpy array to list format.
          dataList = numpyArray.tolist()
          # Return structured dict for reconstruction capability.
          return {"__TensorFlowTensor__": True, "Data": dataList, "Shape": list(numpyArray.shape),
                  "Dtype"               : str(numpyArray.dtype)}
        except Exception:
          # Return a summary dict if numpy conversion fails.
          return {"__TensorFlowTensor__": True, "Shape": str(obj.shape), "Dtype": str(obj.dtype)}
  except Exception:
    # Pass silently if tensorflow checks fail.
    pass
  # Handle NumPy scalar types and arrays.
  if (numpyModule is not None):
    try:
      # Check if obj is a numpy integer or floating point scalar.
      if (isinstance(obj, (numpyModule.integer, numpyModule.floating))):
        # Return the Python scalar value.
        return obj.item()
      # Check if obj is a numpy ndarray.
      if (isinstance(obj, numpyModule.ndarray)):
        # Convert array to list format for data preservation.
        try:
          # Convert numpyArray to list format.
          dataList = obj.tolist()
          # Return structured dict for reconstruction capability.
          return {"__NdArray__": True, "Data": dataList, "Shape": list(obj.shape), "Dtype": str(obj.dtype)}
        except Exception:
          # Return string representation if conversion fails.
          return str(obj)
    except Exception:
      # Pass silently if numpy checks fail.
      pass
  # Handle bytes and bytearray objects.
  try:
    # Check if obj is bytes or bytearray.
    if (isinstance(obj, (bytes, bytearray))):
      # Attempt to decode as utf-8.
      try:
        # Return the decoded string.
        return obj.decode("utf-8")
      except Exception:
        # Return the hex representation if decode fails.
        return obj.hex()
  except Exception:
    # Pass silently if bytes checks fail.
    pass
  # Fallback to object dictionary representation.
  try:
    # Check if obj has a __dict__ attribute.
    if (hasattr(obj, "__dict__")):
      # Initialize the result dictionary.
      resultDict = {}
      # Iterate over items in the __dict__ attribute.
      for key, value in obj.__dict__.items():
        # Attempt to serialize the value directly.
        try:
          # Validate value with json.dumps.
          json.dumps(value)
          # Assign value to resultDict with key.
          resultDict[key] = value
        except TypeError:
          # Attempt to convert value to string.
          try:
            # Assign string representation to resultDict.
            resultDict[key] = str(value)
          except Exception:
            # Assign None if string conversion fails.
            resultDict[key] = None
      # Return the constructed result dictionary.
      return resultDict
  except Exception:
    # Pass silently if __dict__ checks fail.
    pass
  # Last-resort conversion to string.
  try:
    # Return the string representation of obj.
    return str(obj)
  except Exception:
    # Return None if string conversion fails.
    return None


def SimpleSerializeForJson(obj: dict) -> Any:
  r'''
  Serialize an object into JSON-serializable primitives.

  This function attempts to convert a variety of Python objects into structures
  that can be safely passed to json.dumps. It performs a best-effort,
  recursive conversion for common types encountered in scientific and
  machine-learning workflows:
  - NumPy ndarrays -> nested lists
  - NumPy scalars -> native Python scalars
  - dict -> keys converted to strings and values serialized recursively
  - list/tuple -> serialized element-wise to a list
  - numeric types -> returned as-is
  - objects exposing a `tolist` method -> converted via tolist and serialized recursively

  If an object cannot be converted via the above rules, the function falls
  back to using str(obj) for objects that expose `tolist` but fail, or
  returns the object unchanged as a last resort.

  Parameters:
    obj (Any): The object to convert to JSON-serializable form.


  Returns:
    Any: A JSON-serializable representation of `obj` (nested dicts/lists/primitives), or the original object when no conversion was applicable.
  '''

  # Note: If you need a more robust serializer that preserves type metadata
  # (dtype, shape) and includes explicit type tags for reconstruction of
  # tensors/arrays (NumPy, PyTorch, TensorFlow), consider using
  # `ConvertToJsonSerializable` which is designed as a best-effort converter
  # for many ML/data types. `ConvertToJsonSerializable` preserves metadata
  # and adds type tags so data can be reconstructed or identified later;
  # it also tries many conversion strategies and falls back to string or
  # None when conversion is not possible.

  import numbers
  import numpy as np

  # Check whether the object is a NumPy ndarray.
  if (isinstance(obj, np.ndarray)):
    # Convert the ndarray to a nested list and serialize recursively.
    return SimpleSerializeForJson(obj.tolist())
  # Check whether the object is a NumPy scalar.
  if (isinstance(obj, np.generic)):
    # Convert the NumPy scalar to a native Python scalar and return.
    return obj.item()
  # Check whether the object is a dictionary.
  if (isinstance(obj, dict)):
    # Serialize dictionary keys and values recursively into JSON-serializable types.
    return {str(k): SimpleSerializeForJson(v) for k, v in obj.items()}
  # Check whether the object is a list or tuple.
  if (isinstance(obj, (list, tuple))):
    # Serialize each element of the list or tuple recursively.
    return [SimpleSerializeForJson(v) for v in obj]
  # Check whether the object is a numeric scalar.
  if (isinstance(obj, numbers.Number)):
    # Return numeric scalars directly as they are JSON-serializable.
    return obj
  # Check whether the object exposes a tolist method for conversion.
  if (hasattr(obj, "tolist")):
    try:
      # Attempt to convert the object via tolist and serialize recursively.
      return SimpleSerializeForJson(obj.tolist())
    except Exception:
      # Fallback to string representation when tolist conversion fails.
      return str(obj)
  # Return the object unchanged when no special handling applies.
  return obj


def DumpJsonFile(filePath: str, data: Any, indent: int=2, ensureAscii: bool=False) -> None:
  r'''
  Dump data to a JSON file.

  Parameters:
    filePath (str): Path to the JSON file.
    data (object): Data to be dumped to the JSON file.
    indent (int, Optional): Number of spaces for indentation in the JSON file. Default is 2.
    ensureAscii (bool, Optional): If True, all non-ASCII characters in the output are escaped. Default is False.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Open the JSON file in write mode and dump the data.
  with open(filePath, "w", encoding="utf-8") as jsonFile:
    json.dump(data, jsonFile, indent=indent, ensure_ascii=ensureAscii)


def ReadJsonFile(filePath: Union[str, Path]) -> Any:
  r'''
  Read data from a JSON file.

  Parameters:
    filePath (str): Path to the JSON file.


  Returns:
    object: The data read from the JSON file as a Python object.


  Raises:
    AssertionError: If the specified file does not exist.
  '''

  # Check if the file exists.
  assert os.path.exists(filePath), f"File not found: {filePath}"
  # Open the JSON file in read mode and load its contents.
  with open(filePath, "r", encoding="utf-8") as jsonFile:
    try:
      jsonData = json.load(jsonFile)
    except Exception:
      jsonFile.seek(0)
      jsonData = yaml.safe_load(jsonFile)
  return jsonData


def ReadTextFile(filePath: str) -> Any:
  r'''
  Read text from a file.

  Parameters:
    filePath (str): Path to the text file.


  Returns:
    str: The text read from the file.


  Raises:
    AssertionError: If the specified file does not exist.
  '''

  # Check if the file exists.
  assert os.path.exists(filePath), f"File not found: {filePath}"

  # Open the file in read mode with explicit UTF-8 encoding so non-ASCII
  # text written by WriteTextFile round-trips consistently.
  with open(filePath, "r", encoding="utf-8") as f:
    # Read the text from the file.
    text = f.read()
  # Return the read text.
  return text


def LoadYaml(yamlPath: str) -> Any:
  r'''
  Load data from a YAML file.

  Parameters:
    yamlPath (str): Path to the YAML file.


  Returns:
    object: The data loaded from the YAML file as a Python object.


  Raises:
    AssertionError: If the specified file does not exist.
  '''

  # Check if the file exists.
  assert os.path.exists(yamlPath), f"File not found: {yamlPath}"

  # Open the YAML file in read mode with explicit UTF-8 encoding and load
  # its contents with safe_load, which avoids arbitrary object construction
  # from untrusted YAML files.
  with open(yamlPath, "r", encoding="utf-8") as yamlFile:
    yamlData = yaml.safe_load(yamlFile)
  return yamlData


def SaveYaml(yamlPath: str, yamlData: Any, safe: bool=True) -> None:
  r'''
  Save data to a YAML file.

  Parameters:
    yamlPath (str): Path to the YAML file.
    yamlData (object): Data to be saved to the YAML file.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Open the YAML file once in write mode with explicit UTF-8 encoding and
  # dump the data with the requested dumper. The previous implementation
  # opened the file a second time inside the `not safe` branch, truncating
  # the outer handle and leaking it; a single handle fixes both issues.
  with open(yamlPath, "w", encoding="utf-8") as yamlFile:
    if (not safe):
      try:
        yaml.dump(yamlData, yamlFile)
      except Exception as e:
        # Re-raise as ValueError to keep a consistent failure surface.
        raise ValueError(f"Failed to serialize YAML data: {e}")
    else:
      try:
        yaml.safe_dump(yamlData, yamlFile)
      except Exception as e:
        # Re-raise as ValueError to satisfy tests expecting error on anchors/non-serializable
        raise ValueError(f"Failed to serialize YAML data: {e}")


def Hex2RGB(hexColor: Any, isRGBA: bool=False) -> Any:
  r'''
  Convert a hexadecimal color string to an RGB or RGBA tuple.

  Parameters:
    hexColor (str): Hexadecimal color string (e.g., "#RRGGBB" or "RRGGBB").
    isRGBA (bool): If True, return an RGBA tuple; otherwise, return an RGB tuple. Default is False.


  Returns:
    tuple: A tuple representing the RGB or RGBA color.

  .. code-block:: python

    import HMB.Utils as utils

    rgbColor = utils.Hex2RGB("#FF5733")  # Returns (255, 87, 51).
    rgbaColor = utils.Hex2RGB("#FF5733", isRGBA=True)  # Returns (255, 87, 51, 255).
    print(f"RGB Color for #FF5733: {rgbColor}")
    print(f"RGBA Color for #FF5733: {rgbaColor}")
  '''

  hexColor = hexColor.lstrip("#")
  if (len(hexColor) in (3, 4)):
    hexColor = ''.join([c * 2 for c in hexColor])
  if (len(hexColor) == 8):
    r = int(hexColor[0:2], 16)
    g = int(hexColor[2:4], 16)
    b = int(hexColor[4:6], 16)
    a = int(hexColor[6:8], 16)
    return (r, g, b, a) if isRGBA else (r, g, b)
  elif (len(hexColor) == 6):
    r = int(hexColor[0:2], 16)
    g = int(hexColor[2:4], 16)
    b = int(hexColor[4:6], 16)
    return (r, g, b, 255) if isRGBA else (r, g, b)
  else:
    raise ValueError("Invalid hex color length. Expected 3, 4, 6, or 8 characters.")


def AppendOrCreateNewCSV(
  fileName,  # Path to the CSV file.
  data,  # Data to append or create.
  header: Any = None,  # Header for the CSV file.
  mode: str = "a",  # Mode to open the file (default is append).
) -> None:
  r'''
  Append data to a CSV file or create a new one if it does not exist.

  Parameters:
    fileName (str): Path to the CSV file.
    data (list or dict): Data to append to the CSV file. Can be a list of rows (list of lists) or a dictionary.
    header (list, Optional): Header for the CSV file. Required if creating a new file.
    mode (str, Optional): Mode to open the file. Default is "a" (append). It can be changed to "w" (write) if needed.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Append data to a CSV file or create a new one if it does not exist.
  if (not os.path.exists(fileName)):
    # Create a new CSV file with the specified header.
    with open(fileName, "w", newline="") as f:
      writer = csv.writer(f)
      if (header is not None):
        writer.writerow(header)  # Write the header to the CSV file.

  # Append data to the CSV file.
  # newline="" is used to avoid extra blank lines in the CSV file.
  if (header is not None):
    mode = "a"  # Ensure append mode when header is provided.
  with open(fileName, mode, newline="") as f:
    writer = csv.writer(f)
    if (isinstance(data, list)):
      for row in data:
        # Validate row length against header if provided
        if (header is not None and isinstance(row, (list, tuple)) and len(row) != len(header)):
          raise ValueError("Row length does not match header length.")
        writer.writerow(row)  # Write each row of data to the CSV file.
    elif (isinstance(data, dict)):
      if (header is not None and len(list(data.values())) != len(header)):
        raise ValueError("Dict values length does not match header length.")
      writer.writerow(
        [data.get(h) for h in header]
        if (header is not None) else list(data.values())
      )  # Write the data to the CSV file.
    else:
      raise ValueError("Unsupported data type for CSV append.")


# Define the AppendOrCreateNewDataFrameCSV function to append or create a CSV from list or DataFrame.
def AppendOrCreateNewDataFrameCSV(
  fileName,  # Path to the CSV file.
  data,  # Data to append or create; can be a list (of lists/dicts) or a pandas DataFrame.
  header: Any = None,  # Header for the CSV file; required if creating a new file and data is not a DataFrame with columns.
) -> None:
  r'''
  Append data to a CSV file or create a new one if it does not exist.
  Accepts data as either a pandas DataFrame or a list (of lists or dictionaries).

  Parameters:
    fileName (str): Path to the CSV file.
    data (list or pandas.DataFrame): Data to write. If list, must align with header.
    header (list, Optional): Column names. Required if creating a new file and data lacks column info.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Import pandas locally to avoid global dependency.
  import pandas as pd

  # Convert input data to a pandas DataFrame if it is not already one.
  if (isinstance(data, pd.DataFrame)):
    # Use the DataFrame as-is.
    df = data
  elif (isinstance(data, list)):
    # Check if the list is non-empty and contains dictionaries (record-style).
    if (len(data) > 0 and isinstance(data[0], dict)):
      # Construct DataFrame from list of dictionaries.
      df = pd.DataFrame(data)
    else:
      # Assume list of lists/rows; require header for column names.
      if (header is None):
        # Raise an error if header is missing when needed.
        raise ValueError("Header must be provided when data is a list of values (not dicts).")
      # Construct DataFrame using the provided header as columns.
      df = pd.DataFrame(data, columns=header)
  else:
    # Raise an error for unsupported data types.
    raise TypeError("Data must be a pandas DataFrame or a list (of lists or dicts).")

  # Check whether the CSV file already exists.
  if (not os.path.exists(fileName)):
    # File does not exist; create a new one with header.
    finalHeader = header if (header is not None) else df.columns.tolist()
    # Write the DataFrame to a new CSV file with the specified header.
    df.to_csv(fileName, index=False, header=finalHeader)
  else:
    # File exists; append without writing the header.
    df.to_csv(fileName, mode="a", index=False, header=False)


def GroupImagesByClass(inputDir: str, imgExtensions: Optional[Iterable]=None) -> Any:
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

  # Walk once and filter by extension (case-insensitive)
  for path in inputPath.rglob("*"):
    if (not path.is_file()):
      continue
    if (path.suffix.lower() not in imgExtensions):
      continue

    # Determine class name as the top-level folder under inputDir, if any.
    # Example: inputDir/className/aug1/image.jpg -> className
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

  # Sort keys and file lists for deterministic behavior and print counts
  for className in sorted(imageGroups.keys()):
    imageGroups[className] = sorted(imageGroups[className])
    print(f"  Class '{className}': {len(imageGroups[className])} images")

  return imageGroups


def SelectBalancedImages(imageGroups: dict, maxImages: int, seed: int=42) -> Any:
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


def PrintHyperParamsList(hparamsFile: str, returnList: bool=False) -> Any:
  r'''
  Print the list of hyperparameter sets from a hyperparameters file.

  Parameters:
    hparamsFile (str): Path to the hyperparameters file.
    returnList (bool, Optional): If True, return the list of hyperparameter sets instead of printing. Default is False.


  Returns:
    list or None: If `returnList` is True, returns the list of hyperparameter sets; otherwise, returns None.
  '''

  from pathlib import Path

  # Convert the input file path to a Path object for robust path handling.
  hparamsPath = Path(hparamsFile)

  # Attempt to read and parse the hyperparameters file as JSON.
  try:
    # Load the JSON content from the specified file.
    data = ReadJsonFile(hparamsPath)
  except Exception as e:
    # Report an error if the file cannot be read or parsed.
    print(f"ERROR: Could not read hyperparameters file for listing: {e}")
    # Return an empty list if returnList is True, otherwise return None.
    return [] if returnList else None

  # Verify that the top-level JSON structure is a list.
  if (not isinstance(data, list)):
    # Report an error if the file does not contain a JSON array.
    print(f"ERROR: Hyperparameters file does not contain a list: {hparamsPath}")
    # Return an empty list if returnList is True, otherwise return None.
    return [] if returnList else None

  # Initialize an empty list to store formatted hyperparameter summaries if needed.
  result = []

  # Print the header for the hyperparameter listing.
  print("Hyperparameter sets (name - active):")

  # Iterate over each hyperparameter set in the list with a 1-based index.
  for idx, hp in enumerate(data, start=1):
    # Check if the current item is a dictionary; if not, treat it as a raw value.
    if (isinstance(hp, dict)):
      # Extract the "name" field, defaulting to a generated name if missing.
      name = hp.get("name", f"unnamed_{idx}")
      # Extract the "active" field and convert it to a boolean; default to False if missing.
      active = bool(hp.get("active", False))
    else:
      # For non-dictionary entries, use string representation as the name.
      name = str(hp)
      # Mark as inactive since no "active" key can exist.
      active = False

    # Format the display string for this hyperparameter set.
    line = f"  {idx}. {name} - active={active}"

    # Print the formatted line.
    print(line)

    # If returnList is True, append the original hyperparameter entry to the result.
    if (returnList):
      result.append(hp)

    # Print the contents of each hparams dict.
    print(f"     Contents ({type(hp)}): {hp}")

  # Return the list of hyperparameter sets if requested; otherwise, return None.
  return result if (returnList) else None


def FormatNumericWithDelta(value: float, baseValue: Optional[float]=None, fmt: str="{:.2f}") -> Any:
  r'''
  Format a numeric value with its percentage delta relative to a baseline.

  Parameters:
    value (float or None): The current value to format. If None, "N/A" will be returned.
    baseValue (float or None): The baseline value for comparison. If None or zero, the delta will not be computed
      to avoid division by zero.
    fmt (str, Optional): A format string for the value (default is "{:.2f}"). This should be a valid Python format
      string that can be used with the `format` method to format the value. For example, "{:.2f}" will format the
      value to two decimal places, while "{:.1f}" will format it to one decimal place. You can customize this
      format string based on your specific needs for displaying the value. The function will use this format
      string to format the value before appending the percentage delta in parentheses. If the value is missing
      (None), it will return "N/A" regardless of the format string. If the baseValue is missing or zero, it will
      return the formatted value without the delta to avoid division by zero errors.


  Returns:
    str: A formatted string that includes the value and its percentage delta relative to the baseline. The format of the returned string will be:
      - If value is None: "N/A"
      - If baseValue is None or zero: the formatted value without delta (e.g., "123.45")
      - Otherwise: the formatted value followed by the percentage delta in parentheses (e.g., "123.45 (+10.0%)" or "123.45 (-5.0%)").
  '''

  # Return placeholder when value is missing.
  if (value is None):
    return "N/A"
  # Avoid division-by-zero when baseValue is 0 or missing.
  if ((baseValue is None) or (baseValue == 0)):
    return fmt.format(value)
  # Compute percentage delta relative to baseline.
  delta = (value - baseValue) / baseValue * 100.0
  sign = "+" if (delta >= 0) else ""
  # Return formatted string including delta sign.
  return f"{fmt.format(value)} ({sign}{delta:.1f}%)"


def SafeCall(name: Any, fn: Callable, *args, **kwargs) -> Any:
  r'''
  Safely call a function and print its result or any exceptions. It also prints a separator line for clarity.

  Parameters:
    name (str): Name of the function being called (for reporting).
    fn (Callable): The function to call.
    *args: Positional arguments to pass to the function.
    **kwargs: Keyword arguments to pass to the function.


  Returns:
    The result of the function call if successful, or None if an exception occurred.
  '''

  # Attempt to execute the target function with provided arguments.
  try:
    res = fn(*args, **kwargs)
    # Print the function name and its returned result.
    print(f"{name} ->", res)
    # Print a visual separator line.
    print("-" * 40)
    # Return the computed result to the caller.
    return res
    # Catch any runtime exceptions during function execution.
  except Exception as e:
    # Print the function name and exception details.
    print(f"{name} raised {type(e).__name__}:", e)
    # Print a visual separator line.
    print("-" * 40)
    # Return None to indicate failure.
    return None


def SafeTrapz(y: Any, x: Any=None) -> Any:
  r'''
  Robust trapezoidal integration wrapper.

  Tries to use numpy.trapezoid first (NumPy >= 2.0 renamed trapz to trapezoid),
  then numpy.trapz (NumPy < 2.0), and finally a pure-Python implementation that
  computes the trapezoidal rule over the provided samples, so the same call
  works on every NumPy generation.

  Parameters:
    y (Sequence): y values (list/tuple/ndarray)
    x (Sequence|None): x coordinates. If None, samples are assumed to be equally spaced at integer positions 0..len(y)-1.


  Returns:
    float: Approximated integral value (area).
  '''

  try:
    import numpy as np
    # Prefer numpy.trapezoid (NumPy >= 2.0) when available.
    if (hasattr(np, "trapezoid")):
      return float(np.trapezoid(y, x=x))
    # Fall back to numpy.trapz (NumPy < 2.0) when available.
    if (hasattr(np, "trapz")):
      return float(np.trapz(y, x=x))
  except Exception:
    pass

  # Fallback pure-Python trapezoidal integration.
  try:
    ylist = list(y)
    if (x is None):
      xlist = list(range(len(ylist)))
    else:
      xlist = list(x)
    if (len(ylist) != len(xlist)):
      # Shapes mismatch - cannot integrate.
      raise ValueError("y and x must have the same length for trapezoidal integration.")
    area = 0.0
    for i in range(len(ylist) - 1):
      yi = float(ylist[i])
      yi1 = float(ylist[i + 1])
      xi = float(xlist[i])
      xi1 = float(xlist[i + 1])
      area += 0.5 * (yi + yi1) * (xi1 - xi)
    return area
  except Exception:
    # As a last resort, return 0.0.
    return 0.0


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


def CodeCarbonCodeEstimation(func: Callable) -> Any:
  r'''
  Estimate the carbon emissions of a function call using CodeCarbon.
  Reference: https://docs.codecarbon.io/latest/

  You can also use:
    - codecarbon detect (to detect the hardware).
    - codecarbon monitor --no-api -- python XXXX.py (To track any script without changing the code).

  Parameters:
    func (Callable): The function to estimate emissions for. This should be a callable that can be executed without arguments.


  Returns:
    float or None: The estimated carbon emissions in kg CO2 equivalent, or None if estimation fails.
  '''

  try:
    from codecarbon import EmissionsTracker
    tracker = EmissionsTracker()
    tracker.start()
    func()
    emissions = tracker.stop()
    print(f"Estimated carbon emissions: {emissions} kg CO2eq")
    return emissions
  except ImportError:
    print("CodeCarbon is not installed. Please install it to use this feature.")
    return None
  except Exception as e:
    print(f"An error occurred during carbon estimation: {e}")
    return None


# Module-level verbosity for the package's console output (see SetVerbosity).
_verbosityLevel: int = 1


def SetVerbosity(level: int) -> int:
  r'''
  Set the package-wide console verbosity used by :func:`fprint`.

  Levels:
    0 (silent): fprint output is suppressed.
    1 (normal): fprint prints with flush=True (the default, identical to
    the historical behavior of this package).
    2 (debug): identical to 1 today; reserved for extra diagnostics.

  Parameters:
    level (int): Verbosity level in {0, 1, 2}. Values outside the range are clamped.


  Returns:
    int: The verbosity level that is now in effect.

  Examples:
    SetVerbosity(0)  # Silence package console output.
    SetVerbosity(1)  # Restore the default behavior.
  '''

  # Import the module state through the global namespace.
  global _verbosityLevel
  # Clamp the requested level into the supported range.
  _verbosityLevel = max(0, min(int(level), 2))
  # Return the effective level for caller feedback.
  return _verbosityLevel


def GetVerbosity() -> int:
  r'''
  Return the current package-wide console verbosity level.


  Returns:
    int: The verbosity level in effect (0 = silent, 1 = normal, 2 = debug).
  '''

  # Expose the module state read-only.
  return _verbosityLevel


def fprint(msg: Any, *args, **kwargs) -> None:
  r'''
  Print a message with flush=True to ensure it appears immediately in the console.

  The message is suppressed when the package verbosity (see :func:`SetVerbosity`)
  is 0. The default verbosity of 1 keeps the historical behavior exactly.

  Parameters:
    msg (str): The message to print.
    *args: Additional positional arguments to pass to the print function.
    **kwargs: Additional keyword arguments to pass to the print function.

  

  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.'''

  # Honor the package verbosity: level 0 silences all package output.
  if (_verbosityLevel == 0):
    return
  # Delegate to print with flushing so long jobs stream their progress.
  print(msg, flush=True, *args, **kwargs)


class NumpyEncoder(json.JSONEncoder):
  r'''
  Custom JSON encoder for NumPy data types.
  This encoder extends the default JSONEncoder to handle NumPy arrays and scalars.
  It converts NumPy arrays to lists and NumPy scalars to native Python types (int or float) for JSON serialization.
  '''

  # Define the default serialization method.
  def default(self, obj):
    r'''
    Override the default method to handle NumPy data types.

    Parameters:
      obj (Any): The object to serialize.


    Returns:
      Any: A JSON-serializable representation of the object, or the result of the superclass's default method for unsupported types.
    '''

    # Check if the object is a numpy array.
    if (isinstance(obj, numpy.ndarray)):
      # Convert the numpy array to a native Python list.
      return obj.tolist()
    # Check if the object is a numpy scalar (integer or float).
    if (isinstance(obj, (numpy.integer, numpy.floating))):
      # Convert the numpy scalar to a native Python int or float.
      return obj.item()
    # Fallback to the default encoder for other types.
    return super().default(obj)


class Logger():
  r'''
  A custom logger class that wraps around Python's built-in logging module.
  It provides additional features such as optional console printing, file logging, and custom log level icons.
  The Logger class allows you to easily log messages at different levels
  (info, warning, error, critical, success, question) with optional formatting and output destinations.
  '''

  def __init__(
    self,
    name=__name__,
    format=None,
    doPrint=True,
    saveLogToFile=False,
    logFilePath=None
  ):
    r'''
    Initialize the Logger class.
    It configures the logging settings and creates a logger instance.

    Parameters:
      name (str): The name of the logger. Default is the module's __name__.
      format (str, Optional): The logging format string. If None, a default format is used. The default format includes the timestamp, log level, and message.
      doPrint (bool): Whether to also print the message to the console.
      saveLogToFile (bool): Whether to save the log messages to a file.
      logFilePath (str, Optional): The path to the log file. If None, a default path is used.

    Examples
    --------
    .. code-block:: python

      from HMB.Utils import Logger

      # Create a logger instance with default settings.
      logger = Logger(
        name="MyLogger",
        format="%(asctime)s - %(levelname)s - %(message)s",
        doPrint=True,
        saveLogToFile=True,
        logFilePath="logs/my_log.log"
      )

      # Log messages at different levels.
      logger.info("This is an informational message.")
      logger.warning("This is a warning message.")
      logger.error("This is an error message.")
      logger.critical("This is a critical error message.")
      logger.success("This is a success message.")
      logger.question("This is a question message.")
      logger.log("info", "Custom log message with default level.")
    '''

    # Assign the name parameter to the instance variable.
    self.name = name
    # Assign the doPrint parameter to the instance variable.
    self.doPrint = doPrint
    # Assign the saveLogToFile parameter to the instance variable.
    self.saveLogToFile = saveLogToFile
    # Assign the logFilePath parameter to the instance variable.
    self.logFilePath = logFilePath

    # Check if the format parameter is None.
    if (format is None):
      # Assign the default log format string.
      format = "%(asctime)s - %(levelname)s - %(message)s"

    # Configure basic logging settings with the specified format.
    logging.basicConfig(level=logging.INFO, format=format)

    if (self.name is not None):
      # Create the logger instance with the specified name.
      self.logger = logging.getLogger(self.name)
    else:
      # Create the logger instance.
      self.logger = logging.getLogger(__name__)

    # Check if logging to a file is enabled.
    if (self.saveLogToFile):
      # Call the method to set up the file handler.
      self.setupFileHandler()

    # Define the alert system status icon.
    self.alertIcon = "\u26A0\uFE0F "
    # Define the information system status icon.
    self.infoIcon = "\u2139\uFE0F "
    # Define the success system status icon.
    self.successIcon = "\u2705 "
    # Define the error system status icon.
    self.errorIcon = "\u274C "
    # Define the critical system status icon.
    self.criticalIcon = "\u203C\uFE0F "
    # Define the question system status icon.
    self.questionIcon = "\u2753 "

  def setupFileHandler(self):
    r'''
    Set up the file handler for logging to a file.
    This method checks if the log file path is specified, creates the necessary directories if they do not exist,
    and adds a file handler to the logger.
    Returns:
      None.
    '''

    # Check if the log file path is None.
    if (self.logFilePath is None):
      # Assign a default log file path.
      self.logFilePath = "Default.log"

    # Extract the directory path from the log file path.
    logDir = os.path.dirname(self.logFilePath)
    # Check if the directory exists and create it if it does not.
    if (logDir and not os.path.exists(logDir)):
      # Create the missing directories.
      os.makedirs(logDir)

    # Create a file handler instance.
    fileHandler = logging.FileHandler(self.logFilePath)
    # Create a formatter for the file handler.
    fileFormatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    # Set the formatter for the file handler.
    fileHandler.setFormatter(fileFormatter)
    # Add the file handler to the logger.
    self.logger.addHandler(fileHandler)

  def info(self, msg):
    r'''
    Log an informational message.

    Parameters:
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Log the message at the info level.
    self.logger.info(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the info icon.
      formattedMsgWithIcon = f"{self.infoIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def warning(self, msg):
    r'''
    Log a warning message.

    Parameters:
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Log the message at the warning level.
    self.logger.warning(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the alert icon.
      formattedMsgWithIcon = f"{self.alertIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def error(self, msg):
    r'''
    Log an error message.

    Parameters:
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Log the message at the error level.
    self.logger.error(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the error icon.
      formattedMsgWithIcon = f"{self.errorIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def critical(self, msg):
    r'''
    Log a critical error message.

    Parameters:
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Log the message at the critical level.
    self.logger.critical(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the critical icon.
      formattedMsgWithIcon = f"{self.criticalIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def success(self, msg):
    r'''
    Log a success message.

    Parameters:
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Log the message at the info level to represent success.
    self.logger.info(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the success icon.
      formattedMsgWithIcon = f"{self.successIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def question(self, msg):
    r'''
    Log a question message.

    Parameters:
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Log the message at the info level to represent a question.
    self.logger.info(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the question icon.
      formattedMsgWithIcon = f"{self.questionIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def log(self, level, msg):
    r'''
    Log a message at a specified level.

    Parameters:
      level (str): The logging level ("info", "warning", "error", "critical", "success", "question").
      msg (str): The message to log.
    Returns:
      None.
    '''

    # Convert the level string to lowercase for consistent comparison.
    level = level.lower()

    # Check if the level is info.
    if (level == "info"):
      # Call the info method.
      self.info(msg)
    # Check if the level is warning.
    elif (level == "warning"):
      # Call the warning method.
      self.warning(msg)
    # Check if the level is error.
    elif (level == "error"):
      # Call the error method.
      self.error(msg)
    # Check if the level is critical.
    elif (level == "critical"):
      # Call the critical method.
      self.critical(msg)
    # Check if the level is success.
    elif (level == "success"):
      # Call the success method.
      self.success(msg)
    # Check if the level is question.
    elif (level == "question"):
      # Call the question method.
      self.question(msg)
      # Handle any unrecognized logging level.
    else:
      # Log the message at the default info level.
      self.logger.info(msg)
      # Check if printing to the console is enabled.
      if (self.doPrint):
        # Print the message to the console.
        fprint(msg)


def ConvertToCamelCase(text: str) -> Any:
  r'''
  Convert a string to CamelCase format.

  Parameters:
    text (str): The input string to convert. It can contain spaces or underscores as word delimiters.


  Returns:
    str: The converted string in CamelCase format. Each word's first letter is capitalized, and all words are concatenated without spaces or underscores.
  '''

  # Replace underscores with spaces to unify the delimiter.
  normalizedText = text.replace("_", " ")
  # Split the normalized text into individual words.
  words = normalizedText.split()
  # Check if the resulting list of words is empty.
  if (not words):
    # Return the original text if no words were found.
    return text
  # Capitalize the first letter of each word and join them together.
  camelText = "".join(word.capitalize() for word in words)
  # Return the newly formatted CamelCase string.
  return camelText


# ===========================================================================================
# Utility functions for safe file writes, string helpers, iterables, and numeric ranges.
# ===========================================================================================

def AtomicWriteText(filePath: str, text: Any, encoding: str="utf-8") -> Any:
  r'''
  Write text to a file atomically so readers never observe a partial write.

  The text is first written to a temporary file in the same directory, which is
  then moved onto the target path with :func:`os.replace` (an atomic rename on
  the same filesystem). If anything fails during the write, the original file
  is left untouched.

  Parameters:
    filePath (str): Path to the target file.
    text (str): Text content to write.
    encoding (str, Optional): Encoding used for both the temporary and final file. Default is "utf-8".


  Returns:
    str: The path of the target file that was written.

  Examples:
    AtomicWriteText("config.txt", "key=value")
  '''

  # Import the temporary-file helper locally to keep the module import surface stable.
  import tempfile

  # Resolve the target directory once so the temporary file lives on the same filesystem.
  targetDir = os.path.dirname(os.path.abspath(filePath)) or "."
  # Create a named temporary file in the target directory (required for atomic rename).
  fd, tmpPath = tempfile.mkstemp(prefix=".hmb_tmp_", dir=targetDir, text=True)
  try:
    # Write the payload through the file descriptor and flush it to disk.
    with os.fdopen(fd, "w", encoding=encoding) as tmpFile:
      tmpFile.write(text)
      tmpFile.flush()
      os.fsync(tmpFile.fileno())
    # Atomically replace the target with the fully written temporary file.
    os.replace(tmpPath, filePath)
  except Exception:
    # Clean up the orphaned temporary file before re-raising the failure.
    if (os.path.exists(tmpPath)):
      os.remove(tmpPath)
    raise
  # Return the target path for call chaining.
  return filePath


def AtomicWriteJson(filePath: str, data: Any, indent: int=2, ensureAscii: bool=False) -> Any:
  r'''
  Write JSON data to a file atomically (see :func:`AtomicWriteText`).

  Parameters:
    filePath (str): Path to the target JSON file.
    data (object): JSON-serializable payload.
    indent (int, Optional): Indentation passed to :func:`json.dumps`. Default is 2.
    ensureAscii (bool, Optional): If True, escape non-ASCII characters. Default is False.


  Returns:
    str: The path of the target file that was written.
  '''

  # Serialize first so encoding failures never touch the target file.
  text = json.dumps(data, indent=indent, ensure_ascii=ensureAscii, cls=NumpyEncoder)
  # Delegate the on-disk swap to the atomic text writer.
  return AtomicWriteText(filePath, text)


def AtomicWriteYaml(yamlPath: str, yamlData: Any, safe: bool=True) -> Any:
  r'''
  Write YAML data to a file atomically (see :func:`AtomicWriteText`).

  Parameters:
    yamlPath (str): Path to the target YAML file.
    yamlData (object): YAML-serializable payload.
    safe (bool, Optional): When True (default) use ``yaml.safe_dump``; otherwise allow the full dumper.


  Returns:
    str: The path of the target file that was written.


  Raises:
    ValueError: If the data cannot be serialized with the requested dumper.
  '''

  # Pick the dumper that matches the requested safety level.
  dumper = yaml.safe_dump if (safe) else yaml.dump
  try:
    # Render the payload to a string up front.
    text = dumper(yamlData)
  except Exception as e:
    # Re-raise as ValueError to keep a consistent failure surface with SaveYaml.
    raise ValueError(f"Failed to serialize YAML data: {e}")
  # Delegate the on-disk swap to the atomic text writer.
  return AtomicWriteText(yamlPath, text)


def Slugify(text: str, separator: str="-", maxLength: Optional[int]=None) -> Any:
  r'''
  Convert arbitrary text into a filesystem- and URL-safe slug.

  Non-alphanumeric characters are replaced with the separator, runs of
  separators are collapsed, and leading/trailing separators are stripped.
  Unicode letters are kept as-is (no transliteration).

  Parameters:
    text (str): Input text to slugify.
    separator (str, Optional): Separator replacing invalid characters. Default is "-".
    maxLength (int, Optional): When provided, truncate the slug to at most this many characters without cutting a trailing separator.


  Returns:
    str: The slugified text (lowercase).

  Examples:
    Slugify("Hello, World! (v2)") -> "hello-world-v2"
  '''

  # Import the regular expression module for character class replacement.
  import re

  # Lowercase the input so the slug is conventionally lowercase.
  text = str(text).lower().strip()
  # Replace every run of characters that are not letters, digits, or whitespace with one separator.
  text = re.sub(r"[^\w\s]", separator, text)
  # Collapse whitespace and repeated separators into a single separator.
  text = re.sub(r"[\s" + re.escape(separator) + r"]+", separator, text)
  # Strip separators from both ends of the slug.
  text = text.strip(separator)
  # Optionally enforce a maximum length without leaving a dangling separator.
  if (maxLength is not None and len(text) > maxLength):
    text = text[:maxLength].rstrip(separator)
  # Return the final slug.
  return text


def TruncateText(text: Any, maxWidth: int, suffix: str="...") -> Any:
  r'''
  Truncate text to a maximum display width, appending a suffix when cut.

  Parameters:
    text (str): Input text.
    maxWidth (int): Maximum number of characters to keep (including the suffix when truncation happens).
    suffix (str, Optional): Suffix appended when the text is truncated. Default is "...".


  Returns:
    str: The possibly truncated text.

  Examples:
    TruncateText("abcdef", 5) -> "ab..."
  '''

  # Normalize the input to a plain string.
  text = str(text)
  # Only truncate when the text genuinely exceeds the allowed width.
  if (len(text) <= maxWidth):
    return text
  # Never return a negative slice when the suffix alone fills the width.
  keep = max(maxWidth - len(suffix), 0)
  # Append the suffix to the truncated head of the text.
  return text[:keep] + suffix


def FormatBytes(size: Union[int, float], binary: bool=False) -> Any:
  r'''
  Format a byte count as a human-readable string.

  Parameters:
    size (int or float): Number of bytes (negative values are preserved).
    binary (bool, Optional): When True use 1024-based (KiB/MiB) units; otherwise 1000-based (KB/MB). Default is False.


  Returns:
    str: Human-readable size such as "1.50 MB" or "1.40 MiB".

  Examples:
    FormatBytes(1536) -> "1.54 KB"
    FormatBytes(1536, binary=True) -> "1.50 KiB"
  '''

  # Pick the divisor and unit labels for the requested convention.
  divisor = 1024.0 if (binary) else 1000.0
  units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"] if (binary) else ["B", "KB", "MB", "GB", "TB", "PB"]
  # Preserve the sign so negative sizes round-trip sensibly.
  sign = "-" if (size < 0) else ""
  magnitude: float = abs(float(size))
  # Walk up the unit ladder while the value still shrinks meaningfully.
  unitIndex = 0
  while (magnitude >= divisor and unitIndex < len(units) - 1):
    magnitude /= divisor
    unitIndex += 1
  # Choose a precision that avoids trailing zeros for whole bytes.
  if (unitIndex == 0):
    return f"{sign}{int(size)} {units[unitIndex]}"
  # Format fractional sizes with two decimals.
  return f"{sign}{magnitude:.2f} {units[unitIndex]}"


def ParseSizeString(sizeText: str) -> int:
  r'''
  Parse a human-readable size string (for example "10MB" or "1.5 GiB") into bytes.

  Parameters:
    sizeText (str): Size string consisting of a number followed by an optional unit (B, KB, MB, GB, TB, KiB, MiB, GiB, TiB; case-insensitive).


  Returns:
    int: The size converted to bytes (a plain count, so binary units use 1024 and decimal units use 1000).


  Raises:
    ValueError: If the string cannot be parsed.

  Examples:
    ParseSizeString("10MB") -> 10000000
    ParseSizeString("1.5GiB") -> 1610612736
  '''

  # Import the regular expression module to split the numeric part from the unit.
  import re

  # Match an optional sign, a number, and a trailing unit made of letters.
  match = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$", str(sizeText))
  if (match is None):
    raise ValueError(f"Cannot parse size string: {sizeText!r}")
  # Convert the numeric part to float so fractional sizes are supported.
  value = float(match.group(1))
  # Normalize the unit to uppercase without the "I" of IEC prefixes.
  unit = match.group(2).upper().replace("I", "")
  # Multiplication table for the supported units (empty means plain bytes).
  factors = {
    ""   : 1,
    "B"  : 1,
    "K"  : 1024, "KB" : 1024,
    "M"  : 1024 ** 2, "MB" : 1024 ** 2,
    "G"  : 1024 ** 3, "GB" : 1024 ** 3,
    "T"  : 1024 ** 4, "TB" : 1024 ** 4,
    "P"  : 1024 ** 5, "PB" : 1024 ** 5,
  }
  # Reject units the table does not know about.
  if (unit not in factors):
    raise ValueError(f"Unknown size unit in: {sizeText!r}")
  # Scale the value and return it as an integral byte count.
  return int(value * factors[unit])


def IsIterable(obj: Any) -> bool:
  r'''
  Check whether an object is iterable (strings and bytes included).

  Parameters:
    obj (object): Object to test.


  Returns:
    bool: True when iterating over the object is expected to work.

  Examples:
    IsIterable([1, 2]) -> True
    IsIterable(42) -> False
  '''

  # Try to obtain an iterator; any failure means the object is not iterable.
  try:
    iter(obj)
  except TypeError:
    return False
  # The object yielded an iterator, so it is iterable.
  return True


def ChunkIterable(iterable: Any, chunkSize: int) -> Any:
  r'''
  Yield successive fixed-size chunks from an iterable.

  The last chunk may be shorter than ``chunkSize``. Works with generators
  without materializing the whole sequence in memory.

  Parameters:
    iterable (iterable): Input sequence or generator.
    chunkSize (int): Positive number of items per chunk.

  Yields:
    list: The next chunk of items.


  Raises:
    ValueError: If ``chunkSize`` is not a positive integer.


  Returns:
    None. This function performs its operation (print/save/configure) and returns nothing.

  Examples:
    list(ChunkIterable([1, 2, 3, 4, 5], 2)) -> [[1, 2], [3, 4], [5]]
  '''

  # Validate the chunk size before touching the iterable.
  if (not isinstance(chunkSize, int) or chunkSize <= 0):
    raise ValueError("chunkSize must be a positive integer.")
  # Accumulate items until the chunk is full, then emit it.
  chunk = []
  for item in iterable:
    # Append the item to the current chunk.
    chunk.append(item)
    # Emit and reset once the chunk reached its target size.
    if (len(chunk) == chunkSize):
      yield chunk
      chunk = []
  # Emit any remaining partial chunk.
  if (chunk):
    yield chunk


def RetryCall(func: Callable, attempts: int=3, delay: float=1.0, backoff: float=2.0, exceptions: Any=(Exception, ), *args, **kwargs) -> Any:
  r'''
  Call ``func`` retrying on the given exception types with exponential backoff.

  Parameters:
    func (callable): Function to call.
    attempts (int, Optional): Maximum number of attempts (must be >= 1). Default is 3.
    delay (float, Optional): Seconds to wait before the second attempt. Default is 1.0.
    backoff (float, Optional): Multiplier applied to the delay after each failed attempt. Default is 2.0.
    exceptions (tuple, Optional): Exception types that trigger a retry. Default is (Exception,).
    *args: Positional arguments forwarded to ``func``.
    **kwargs: Keyword arguments forwarded to ``func``.


  Returns:
    object: Whatever ``func`` returns on its first successful attempt.


  Raises:
    ValueError: If ``attempts`` is below one.
    Exception: The last exception raised by ``func`` after all attempts are exhausted.
  '''

  # Import the time module locally for the inter-attempt sleep.
  import time

  # Validate the attempt count up front.
  if (attempts < 1):
    raise ValueError("attempts must be at least 1.")
  # Track the current wait so the backoff can grow between attempts.
  currentDelay = delay
  # Try up to `attempts` times, remembering the last failure.
  lastException: Optional[BaseException] = None
  for attempt in range(attempts):
    try:
      # Invoke the wrapped function with the forwarded arguments.
      return func(*args, **kwargs)
    except exceptions as e:
      # Remember the failure for a potential re-raise.
      lastException = e
      # Only sleep when another attempt remains.
      if (attempt < attempts - 1):
        time.sleep(currentDelay)
        currentDelay *= backoff
  # All attempts failed: re-raise the last observed exception (the loop guarantees one).
  assert lastException is not None
  raise lastException


def GetTimestamp(timeFormat: str="%Y%m%d_%H%M%S", utc: bool=False) -> Any:
  r'''
  Return the current time as a formatted timestamp string.

  Parameters:
    timeFormat (str, Optional): :mod:`time`/``strftime`` format string. Default is "%Y%m%d_%H%M%S".
    utc (bool, Optional): When True use UTC instead of local time. Default is False.


  Returns:
    str: The formatted timestamp.

  Examples:
    GetTimestamp -> "20260101_120000"
  '''

  # Import the datetime helpers locally to keep the module import surface stable.
  from datetime import datetime, timezone

  # Pick the UTC "now" or the local "now" as requested.
  now = datetime.now(timezone.utc) if (utc) else datetime.now()
  # Format the chosen instant with the caller's format string.
  return now.strftime(timeFormat)


def GetUniquePath(basePath: str) -> Any:
  r'''
  Return a path that does not collide with existing files by appending " (1)", " (2)", ... before the extension.

  Parameters:
    basePath (str): Desired path (for example "results/model.pth").


  Returns:
    str: A path with the same directory and extension, guaranteed not to exist at call time.

  Examples:
    With "report.txt" existing, GetUniquePath("report.txt") -> "report (1).txt"
  '''

  # Split the requested path into directory, stem, and extension.
  directory = os.path.dirname(basePath) or "."
  fileName = os.path.basename(basePath)
  stem, ext = os.path.splitext(fileName)
  # Start with the requested path itself.
  candidate = basePath
  counter = 1
  # Keep incrementing the parenthetical suffix while the candidate exists.
  while (os.path.exists(candidate)):
    candidate = os.path.join(directory, f"{stem} ({counter}){ext}")
    counter += 1
  # Return the first free path.
  return candidate


def ReadFileWithFallbackEncodings(filePath: str, encodings: Optional[Iterable]=None) -> Any:
  r'''
  Read a text file trying several encodings in order until one decodes cleanly.

  Parameters:
    filePath (str): Path to the text file.
    encodings (list, Optional): Encodings to try in order. Default is ["utf-8", "utf-8-sig", "latin-1"].


  Returns:
    tuple: A ``(text, encoding)`` pair where ``text`` is the decoded content and ``encoding`` is the codec that succeeded.


  Raises:
    AssertionError: If the file does not exist.
    UnicodeDecodeError: If none of the candidate encodings can decode the file.
  '''

  # Fall back to the default codec ladder when the caller provided none.
  if (encodings is None):
    encodings = ["utf-8", "utf-8-sig", "latin-1"]
  # Verify the file exists before attempting any decode.
  assert os.path.exists(filePath), f"File not found: {filePath}"
  # Read the raw bytes once so each candidate decodes from memory.
  with open(filePath, "rb") as f:
    rawData = f.read()
  # Try each encoding in order, remembering failures for the final error.
  lastError: Optional[BaseException] = None
  for encoding in encodings:
    try:
      # Decode the raw bytes with the candidate codec.
      return rawData.decode(encoding), encoding
    except UnicodeDecodeError as e:
      lastError = e
  # No codec worked: re-raise the last decode failure (the loop guarantees one).
  assert lastError is not None
  raise lastError


def DeepMergeDicts(baseDict: Any, overrideDict: dict) -> Any:
  r'''
  Recursively merge two dictionaries, returning a new merged dictionary.

  Values from ``overrideDict`` win on conflicts except when both sides are
  dictionaries, in which case they are merged recursively. Neither input is
  modified.

  Parameters:
    baseDict (dict): Dictionary providing defaults.
    overrideDict (dict): Dictionary whose values take precedence.


  Returns:
    dict: A new dictionary containing the merged content.

  Examples:
    DeepMergeDicts({"a": {"x": 1}}, {"a": {"y": 2}}) -> {"a": {"x": 1, "y": 2}}
  '''

  # Start from a shallow copy of the base dictionary.
  merged = dict(baseDict)
  # Fold every key of the override dictionary into the copy.
  for key, value in overrideDict.items():
    # Merge recursively when both sides hold mappings.
    if (key in merged and isinstance(merged[key], dict) and isinstance(value, dict)):
      merged[key] = DeepMergeDicts(merged[key], value)
    else:
      # Otherwise the override value simply wins.
      merged[key] = value
  # Return the freshly merged dictionary.
  return merged


def Clamp(value: float, minValue: float, maxValue: float) -> Any:
  r'''
  Clamp a numeric value into the inclusive range [minValue, maxValue].

  Parameters:
    value (int or float): Value to clamp.
    minValue (int or float): Lower bound of the range.
    maxValue (int or float): Upper bound of the range.


  Returns:
    int or float: The clamped value (same numeric type family as the input).


  Raises:
    ValueError: If ``minValue`` is greater than ``maxValue``.

  Examples:
    Clamp(15, 0, 10) -> 10
    Clamp(-3, 0, 10) -> 0
  '''

  # Reject inverted ranges instead of silently swapping the bounds.
  if (minValue > maxValue):
    raise ValueError("minValue must not exceed maxValue.")
  # Apply min/max in the right order to pin the value into the range.
  return max(minValue, min(maxValue, value))


def Rescale(value: float, inMin: int, inMax: int, outMin: float=0.0, outMax: float=1.0, clamp: bool=True) -> Any:
  r'''
  Linearly rescale a value from one range to another.

  Parameters:
    value (float): Input value expressed in the [inMin, inMax] range.
    inMin (float): Lower bound of the input range.
    inMax (float): Upper bound of the input range.
    outMin (float, Optional): Lower bound of the output range. Default is 0.0.
    outMax (float, Optional): Upper bound of the output range. Default is 1.0.
    clamp (bool, Optional): When True (default) clamp the result into [outMin, outMax].


  Returns:
    float: The rescaled value.


  Raises:
    ValueError: If the input range is degenerate (inMin == inMax).

  Examples:
    Rescale(5, 0, 10, 0, 100) -> 50.0
  '''

  # A degenerate input range cannot define a linear mapping.
  if (inMin == inMax):
    raise ValueError("inMin and inMax must differ.")
  # Compute the normalized position of the value inside the input range.
  normalized = (value - inMin) / (inMax - inMin)
  # Map the normalized position onto the output range.
  result = outMin + normalized * (outMax - outMin)
  # Optionally clamp the result so it stays inside the output range.
  if (clamp):
    result = Clamp(result, min(outMin, outMax), max(outMin, outMax))
  # Return the rescaled value.
  return result


def NormalizeList(values: float, minValue: Optional[float]=None, maxValue: Optional[float]=None) -> Any:
  r'''
  Normalize a sequence of numbers to the [0, 1] range using its own or provided extremes.

  Parameters:
    values (sequence): Numbers to normalize.
    minValue (float, Optional): Explicit lower extreme; when None the sequence minimum is used.
    maxValue (float, Optional): Explicit upper extreme; when None the sequence maximum is used.


  Returns:
    numpy.ndarray: Array of normalized values with the same length as the input.


  Raises:
    ValueError: If the effective range is degenerate (all values equal).

  Examples:
    NormalizeList([0, 5, 10]) -> array([0. , 0.5, 1. ])
  '''

  # Convert the input to a float array once.
  arr = numpy.asarray(values, dtype=float)
  # Fall back to the sequence's own extremes when none were provided.
  if (minValue is None):
    minValue = arr.min()
  if (maxValue is None):
    maxValue = arr.max()
  # Reject a degenerate range (would divide by zero).
  if (minValue == maxValue):
    raise ValueError("Cannot normalize a degenerate range (min == max).")
  # Apply the linear min-max normalization.
  return (arr - minValue) / (maxValue - minValue)

def SanitizeFileName(name: Any, replacement: str="-", maxLength: Optional[int]=None) -> Any:
  r'''
  Sanitize a string so it is safe to use as a file name on common platforms.

  Characters that are problematic on Windows, macOS, or Linux (path separators,
  colons, wildcards, control characters) are replaced, leading/trailing dots
  and spaces are trimmed, and reserved device names (CON, PRN, AUX, NUL,
  COM1-9, LPT1-9) are prefixed with an underscore.

  Parameters:
    name (str): Proposed file name (without directory components).
    replacement (str, Optional): Replacement string for invalid characters. Default is "-".
    maxLength (int, Optional): If set, truncates the result to this length. Default is None.


  Returns:
    str: A sanitized file name safe for common file systems.

  Examples:
    SanitizeFileName("my<report>*2026?.txt")  # -> "my-report-2026-.txt"
  '''

  import re

  # Guard against non-string inputs by stringifying them once.
  name = str(name)
  # Replace characters that are invalid or dangerous in file names.
  sanitized = re.sub(r'[\\/:*?"<>|\x00-\x1f]', replacement, name)
  # Collapse replacement runs introduced by adjacent invalid characters.
  if (replacement):
    sanitized = re.sub(re.escape(replacement) + "{2,}", replacement, sanitized)
  # Strip leading/trailing dots, spaces, and dangling replacement characters.
  sanitized = sanitized.strip(" ." + (replacement if replacement else ""))
  # Fall back to a non-empty default when nothing survives sanitization.
  if (not sanitized or (replacement and set(sanitized) <= set(replacement))):
    sanitized = "unnamed"
  # Prefix Windows reserved device names so they remain usable as files.
  reserved = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
  if (sanitized.upper() in reserved):
    sanitized = "_" + sanitized
  # Optionally truncate while keeping the extension intact when possible.
  if (maxLength is not None and len(sanitized) > maxLength):
    root, dot, ext = sanitized.rpartition(".")
    if (dot and len(ext) <= 10 and len(root) > 0):
      sanitized = root[:maxLength - len(ext) - 1] + "." + ext
    else:
      sanitized = sanitized[:maxLength]
  # Return the sanitized name.
  return sanitized


def EnsureDirectory(path: str) -> str:
  r'''
  Create a directory (and parents) if it does not exist and return the path.

  This is a thin, race-tolerant wrapper around :func:`os.makedirs` with
  ``exist_ok=True``: concurrent creators do not raise, while real failures
  (permissions, a file occupying the path) still propagate.

  Parameters:
    path (str or os.PathLike): Directory path to create.


  Returns:
    str: The directory path that now exists, as a string.

  Examples:
    EnsureDirectory("outputs/runs/run-001")
  '''

  # Create the directory tree, tolerating concurrent creation.
  os.makedirs(path, exist_ok=True)
  # Return the path for call chaining.
  return str(path)


def ListFiles(directory: str, extensions: Optional[Iterable]=None, recursive: bool=False, fullPath: bool=True) -> Any:
  r'''
  List files in a directory, optionally filtered by extension and recursion.

  Parameters:
    directory (str): Directory to scan.
    extensions (iterable, Optional): Case-insensitive extensions to keep (with or without the leading dot). Default is None (all files).
    recursive (bool, Optional): Whether to walk subdirectories. Default is False.
    fullPath (bool, Optional): Whether to return absolute paths instead of bare names. Default is True.


  Returns:
    list: Sorted list of matching file paths (or names).

  Examples:
    ListFiles("data", extensions=[".png", ".jpg"])
  '''

  import glob as _glob

  # Normalize the extension filter into a lowercase set with leading dots.
  exts = None
  if (extensions is not None):
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in extensions}
  # Choose a recursive or flat walk.
  pattern = "**/*" if recursive else "*"
  matches = _glob.glob(os.path.join(directory, pattern), recursive=recursive)
  # Keep only regular files.
  files = [m for m in matches if os.path.isfile(m)]
  # Apply the extension filter when requested.
  if (exts is not None):
    files = [f for f in files if os.path.splitext(f)[1].lower() in exts]
  # Sort for deterministic output regardless of file system order.
  files.sort()
  # Return either absolute paths or bare file names.
  if (fullPath):
    return [os.path.abspath(f) for f in files]
  return [os.path.basename(f) for f in files]


def GetFileHash(filePath: str, algorithm: str="sha256", chunkSize: int=65536) -> Any:
  r'''
  Compute the cryptographic hash of a file's contents without loading it fully into memory.

  Parameters:
    filePath (str): Path to the file to hash.
    algorithm (str, Optional): Any algorithm name available in :mod:`hashlib` ("md5", "sha1", "sha256", ...). Default is "sha256".
    chunkSize (int, Optional): Read block size in bytes. Default is 65536.


  Returns:
    str: Hexadecimal digest of the file contents.


  Raises:
    ValueError: If the algorithm is not available in hashlib.

  Examples:
    GetFileHash("model.pt")  # -> "9f86d0818..."
  '''

  import hashlib

  # Resolve the algorithm once and fail early on unknown names.
  try:
    hasher = hashlib.new(algorithm)
  except ValueError:
    raise ValueError(f"Unknown hash algorithm: {algorithm}")
  # Stream the file in blocks to support arbitrarily large files.
  with open(filePath, "rb") as f:
    while (True):
      block = f.read(chunkSize)
      if (not block):
        break
      hasher.update(block)
  # Return the final digest in hex form.
  return hasher.hexdigest()


def GetDirectorySize(directory: str) -> Any:
  r'''
  Compute the total size, in bytes, of all files inside a directory tree.

  Parameters:
    directory (str): Directory to measure.


  Returns:
    int: Total size in bytes (0 when the directory is empty or missing).

  Examples:
    GetDirectorySize("outputs")  # -> 1048576
  '''

  # Accumulate sizes across the tree, ignoring missing paths gracefully.
  total = 0
  for root, _, files in os.walk(directory):
    for name in files:
      path = os.path.join(root, name)
      try:
        total += os.path.getsize(path)
      except OSError:
        # Skip files that vanish or are unreadable mid-walk.
        continue
  # Return the accumulated size.
  return total


def GenerateRandomString(length: int=12, useUppercase: bool=True, useDigits: bool=True, seed: Optional[int]=None) -> str:
  r'''
  Generate a random string suitable for identifiers, run names, or temp labels.

  Parameters:
    length (int, Optional): Number of characters to generate. Default is 12.
    useUppercase (bool, Optional): Whether uppercase letters are allowed. Default is True.
    useDigits (bool, Optional): Whether digits are allowed. Default is True.
    seed (int, Optional): Seed for reproducible strings. Default is None.


  Returns:
    str: Random string built from the allowed alphabet (always non-empty).

  Examples:
    GenerateRandomString(8)  # -> "aB3xK9mP"
  '''

  import secrets

  # Build the allowed alphabet, always including lowercase letters.
  alphabet = "abcdefghijklmnopqrstuvwxyz"
  if (useUppercase):
    alphabet += "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
  if (useDigits):
    alphabet += "0123456789"
  # Use seeded random for reproducibility, or cryptographically strong choice otherwise.
  if (seed is not None):
    import random as _random
    rng = _random.Random(seed)
    return "".join(rng.choice(alphabet) for _ in range(max(0, length)))
  # Default path: secrets-based generation.
  return "".join(secrets.choice(alphabet) for _ in range(max(0, length)))


def GetUUID(version: int=4, namespace: Any=None, name: Any=None) -> str:
  r'''
  Return a UUID string (version 1, 3, 4, or 5).

  Parameters:
    version (int, Optional): UUID version to generate (1, 3, 4, or 5). Default is 4.
    namespace (uuid.UUID or str, Optional): Namespace required for versions 3 and 5 (defaults to uuid.NAMESPACE_DNS).
    name (str, Optional): Name string required for versions 3 and 5.


  Returns:
    str: Canonical UUID string.


  Raises:
    ValueError: If the version is unsupported or required arguments are missing.

  Examples:
    GetUUID       # -> "0b8f0d3e-..."
    GetUUID(5, name="run-001")
  '''

  import uuid

  # Dispatch on the requested UUID version.
  if (version == 1):
    return str(uuid.uuid1())
  if (version == 4):
    return str(uuid.uuid4())
  if (version in (3, 5)):
    # Namespaced versions require a name; default to the DNS namespace.
    if (name is None):
      raise ValueError(f"UUID version {version} requires a 'name' argument.")
    ns = namespace if namespace is not None else uuid.NAMESPACE_DNS
    if (isinstance(ns, str)):
      ns = uuid.UUID(ns)
    if (version == 3):
      return str(uuid.uuid3(ns, name))
    return str(uuid.uuid5(ns, name))
  # Reject unsupported versions.
  raise ValueError(f"Unsupported UUID version: {version}")


def SafeDivide(numerator: Any, denominator: int, default: float=0.0, epsilon: float=1e-12) -> Any:
  r'''
  Divide two values, returning a default instead of raising (or producing inf) on zero denominators.

  Parameters:
    numerator (float or array-like): Numerator value(s).
    denominator (float or array-like): Denominator value(s).
    default (float, Optional): Value returned where the denominator is (near) zero. Default is 0.0.
    epsilon (float, Optional): Absolute threshold under which a denominator is treated as zero. Default is 1e-12.


  Returns:
    float or numpy.ndarray: Element-wise safe division result.

  Examples:
    SafeDivide(1, 0)          # -> 0.0
    SafeDivide([1, 2], [2, 0])  # -> [0.5, 0.0]
  '''

  # Convert inputs once so scalars and arrays share one code path.
  num = numpy.asarray(numerator, dtype=float)
  den = numpy.asarray(denominator, dtype=float)
  # Identify denominators that are effectively zero.
  zeroMask = numpy.abs(den) < epsilon
  # Protect the division, then substitute the default where masked.
  with numpy.errstate(divide="ignore", invalid="ignore"):
    safeDen = numpy.where(zeroMask, 1.0, den)
    result = num / safeDen
  result = numpy.where(zeroMask, default, result)
  # Collapse 0-d arrays back to Python floats for scalar inputs.
  if (result.ndim == 0):
    return float(result)
  # Return arrays unchanged.
  return result


def IsClose(value: float, target: Any, tolerance: float=1e-9) -> Any:
  r'''
  Check whether a value is within an absolute tolerance of a target.

  Parameters:
    value (float or array-like): Value(s) to test.
    target (float or array-like): Reference value(s).
    tolerance (float, Optional): Maximum absolute difference accepted. Default is 1e-9.


  Returns:
    bool or numpy.ndarray: True where ``abs(value - target) <= tolerance``.

  Examples:
    IsClose(0.1 + 0.2, 0.3)  # -> True
  '''

  # Delegate to numpy for scalar and array inputs alike.
  result = numpy.abs(numpy.asarray(value, dtype=float) - numpy.asarray(target, dtype=float)) <= tolerance
  # Collapse 0-d results to plain booleans.
  if (isinstance(result, numpy.ndarray) and result.ndim == 0):
    return bool(result)
  # Return arrays or native bools unchanged.
  return result


def RoundToSignificantFigures(value: float, figures: int=3) -> Any:
  r'''
  Round a value to a fixed number of significant figures.

  Parameters:
    value (float or array-like): Value(s) to round.
    figures (int, Optional): Number of significant figures to keep (at least 1). Default is 3.


  Returns:
    float or numpy.ndarray: Rounded value(s); zero is returned unchanged.

  Examples:
    RoundToSignificantFigures(0.000123456, 3)  # -> 0.000123
  '''

  # Require at least one significant figure.
  figures = max(1, int(figures))
  arr = numpy.asarray(value, dtype=float)
  # Compute the order of magnitude per element (zero maps to magnitude 1).
  magnitude = numpy.floor(numpy.log10(numpy.abs(numpy.where(arr == 0, 1.0, arr))))
  # Decimal places to keep = figures - 1 - order of magnitude.
  decimals = (figures - 1) - magnitude
  # numpy.round supports negative decimals for magnitudes >= figures.
  result = numpy.round(arr, decimals.astype(int))
  # Collapse 0-d arrays back to Python floats.
  if (result.ndim == 0):
    return float(result)
  # Return arrays unchanged.
  return result


def MovingAverage(values: float, window: int=3, mode: str="same") -> Any:
  r'''
  Compute the moving (rolling) average of a 1-D sequence.

  Parameters:
    values (sequence): Input sequence of numbers.
    window (int, Optional): Window size (at least 1, clipped to the length). Default is 3.
    mode (str, Optional): "same" returns the input length (edge-padded), "valid" returns only full windows. Default is "same".


  Returns:
    numpy.ndarray: Smoothed sequence.

  Examples:
    MovingAverage([1, 2, 3, 4, 5], window=2, mode="valid")  # -> [1.5, 2.5, 3.5, 4.5]
  '''

  # Validate the window size once.
  window = int(window)
  if (window < 1):
    raise ValueError("Window size must be at least 1.")
  # Convert the input once.
  arr = numpy.asarray(values, dtype=float)
  # A window of one (or larger than the data) degenerates to the mean-padded original.
  window = min(window, arr.size)
  if (window <= 1 or arr.size == 0):
    return arr.copy()
  # Build a uniform kernel and convolve.
  kernel = numpy.ones(window) / window
  if (mode == "valid"):
    return numpy.convolve(arr, kernel, mode="valid")
  # "same": pad edges by reflecting so output length matches input.
  pad = window // 2
  padded = numpy.pad(arr, pad, mode="edge")
  smoothed = numpy.convolve(padded, kernel, mode="same")
  # Align the convolution result with the input length.
  start = (smoothed.size - arr.size) // 2
  return smoothed[start:start + arr.size]


class TimerContext(object):
  r'''
  Context manager that measures wall-clock duration of its ``with`` block.

  The timer starts on entry and stops on exit; the elapsed seconds are stored
  on the ``elapsed`` attribute and the measurement is also returned as the
  ``with`` target.

  Parameters:
    label (str, Optional): Optional label used in the string representation. Default is "block".
    printOnExit (bool, Optional): Whether to print the elapsed time when the block exits. Default is False.

  Attributes:
    label (str): Label describing the measured block.
    elapsed (float): Seconds elapsed between entry and exit (0.0 while running).

  Examples:
    >>> with TimerContext("training") as timer:
    ...   pass
    >>> timer.elapsed >= 0.0
    True
  '''

  def __init__(self, label="block", printOnExit=False):
    r'''
    Initialize the timer context.

    Parameters:
      label (str, Optional): Label describing the measured block. Default is "block".
      printOnExit (bool, Optional): Whether to print the elapsed time on exit. Default is False.
    '''

    # Store user-facing options.
    self.label = label
    self.printOnExit = printOnExit
    # Initialize timing state.
    self.elapsed = 0.0
    self._start = None

  def __enter__(self):
    r'''
    Enter the timing block and start the clock.


    Returns:
      TimerContext: This timer instance (exposes ``elapsed`` after exit).
    '''

    import time as _time

    # Record the monotonic start time.
    self._start = _time.perf_counter()
    return self

  def __exit__(self, excType, excValue, traceback):
    r'''
    Exit the timing block, stop the clock, and optionally print the result.

    Parameters:
      excType (type): Exception class if one was raised inside the block, else None.
      excValue (BaseException): Exception instance if raised, else None.
      traceback (traceback): Traceback if raised, else None.


    Returns:
      bool: False so exceptions inside the block propagate unchanged.
    '''

    import time as _time

    # Compute the elapsed duration using the monotonic clock.
    self.elapsed = _time.perf_counter() - self._start
    # Optionally report the measurement.
    if (self.printOnExit):
      fprint(f"[{self.label}] elapsed: {self.elapsed:.4f}s")
    # Never swallow exceptions from the measured block.
    return False

  def __repr__(self):
    r'''
    Return a human-readable representation of the timer state.


    Returns:
      str: Description with the label and current elapsed value.
    '''

    # Show label and current elapsed seconds.
    return f"TimerContext(label={self.label!r}, elapsed={self.elapsed:.4f}s)"
def DownloadFile(url, outputPath, timeout=60, retries=3, backoffFactor=1.5, chunkSize=8192):
  r'''
  Download a file from a URL to a local path with retries and streaming.

  The download is streamed in chunks so large files do not fit in memory, and
  transient network failures are retried with exponential backoff before the
  function gives up. Partial files from failed attempts are removed.

  Parameters:
    url (str): URL of the file to download.
    outputPath (str or Path): Destination file path; parent directories are created.
    timeout (int, Optional): Per-request timeout in seconds. Default is 60.
    retries (int, Optional): Maximum number of attempts. Default is 3.
    backoffFactor (float, Optional): Multiplier for the exponential wait between retries. Default is 1.5.
    chunkSize (int, Optional): Streaming chunk size in bytes. Default is 8192.


  Returns:
    str: The path the file was written to.


  Raises:
    ValueError: If the URL scheme is not http/https or retries is negative.
    RuntimeError: If all attempts fail.

  Examples:
    DownloadFile("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv", "downloads/tips.csv")
  '''

  # Import the HTTP machinery lazily so importing Utils stays lightweight.
  import time
  import urllib.request
  from urllib.parse import urlparse

  # Validate the URL scheme before doing any network work.
  scheme = urlparse(str(url)).scheme.lower()
  if (scheme not in ("http", "https")):
    raise ValueError(f"Only http/https URLs are supported, got scheme {scheme!r}")
  if (int(retries) < 0):
    raise ValueError(f"retries must be >= 0, got {retries}")
  # Make sure the destination directory exists.
  outputPath = os.path.abspath(str(outputPath))
  os.makedirs(os.path.dirname(outputPath) or ".", exist_ok=True)
  # Attempt the download with exponential backoff between failures.
  lastError = None
  for attempt in range(int(retries) + 1):
    try:
      request = urllib.request.Request(str(url), headers={"User-Agent": "HMB-Helpers-Package"})
      with urllib.request.urlopen(request, timeout=timeout) as response, open(outputPath, "wb") as out:
        while (True):
          chunk = response.read(chunkSize)
          if (not chunk):
            break
          out.write(chunk)
      return outputPath
    except Exception as error:
      # Remember the failure and clean the partial file before retrying.
      lastError = error
      if (os.path.exists(outputPath)):
        os.remove(outputPath)
      if (attempt < int(retries)):
        time.sleep(backoffFactor * (2 ** attempt))
  raise RuntimeError(f"Download failed after {retries + 1} attempt(s): {url}") from lastError


def ReadExcelFile(filePath, sheetName=0, engine=None, **kwargs):
  r'''
  Read an Excel spreadsheet into a pandas DataFrame.

  A thin, validated wrapper around ``pandas.read_excel`` that checks the file
  exists and selects the reader engine automatically from the extension when
  none is given (openpyxl for .xlsx/.xlsm, xlrd for legacy .xls). All extra
  keyword arguments are forwarded to pandas unchanged.

  Parameters:
    filePath (str or Path): Path to the Excel file (.xlsx, .xlsm, or .xls).
    sheetName (str or int, Optional): Sheet name or zero-based index. Default is the first sheet.
    engine (str, Optional): Explicit reader engine; auto-detected from the extension when None.
    **kwargs: Extra keyword arguments forwarded to ``pandas.read_excel``.


  Returns:
    pandas.DataFrame: The spreadsheet contents.


  Raises:
    FileNotFoundError: If the file does not exist.
    ImportError: If the required reader engine is not installed.

  Examples:
    df = ReadExcelFile("results.xlsx", sheetName="Summary")
  '''

  # Import pandas lazily; it is an optional dependency of the package.
  import pandas as pd

  # Resolve and validate the path before engaging pandas.
  filePath = str(filePath)
  if (not os.path.isfile(filePath)):
    raise FileNotFoundError(f"Excel file not found: {filePath}")
  # Auto-select the reader engine from the extension when not specified.
  if (engine is None):
    lower = filePath.lower()
    if (lower.endswith((".xlsx", ".xlsm"))):
      engine = "openpyxl"
    elif (lower.endswith(".xls")):
      engine = "xlrd"
  # Let pandas raise its own error for unsupported engines, with a clearer hint.
  try:
    return pd.read_excel(filePath, sheet_name=sheetName, engine=engine, **kwargs)
  except ImportError as error:
    raise ImportError(
      f"Reading {filePath} needs the {engine!r} engine; install it (e.g. pip install openpyxl) and retry."
    ) from error


def GetEnvVariable(name, default=None, cast=None, required=False):
  r'''
  Read an environment variable with optional casting and required handling.

  Centralizes the environment-variable conventions documented in
  ``.env.example``: values are read once, optionally cast to ``int``, ``float``,
  ``bool`` or ``str`` (with case-insensitive true/false/1/0 parsing), and either
  a default is returned or an error is raised when the variable is unset.

  Parameters:
    name (str): Environment variable name.
    default (Any, Optional): Value returned when the variable is unset and not required. Default is None.
    cast (type or callable, Optional): Type to cast the raw string to; one of int, float, bool, str. Default is None (raw string).
    required (bool, Optional): When True, an unset variable raises instead of returning the default. Default is False.


  Returns:
    Any: The cast value, the default, or the raw string.


  Raises:
    ValueError: If the variable is required but unset, or the cast fails.

  Examples:
    GetEnvVariable("HMB_VERBOSITY", default=1, cast=int)
    GetEnvVariable("HMB_CACHE_DIR", required=True)
  '''

  # Read the raw string once.
  raw = os.environ.get(name)
  if (raw is None or raw == ""):
    # A required variable must exist; otherwise fall back to the default.
    if (required):
      raise ValueError(f"Required environment variable is not set: {name}")
    return default
  # No cast requested: return the raw string.
  if (cast is None):
    return raw
  # Boolean casting accepts the usual textual spellings.
  if (cast is bool):
    lowered = raw.strip().lower()
    if (lowered in ("1", "true", "yes", "on")):
      return True
    if (lowered in ("0", "false", "no", "off")):
      return False
    raise ValueError(f"Cannot cast {name}={raw!r} to bool")
  try:
    return cast(raw)
  except (TypeError, ValueError) as error:
    raise ValueError(f"Cannot cast {name}={raw!r} to {cast.__name__}: {error}") from error


# ---------------------------------------------------------------------------
# additions: general-purpose helpers that round out the existing
# utility surface. All imports stay local; nothing here adds a dependency.
# ---------------------------------------------------------------------------
def FindDuplicates(paths, hashAlgorithm="sha256", followLinks=True):
  r'''
  Content-hash duplicate file finder across a list of paths.

  Parameters:
    paths (list): Files and/or directories to scan (directories are walked).
    hashAlgorithm (str, optional): Any hashlib algorithm name. Default is
    ``"sha256"``.
    followLinks (bool, optional): Follow directory symlinks when walking.
    Default is ``True``.


  Returns:
    dict: ``{"groups": [[path, ...], ...]}`` — one list per set of
    duplicates, sorted by size (largest groups first).

  Examples:
    >>> import tempfile, os
    >>> from pathlib import Path
    >>> with tempfile.TemporaryDirectory as d:
    ...     _ = Path(d, "a.txt").write_text("same")
    ...     _ = Path(d, "b.txt").write_text("same")
    ...     result = FindDuplicates([d])
    ...     len(result["groups"])
    1
  '''
  import os
  from collections import defaultdict
  candidates = []
  for p in paths:
    if (os.path.isdir(p)):
      for root, dirs, files in os.walk(p, followlinks=followLinks):
        for f in files:
          candidates.append(os.path.join(root, f))
    elif (os.path.isfile(p)):
      candidates.append(p)
  byHash = defaultdict(list)
  for path in candidates:
    try:
      digest = GetFileHash(path, algorithm=hashAlgorithm)
    except OSError:
      continue
    if (digest):
      byHash[digest].append(path)
  groups = sorted((sorted(g) for g in byHash.values() if (len(g) > 1)), key=len, reverse=True)
  return {"groups": groups}


def Retry(attempts=3, backoff=0.5, exceptions=(Exception,)):
  r'''
  Decorator: retry a callable with exponential backoff.

  Parameters:
    attempts (int, optional): Total attempts (including the first).
    Default is 3.
    backoff (float, optional): Base delay in seconds; the delay of attempt n is backoff * 2^(n-1). Default is 0.5.
    exceptions (tuple, optional): Exception types that trigger a retry. Default is (Exception,).


  Returns:
    callable: The wrapped function. It raises the last exception when all
    attempts are exhausted, and returns the callable's result otherwise.

  Examples:
    >>> calls = {"n": 0}
    >>> @Retry(attempts=3, backoff=0.01)
    ... def flaky:
    ...     calls["n"] += 1
    ...     if (calls["n"] < 3):
    ...         raise IOError("boom")
    ...     return "ok"
    >>> flaky
    'ok'
  '''
  import time
  from functools import wraps

  def decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
      lastError = None
      for attempt in range(1, attempts + 1):
        try:
          return func(*args, **kwargs)
        except exceptions as e:
          lastError = e
          if (attempt == attempts):
            break
          time.sleep(backoff * (2 ** (attempt - 1)))
      raise lastError
    return wrapper
  return decorator


def TimeIt(label=None):
  r'''
  Decorator and context manager that logs elapsed time via fprint.

  Parameters:
    label (str, optional): Label for the log line. Defaults to the wrapped
    function's name (decorator) or ``"block"`` (context manager).


  Returns:
    callable: As a decorator it returns the wrapped function unchanged in
    behavior; as a context manager it yields a timer object with ``.elapsed``.

  Examples:
    >>> import time
    >>> with TimeIt("demo") as t:  # doctest: +ELLIPSIS
    ...     time.sleep(0.01)
    [TimeIt] demo: ...
    >>> t.elapsed > 0
    True
    >>> @TimeIt("double")
    ... def twice(x):
    ...     return x * 2
    >>> twice(21)  # doctest: +ELLIPSIS
    [TimeIt] double: ...
    42
  '''
  import time
  from functools import wraps

  class _Timer:
    def __init__(self, name):
      self.name = name
      self.elapsed = None

    def __enter__(self):
      self._start = time.perf_counter()
      return self

    def __exit__(self, excType, excVal, excTb):
      self.elapsed = time.perf_counter() - self._start
      fprint(f"[TimeIt] {self.name}: {self.elapsed:.4f}s")
      return False

  class _Factory:
    # Returned by TimeIt(...): works as a context manager directly and as a
    # decorator factory when called with a function.
    def __init__(self, name):
      self.name = name

    def __enter__(self):
      self._timer = _Timer(self.name)
      return self._timer.__enter__()

    def __exit__(self, excType, excVal, excTb):
      return self._timer.__exit__(excType, excVal, excTb)

    def __call__(self, target):
      # Decorator path: @TimeIt("label") over a function.
      name = self.name

      @wraps(target)
      def wrapper(*fArgs, **fKwargs):
        with _Timer(name):
          return target(*fArgs, **fKwargs)
      return wrapper

  return _Factory(label or "block")


def WriteYamlFile(path, data, atomic=True):
  r'''
  Symmetric YAML writer for ``ReadYamlFile`` (atomic by default).

  Parameters:
    path (str): Destination file path.
    data (dict): YAML-serializable object.
    atomic (bool, optional): Write through a temp file + os.replace so
    readers never see partial content. Default is ``True``.


  Returns:
    str: The path written (echoes ``path``).


  Raises:
    TypeError: If ``data`` is not YAML-serializable.

  Examples:
    >>> import tempfile, os
    >>> with tempfile.TemporaryDirectory as d:
    ...     p = os.path.join(d, "x.yaml")
    ...     _ = WriteYamlFile(p, {"a": 1})
    ...     LoadYaml(p)
    {'a': 1}
  '''
  import yaml
  if (atomic):
    import tempfile
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".yaml-", suffix=".tmp")
    try:
      with os.fdopen(fd, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
      os.replace(tmp, path)
    finally:
      if (os.path.exists(tmp)):
        os.unlink(tmp)
  else:
    with open(path, "w", encoding="utf-8") as handle:
      yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
  return path


def Flatten(iterable, depth=None):
  r'''
  Deep-flatten a nested iterable with optional depth control.

  Parameters:
    iterable (iterable): The nested structure (tuples/lists/sets/generators).
    depth (int, optional): Flatten at most this many levels; ``None`` means
    flatten fully. Default is ``None``.


  Returns:
    list: The flattened values in iteration order.

  Examples:
    >>> Flatten([1, [2, [3, [4]]]])
    [1, 2, 3, 4]
    >>> Flatten([1, [2, [3]]], depth=1)
    [1, 2, [3]]
  '''
  result = []

  def walk(item, currentDepth):
    if ((depth is not None and currentDepth > depth) or not hasattr(item, "__iter__") or isinstance(item, (str, bytes))):
      result.append(item)
      return
    for child in item:
      walk(child, currentDepth + 1)
  walk(iterable, 0)
  return result


def NormalizeUnicode(text, form="NFKC"):
  r'''
  Normalize a string to a canonical Unicode form.

  Wraps ``unicodedata.normalize`` so that visually identical strings from
  different sources (full-width vs half-width characters, composed vs
  decomposed accents, ligatures) compare equal and hash consistently.
  Useful for preprocessing text before deduplication or matching; Arabic
  text pipelines benefit from removing presentation forms via NFKC.

  Parameters:
    text (str): The string to normalize.
    form (str, optional): One of "NFC", "NFD", "NFKC", "NFKD". Default is "NFKC".

  Returns:
    str: The normalized string.

  Examples:
    >>> NormalizeUnicode("\uff41\uff42\uff43")
    'abc'
    >>> NormalizeUnicode("cafe\u0301", form="NFC") == "caf\u00e9"
    True
  '''
  # Validate the requested normalization form.
  import unicodedata
  if (form not in ("NFC", "NFD", "NFKC", "NFKD")):
    raise ValueError(f"NormalizeUnicode form {form!r} is not supported.")
  # Return the normalized text.
  return unicodedata.normalize(form, str(text))


def FormatTimeDelta(seconds, precision=2):
  r'''
  Format a duration into a compact human-readable string.

  Renders seconds as a combination of days, hours, minutes, and seconds,
  keeping only the units that carry a non-zero value (plus the smallest
  unit when the whole duration is below it). Long experiment runs can be
  logged with this instead of raw float seconds.

  Parameters:
    seconds (float or int): Duration in seconds. Negative values are treated as zero.
    precision (int, optional): Decimal places for the seconds component. Default is 2.

  Returns:
    str: The formatted duration, e.g. "1h 2m 5.5s" or "1m 30.0s".

  Examples:
    >>> FormatTimeDelta(3725.5)
    '0d 01:02:05.50'
    >>> FormatTimeDelta(90)
    '1m 30.00s'
    >>> FormatTimeDelta(45.123)
    '45.12s'
    >>> FormatTimeDelta(90000)
    '1d 01:00:00.00'
  '''
  # Clamp negative durations to zero.
  seconds = max(float(seconds), 0.0)
  # Split into the whole-second part and the fractional remainder.
  wholeSeconds = int(seconds)
  fraction = seconds - wholeSeconds
  # Decompose the whole seconds into days, hours, minutes, and seconds.
  days, remainder = divmod(wholeSeconds, 86400)
  hours, remainder = divmod(remainder, 3600)
  minutes, secs = divmod(remainder, 60)
  # Attach the fractional remainder to the seconds component.
  secsWithFraction = secs + fraction
  # Build the "Xd hh:mm:ss" clock form when the duration reaches an hour.
  if (days or hours):
    return (f"{days}d {hours:02d}:{minutes:02d}:{secsWithFraction:0{precision + 3}.{precision}f}"
            .replace("d 00:", "d "))
  # Build the short "Xm Y.YYs" form for sub-hour durations.
  if (minutes):
    return f"{minutes}m {secsWithFraction:.{precision}f}s"
  # Plain seconds for very short durations.
  return f"{seconds:.{precision}f}s"


def GetGitInfo(repositoryPath="."):
  r'''
  Collect the git revision state of a working tree.

  Reads the currently checked-out branch, the short commit hash, whether
  the tree is dirty, and the latest tag using the git CLI. Recording this
  information alongside experiment outputs makes results reproducible and
  traceable to an exact source state.

  Parameters:
    repositoryPath (str, optional): Path to the repository working tree. Default is the current directory.

  Returns:
    dict: A dictionary with keys "branch", "commit", "dirty", "tag", and "gitVersion".
    Values are None when git is unavailable or the path is not a repository, except
    "dirty" which is then False and "gitVersion" which is an empty string.

  Examples:
    >>> info = GetGitInfo(".")  # doctest: +SKIP
    >>> sorted(info.keys) == ["branch", "commit", "dirty", "gitVersion", "tag"]
    True
  '''
  import subprocess
  # Helper that runs one git query and returns stripped output or None.
  def runGit(*args):
    r'''Run one git query and return its stripped stdout, or None on failure.'''
    try:
      result = subprocess.run(
        ["git", *args],
        cwd=str(repositoryPath),
        capture_output=True, text=True, timeout=10,
      )
      return result.stdout.strip() if (result.returncode == 0) else None
    except Exception:
      return None
  # Collect the branch name ("HEAD" when detached).
  branch = runGit("rev-parse", "--abbrev-ref", "HEAD")
  # Collect the short commit hash.
  commit = runGit("rev-parse", "--short", "HEAD")
  # Detect uncommitted changes in the working tree.
  status = runGit("status", "--porcelain")
  dirty = bool(status) if (status is not None) else False
  # Collect the most recent reachable tag, if any.
  tag = runGit("describe", "--tags", "--abbrev=0")
  # Collect the git version string for the report.
  gitVersion = runGit("--version") or ""
  return {
    "branch"    : branch,
    "commit"    : commit,
    "dirty"     : dirty,
    "tag"       : tag,
    "gitVersion": gitVersion,
  }


def GetEnvironmentReport():
  r'''
  Summarize the Python runtime environment for reproducibility logs.

  Combines interpreter metadata (version, executable, platform), CPU core
  count, memory totals, selected key library versions, and the HMB package
  version itself into one plain dictionary. The report is JSON-serializable
  so it can be attached to experiment records or logged at run start.

  Parameters:
    None

  Returns:
    dict: Keys include "pythonVersion", "pythonExecutable", "platform",
    "machine", "cpuCount", "totalMemoryGB", "hmbVersion", and a
    "libraries" sub-dictionary with the versions of the libraries that are
    importable in the current interpreter.

  Examples:
    >>> report = GetEnvironmentReport
    >>> "pythonVersion" in report and "libraries" in report
    True
  '''
  import platform
  import sys
  # Import the package version from the single source of truth.
  from HMB.version import __version__ as HmbVersion
  # Probe the libraries whose versions are most often needed in reports.
  probed = ["numpy", "pandas", "scipy", "matplotlib", "cv2", "PIL", "sklearn", "torch", "tensorflow"]
  libraries = {}
  for moduleName in probed:
    try:
      module = __import__(moduleName)
      version = getattr(module, "__version__", None)
      libraries[moduleName] = str(version) if (version is not None) else "present"
    except Exception:
      libraries[moduleName] = "absent"
  # Read total memory without requiring psutil.
  try:
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
      for line in handle:
        if (line.startswith("MemTotal:")):
          totalMemoryGB = round(float(line.split()[1]) / (1024 ** 2), 2)
          break
      else:
        totalMemoryGB = None
  except Exception:
    totalMemoryGB = None
  return {
    "pythonVersion"   : platform.python_version(),
    "pythonExecutable": sys.executable,
    "platform"       : platform.platform(),
    "machine"        : platform.machine(),
    "cpuCount"       : os.cpu_count(),
    "totalMemoryGB"  : totalMemoryGB,
    "hmbVersion"     : HmbVersion,
    "libraries"      : libraries,
  }


# ======================================================================================================================
# Content-Addressed Cache & Experiment Run-Directory Atoms.
# A small disk cache keyed by content digests (arrays, canonical-JSON keys)
# with atomic pid-unique writes and corrupt-entry-as-miss semantics, plus the
# LATEST pointer convention and the run-root path resolver used by long-lived
# experiment directories.
# ======================================================================================================================


def ComputeArrayDigest(array, chunkRows=4096):
  r'''
  Compute a stable content digest of an array without copying it in full.

  The digest covers the array's shape, dtype, and raw bytes, hashed with
  BLAKE2b over bounded row blocks so multi-gigabyte matrices never duplicate
  in memory. Two arrays digest identically only when their shapes, dtypes,
  and contents agree, which makes the digest the natural cache key for any
  derived artifact (importance vectors, embeddings, splits).

  Parameters:
    array (numpy.ndarray): The array to digest (coerced to a contiguous
      layout).
    chunkRows (int, optional): Rows hashed per block, bounding peak memory.
      Default is 4096.

  Returns:
    str: 32-character hexadecimal digest of the array content.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.Utils import ComputeArrayDigest

    # Content-addressed cache keys for two matrices.
    a = np.zeros((1000, 10), dtype=np.float32)
    b = np.zeros((1000, 10), dtype=np.float32)
    c = np.ones((1000, 10), dtype=np.float32)
    print(ComputeArrayDigest(a) == ComputeArrayDigest(b))  # True: equal content.
    print(ComputeArrayDigest(a) == ComputeArrayDigest(c))  # False: content differs.
  '''

  # Import the hashing module.
  import hashlib
  # Alias the module-level numpy import for the digest path.
  np = numpy
  # Force a contiguous layout so memory views are valid.
  arr = np.ascontiguousarray(array)
  # Initialise the hash state.
  digest = hashlib.blake2b(digest_size=16)
  # Mix the shape into the digest.
  digest.update(str(arr.shape).encode("utf-8"))
  # Mix the dtype into the digest.
  digest.update(str(arr.dtype).encode("utf-8"))
  # Iterate over row blocks to bound memory usage.
  for start in range(0, arr.shape[0], chunkRows):
    # Slice the current block.
    block = arr[start:start + chunkRows]
    # Feed the block bytes into the hash state.
    digest.update(memoryview(block))
  # Return the hexadecimal digest.
  return digest.hexdigest()


def BuildCacheKey(keyParts):
  r'''
  Build a deterministic content-addressed cache key from arbitrary key parts.

  The parts are serialized canonically (sorted keys, compact separators,
  string fallback for exotic values) and hashed with BLAKE2b, so the same
  logical inputs always produce the same key regardless of dictionary
  insertion order.

  Parameters:
    keyParts (dict): The components of the cache key (any JSON-serializable
      values; unknown types fall back to str).

  Returns:
    str: 32-character hexadecimal cache key.

  Examples
  --------
  .. code-block:: python

    from HMB.Utils import BuildCacheKey

    # Insertion order must not change the key.
    k1 = BuildCacheKey({"Model": "LGBM", "Seed": 42, "Dataset": "A"})
    k2 = BuildCacheKey({"Dataset": "A", "Model": "LGBM", "Seed": 42})
    print(k1 == k2)  # True.
  '''

  # Import the hashing module.
  import hashlib
  # Serialise the key parts canonically.
  payload = json.dumps(keyParts, sort_keys=True, separators=(",", ":"), default=str)
  # Hash the canonical payload.
  return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def SaveCachedArray(cacheDir, cacheKey, array, metadata=None, prefix="CachedArray"):
  r'''
  Atomically persist an array and its metadata under a content-addressed cache key.

  The array and its metadata are written to process-unique temporary paths
  and promoted atomically (os.replace), so a concurrent reader never observes
  a half-written entry and two racing writers never corrupt each other.

  Parameters:
    cacheDir (str): Cache directory (created when absent).
    cacheKey (str): Content-addressed key (see :func:`BuildCacheKey`).
    array (numpy.ndarray): The array to persist.
    metadata (dict, optional): JSON-serializable sidecar metadata (for
      example library versions). Default is None.
    prefix (str, optional): File-name prefix of the cache entries.
      Default is "CachedArray".

  Returns:
    tuple: (arrayPath, metadataPath) of the persisted entries.
  '''

  # Alias the module-level numpy import for the save path.
  np = numpy
  # Create the cache directory if needed.
  os.makedirs(cacheDir, exist_ok=True)
  # Build the array path.
  arrayPath = os.path.join(cacheDir, f"{prefix}_{cacheKey}.npy")
  # Build the metadata path.
  metaPath = os.path.join(cacheDir, f"{prefix}_{cacheKey}.json")
  # Build a process-unique temporary array path.
  tempArrayPath = f"{arrayPath}.{os.getpid()}.tmp"
  # Write the array to the temporary path.
  with open(tempArrayPath, "wb") as handle:
    # Serialise the array without pickling.
    np.save(handle, np.asarray(array), allow_pickle=False)
  # Atomically promote the temporary array.
  os.replace(tempArrayPath, arrayPath)
  # Build a process-unique temporary metadata path.
  tempMetaPath = f"{metaPath}.{os.getpid()}.tmp"
  # Write the metadata to the temporary path.
  with open(tempMetaPath, "w", encoding="utf-8") as handle:
    # Serialise the metadata with indentation.
    json.dump((metadata or {}), handle, indent=2, default=str)
  # Atomically promote the temporary metadata.
  os.replace(tempMetaPath, metaPath)
  # Return the persisted entry paths.
  return (arrayPath, metaPath)


def LoadCachedArray(cacheDir, cacheKey, prefix="CachedArray"):
  r'''
  Load a cached array and its metadata, or (None, None) on a miss.

  A missing entry, a corrupt array file, or a metadata read failure are all
  treated as cache misses, so a damaged cache directory degrades to a
  recomputation instead of an exception.

  Parameters:
    cacheDir (str): Cache directory.
    cacheKey (str): Content-addressed key (see :func:`BuildCacheKey`).
    prefix (str, optional): File-name prefix used at save time.
      Default is "CachedArray".

  Returns:
    tuple: (array, metadata) of the cached entry, or (None, None) on a miss.
  '''

  # Alias the module-level numpy import for the load path.
  np = numpy
  # Build the array path.
  arrayPath = os.path.join(cacheDir, f"{prefix}_{cacheKey}.npy")
  # Build the metadata path.
  metaPath = os.path.join(cacheDir, f"{prefix}_{cacheKey}.json")
  # Report a miss when either file is absent.
  if (not (os.path.isfile(arrayPath) and os.path.isfile(metaPath))):
    # Signal a cache miss.
    return (None, None)
  # Attempt to read the cached array.
  try:
    # Load the cached array.
    array = np.load(arrayPath, allow_pickle=False)
  except Exception:
    # Treat a corrupt entry as a miss.
    return (None, None)
  # Attempt to read the cached metadata.
  try:
    # Read the metadata file.
    with open(metaPath, "r", encoding="utf-8") as handle:
      # Parse the metadata.
      metadata = json.load(handle)
  except Exception:
    # Treat a corrupt entry as a miss.
    return (None, None)
  # Return the cached entry.
  return (array, metadata)


def WriteLatestPointer(resultsDir, tag):
  r'''
  Write a LATEST pointer file marking the most recent completed experiment.

  The pointer is a single text file whose content is the newest experiment
  tag, written only AFTER the experiment directory has been fully populated:
  writing it before the run completes leaves LATEST pointing at a crashed,
  empty directory when a job hits the wall-clock limit. Readers resolve the
  newest experiment with a single file read instead of a directory scan.

  Parameters:
    resultsDir (str): The experiment results root.
    tag (str): The tag of the fully populated experiment directory.

  Examples
  --------
  .. code-block:: python

    from HMB.Utils import WriteLatestPointer, ReadLatestPointer
    import os, tempfile

    # Mark a completed run as the latest.
    root = tempfile.mkdtemp
    os.makedirs(os.path.join(root, "Exp-001"), exist_ok=True)
    WriteLatestPointer(root, "Exp-001")
    print(ReadLatestPointer(root))  # "Exp-001".
  '''

  # Build the pointer path.
  pointerPath = os.path.join(resultsDir, "LATEST")
  # Write the tag as the sole content.
  with open(pointerPath, "w", encoding="utf-8") as handle:
    # Write the tag with a trailing newline.
    handle.write(tag + "\n")


def ReadLatestPointer(resultsDir):
  r'''
  Read the LATEST pointer file of an experiment results root.

  Parameters:
    resultsDir (str): The experiment results root.

  Returns:
    str or None: The tag of the most recent completed experiment, or None
    when no pointer exists.
  '''

  # Build the pointer path.
  pointerPath = os.path.join(resultsDir, "LATEST")
  # Report the absence of any pointer.
  if (not (os.path.isfile(pointerPath))):
    # Signal the absence.
    return None
  # Read and strip the pointer content.
  with open(pointerPath, "r", encoding="utf-8") as handle:
    # Return the stripped tag.
    return handle.read().strip()


def ResolvePath(pathValue, rootPath=None):
  r'''
  Resolve a configured path against a project root.

  Absolute paths are returned unchanged; relative paths are joined to the
  given root (or the current working directory when no root is supplied), so
  configuration files can use portable relative paths while callers keep
  absolute semantics.

  Parameters:
    pathValue (str): The configured path (absolute or relative).
    rootPath (str, optional): The root to resolve against. When None the
      current working directory is used. Default is None.

  Returns:
    str: The resolved absolute path.

  Examples
  --------
  .. code-block:: python

    from HMB.Utils import ResolvePath

    # Relative paths anchor to the supplied root; absolute paths pass through.
    print(ResolvePath("results/run1", rootPath="/home/user/project"))
    print(ResolvePath("/etc/hostname", rootPath="/home/user/project"))
  '''

  # Return absolute paths unchanged.
  if (os.path.isabs(pathValue)):
    # Pass the absolute path through.
    return pathValue
  # Resolve the fallback root.
  root = rootPath if (rootPath is not None) else os.getcwd()
  # Join relative paths with the root.
  return os.path.join(root, pathValue)


def FindLatestDirWith(resultsRoot, prefix, requiredFile):
  r'''
  Return the newest experiment directory (by name order) that holds a required artifact.

  Directories are scanned in reverse lexical order (timestamped tags sort
  chronologically), skipping entries that do not match the prefix or do not
  contain the required file, so crashed or partial runs are passed over in
  favour of the newest complete experiment.

  Parameters:
    resultsRoot (str): The experiment results root.
    prefix (str): The experiment directory name prefix.
    requiredFile (str): The file name that a complete experiment must hold.

  Returns:
    str or None: The path of the newest complete experiment directory, or
    None when the root is absent or nothing matches.

  Examples
  --------
  .. code-block:: python

    from HMB.Utils import FindLatestDirWith
    import os, tempfile

    # Find the newest run that finished writing its summary.
    root = tempfile.mkdtemp
    for tag in ["Exp-001", "Exp-002"]:
    # Exp-001 is complete; Exp-002 crashed before its summary.
      os.makedirs(os.path.join(root, tag), exist_ok=True)
    open(os.path.join(root, "Exp-001", "summary.json"), "w").write("{}")
    print(FindLatestDirWith(root, "Exp-", "summary.json"))  # Exp-001.
  '''

  # Guard against a missing results root.
  if (not (os.path.isdir(resultsRoot))):
    # Report the absence.
    return None
  # Iterate over the entries sorted from newest to oldest.
  for entry in sorted(os.listdir(resultsRoot), reverse=True):
    # Build the entry path.
    entryPath = os.path.join(resultsRoot, entry)
    # Skip files and non-matching directories.
    if (not (os.path.isdir(entryPath) and entry.startswith(prefix))):
      # Continue to the next entry.
      continue
    # Check for the required artifact.
    if (os.path.isfile(os.path.join(entryPath, requiredFile))):
      # Return the matching directory.
      return entryPath
  # Report that nothing matched.
  return None


def ComputeEffectiveNumberOfSamples(classCounts, beta=0.9999):
  r'''
  Compute the effective number of samples per class of Cui et al. (2019).

  The effective number grows sub-linearly with the raw class count:
  (1 - beta^n) / (1 - beta). As more samples arrive, the marginal benefit of
  an additional sample shrinks, which is why the inverse effective number -
  not the inverse raw count - is the right class-balanced weight for losses
  and for gradient-boosting sample weights. This is the single canonical
  implementation; the class-balanced losses, the class-weight calculator,
  and the class-balanced LightGBM learner all delegate here.

  Parameters:
    classCounts (array-like): Per-class sample counts of shape [classes].
    beta (float, optional): Effective-number hyper-parameter in [0, 1).
      Default is 0.9999.

  Returns:
    numpy.ndarray: Effective sample count per class of shape [classes].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.Utils import ComputeEffectiveNumberOfSamples

    # The effective number of a huge class saturates far below its raw count.
    effective = ComputeEffectiveNumberOfSamples(np.array([100000.0, 10.0]))
    print(effective)  # ~[9999.5, 9.99]: the raw 10000:1 imbalance is compressed.
  '''

  # Coerce the class counts to a float64 array.
  countsArray = numpy.asarray(classCounts, dtype=numpy.float64)
  # Guard the beta range (the formula degenerates at beta == 1).
  if ((beta <= 0.0) or (beta >= 1.0)):
    # Refuse the degenerate hyper-parameter.
    raise ValueError(f"beta must lie in (0, 1); received {beta}.")
  # Compute the effective number per class.
  effective = (1.0 - numpy.power(beta, countsArray)) / (1.0 - beta)
  # Return the effective counts.
  return effective


def ToFeatureMatrix(X):
  r'''
  Coerce an input feature matrix to a nameless, contiguous float32 array.

  Pandas frames lose their column labels (the underlying values are
  extracted), lists and arrays become C-contiguous float32 matrices, and the
  dtype is normalized so downstream learners and explainers always receive
  the same layout. This is the single canonical matrix coercion; the
  training pipeline, the LightGBM learner, and the SHAP importance utilities
  all delegate here instead of re-deriving it.

  Parameters:
    X (array-like or pandas.DataFrame): The input matrix of shape
      [samples, features].

  Returns:
    numpy.ndarray: A contiguous float32 matrix of the same shape.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    import pandas as pd
    from HMB.Utils import ToFeatureMatrix

    # A labeled frame and a plain list coerce to the same layout.
    frame = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
    print(ToFeatureMatrix(frame).dtype)    # float32.
    print(ToFeatureMatrix([[1, 2], [3, 4]]).dtype)  # float32.
  '''

  # Drop pandas column labels by extracting the underlying values.
  if (hasattr(X, "to_numpy")):
    # Convert the frame to its value matrix.
    X = X.to_numpy()
  # Cast to a contiguous float32 matrix.
  return numpy.ascontiguousarray(X, dtype=numpy.float32)
