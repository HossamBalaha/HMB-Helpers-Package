r'''
Helper module of the HMB Helpers Package covering serialization helper.

'''

import csv  # CSV library for reading and writing CSV files.
import json  # JSON library for reading and writing JSON files.
import numpy  # NumPy library for numerical operations.
# Import the required libraries.
import os  # Standard library for file and directory operations.
import pickle  # Pickle library for object serialization.
import yaml  # PyYAML library for YAML file parsing.
from pathlib import Path  # Path support for file parameters.
from typing import Any, Iterable, Optional, Union  # Type hints for annotations.


class NumpyEncoder(json.JSONEncoder):
  r'''
  Custom JSON encoder for NumPy data types.
  This encoder extends the default JSONEncoder to handle NumPy arrays and scalars.
  It converts NumPy arrays to lists and NumPy scalars to native Python types (int or float) for JSON serialization.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import NumpyEncoder

    # Custom JSON encoder for NumPy data types.
    instance = NumpyEncoder()

    result = instance.default(obj=None)
    print(result)

  '''

  # Define the default serialization method.
  def default(self, obj):
    r'''
    Override the default method to handle NumPy data types.

    Parameters:
      obj (Any): The object to serialize.


    Returns:
      Any: A JSON-serializable representation of the object, or the result of the superclass's default method for unsupported types.

    Examples
    --------
    .. code-block:: python

      from HMB.SerializationHelper import NumpyEncoder

      # Override the default method to handle NumPy data types.
      instance = NumpyEncoder()

      result = instance.default(obj=None)
      print(result)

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


def ComputeSha256Hash(filePath, chunkSize=1 << 20):
  r'''
  Compute the SHA-256 hex digest of a file in streaming chunks.

  Thin alias of :func:`GetFileHash` restricted to the SHA-256 algorithm.
  Both functions share the same streaming implementation; this one is the
  fixed-algorithm shortcut counterpart of the generalized hasher.

  Parameters:
    filePath (str | Path): File to hash.
    chunkSize (int): Read chunk size in bytes. Default: 1 MiB.

  Returns:
    str: The lowercase hex digest of the file.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ComputeSha256Hash

    # Compute the SHA-256 hex digest of a file in streaming chunks.
    result = ComputeSha256Hash(filePath="path/to/input")
    print(result)

  '''

  # Delegate to the generalized file hasher with the SHA-256 algorithm pinned.
  return GetFileHash(filePath, algorithm="sha256", chunkSize=chunkSize)


def VerifyFileArtifact(filePath, minBytes=1, expectedSha256=None):
  r'''
  Verify that a file exists, is non-empty, and (optionally) matches a SHA-256 digest.

  Parameters:
    filePath (str | Path): File to verify.
    minBytes (int): Minimum acceptable size in bytes. Default: 1.
    expectedSha256 (str | None): Expected hex digest; when None the hash check is skipped.

  Returns:
    dict: Record with ``Ok`` (bool) and ``Reason`` (str).

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import VerifyFileArtifact

    # Verify that a file exists, is non-empty, and (optionally) matches a SHA-256 digest.
    result = VerifyFileArtifact(filePath="path/to/input")
    print(result)

  '''

  # Resolve the file path object.
  pathObject = Path(filePath)
  # Refuse a missing file.
  if (not pathObject.exists()):
    # Report the missing artifact.
    return {"Ok": False, "Reason": "missing: " + str(pathObject)}
  # Accept directories without a size or hash check.
  if (pathObject.is_dir()):
    # Report the accepted directory.
    return {"Ok": True, "Reason": "directory ok: " + str(pathObject)}
  # Resolve the file size.
  sizeBytes = pathObject.stat().st_size
  # Refuse an undersized file.
  if (sizeBytes < minBytes):
    # Report the undersized artifact.
    return {"Ok": False, "Reason": str(pathObject) + " is " + str(sizeBytes) + " bytes (< " + str(minBytes) + ")"}
  # Compare the digest when one was requested.
  if (expectedSha256 is not None):
    # Compute the actual digest.
    actualSha256 = ComputeSha256Hash(pathObject)
    # Refuse a digest mismatch.
    if (actualSha256 != expectedSha256):
      # Report the mismatch.
      return {"Ok": False, "Reason": str(pathObject) + " sha256 mismatch (" + actualSha256[:12] + "...)"}
  # Report the verified artifact.
  return {"Ok": True, "Reason": "ok (" + format(sizeBytes, ",") + " bytes)"}


def WritePickleFile(filePath: str, data: Any) -> None:
  r'''
  Write data to a pickle file.

  Parameters:
    filePath (str): Path to the pickle file.
    data (Any): Data to be written to the file.


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SerializationHelper import WritePickleFile

    # Write data to a pickle file.
    WritePickleFile(
      filePath="path/to/input",
      data=np.zeros((4, 4)),
    )

  '''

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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ReadPickleFile

    # Read data from a pickle file.
    result = ReadPickleFile(filePath="path/to/input")
    print(result)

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


  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import WriteTextFile

    # Write text to a file.
    WriteTextFile(
      filePath="path/to/input",
      text="A short example text.",
    )

  '''

  # Open the file in write mode with explicit UTF-8 encoding so non-ASCII.
  # text round-trips consistently across platforms.
  with open(filePath, "w", encoding="utf-8") as f:
    # Write the text to the file.
    f.write(text)


def ReadTextFile(filePath: str) -> Any:
  r'''
  Read text from a file.

  Parameters:
    filePath (str): Path to the text file.


  Returns:
    str: The text read from the file.


  Raises:
    AssertionError: If the specified file does not exist.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ReadTextFile

    # Read text from a file.
    result = ReadTextFile(filePath="path/to/input")
    print(result)

  '''

  # Check if the file exists.
  assert os.path.exists(filePath), f"File not found: {filePath}"

  # Open the file in read mode with explicit UTF-8 encoding so non-ASCII.
  # text written by WriteTextFile round-trips consistently.
  with open(filePath, "r", encoding="utf-8") as f:
    # Read the text from the file.
    text = f.read()
  # Return the read text.
  return text


def DumpJsonFile(filePath: str, data: Any, indent: int = 2, ensureAscii: bool = False) -> None:
  r'''
  Dump data to a JSON file.

  Parameters:
    filePath (str): Path to the JSON file.
    data (object): Data to be dumped to the JSON file.
    indent (int, Optional): Number of spaces for indentation in the JSON file. Default is 2.
    ensureAscii (bool, Optional): If True, all non-ASCII characters in the output are escaped. Default is False.


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SerializationHelper import DumpJsonFile

    # Dump data to a JSON file.
    DumpJsonFile(
      filePath="path/to/input",
      data=np.zeros((4, 4)),
    )

  '''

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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ReadJsonFile

    # Read data from a JSON file.
    result = ReadJsonFile(filePath="path/to/input")
    print(result)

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


def LoadYaml(yamlPath: str) -> Any:
  r'''
  Load data from a YAML file.

  Parameters:
    yamlPath (str): Path to the YAML file.


  Returns:
    object: The data loaded from the YAML file as a Python object.


  Raises:
    AssertionError: If the specified file does not exist.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import LoadYaml

    # Load data from a YAML file.
    result = LoadYaml(yamlPath="path/to/input")
    print(result)

  '''

  # Check if the file exists.
  assert os.path.exists(yamlPath), f"File not found: {yamlPath}"

  # Open the YAML file in read mode with explicit UTF-8 encoding and load.
  # its contents with safe_load, which avoids arbitrary object construction.
  # from untrusted YAML files.
  with open(yamlPath, "r", encoding="utf-8") as yamlFile:
    yamlData = yaml.safe_load(yamlFile)
  return yamlData


def SaveYaml(yamlPath: str, yamlData: Any, safe: bool = True) -> None:
  r'''
  Save data to a YAML file.

  Parameters:
    yamlPath (str): Path to the YAML file.
    yamlData (object): Data to be saved to the YAML file.


  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import SaveYaml

    # Save data to a YAML file.
    SaveYaml(
      yamlPath="path/to/input",
      yamlData=None,
    )

  '''

  # Open the YAML file once in write mode with explicit UTF-8 encoding and.
  # dump the data with the requested dumper. The previous implementation.
  # opened the file a second time inside the `not safe` branch, truncating.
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
        # Re-raise as ValueError to satisfy tests expecting error on anchors/non-serializable.
        raise ValueError(f"Failed to serialize YAML data: {e}")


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

  Examples
  --------
  .. code-block:: python

    import os
    import tempfile
    from HMB.SerializationHelper import LoadYaml, WriteYamlFile

    with tempfile.TemporaryDirectory() as d:
      p = os.path.join(d, "x.yaml")
      _ = WriteYamlFile(p, {"a": 1})
      print(LoadYaml(p))  # {'a': 1}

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

    from HMB.SerializationHelper import ReadProjectConfig

    config = ReadProjectConfig("config.yaml")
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
    with open(configFilePath, "r", encoding="utf-8") as file:
      # Parse the YAML file and load its contents into a dictionary.
      config = yaml.safe_load(file)
  # If the file is a JSON file, parse it using the json library.
  elif (extension == "json"):
    # Open the JSON configuration file in read mode.
    with open(configFilePath, "r", encoding="utf-8") as file:
      # Parse the JSON file and load its contents into a dictionary.
      text = file.read().strip()
      if (text == ""):
        raise ValueError("Configuration file is empty.")
      config = json.loads(text)
  # Validate empty content.
  if (config is None):
    raise ValueError("Configuration file is empty or invalid.")
  # Return the parsed configuration dictionary.
  return config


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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ReadExcelFile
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


def ReadFileWithFallbackEncodings(filePath: str, encodings: Optional[Iterable] = None) -> Any:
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ReadFileWithFallbackEncodings

    # Read a text file trying several encodings in order until one decodes cleanly.
    result = ReadFileWithFallbackEncodings(filePath="path/to/input")
    print(result)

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


def AtomicWriteText(filePath: str, text: Any, encoding: str = "utf-8") -> Any:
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import AtomicWriteText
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


def AtomicWriteJson(filePath: str, data: Any, indent: int = 2, ensureAscii: bool = False) -> Any:
  r'''
  Write JSON data to a file atomically (see :func:`AtomicWriteText`).

  Parameters:
    filePath (str): Path to the target JSON file.
    data (object): JSON-serializable payload.
    indent (int, Optional): Indentation passed to :func:`json.dumps`. Default is 2.
    ensureAscii (bool, Optional): If True, escape non-ASCII characters. Default is False.


  Returns:
    str: The path of the target file that was written.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SerializationHelper import AtomicWriteJson

    # Write JSON data to a file atomically (see :func:`AtomicWriteText`).
    result = AtomicWriteJson(
      filePath="path/to/input",
      data=np.zeros((4, 4)),
    )
    print(result)

  '''

  # Serialize first so encoding failures never touch the target file.
  text = json.dumps(data, indent=indent, ensure_ascii=ensureAscii, cls=NumpyEncoder)
  # Delegate the on-disk swap to the atomic text writer.
  return AtomicWriteText(filePath, text)


def AtomicWriteYaml(yamlPath: str, yamlData: Any, safe: bool = True) -> Any:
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import AtomicWriteYaml

    # Write YAML data to a file atomically (see :func:`AtomicWriteText`).
    result = AtomicWriteYaml(
      yamlPath="path/to/input",
      yamlData=None,
    )
    print(result)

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


def AtomicWriteBytes(filePath, payload):
  r'''
  Write a bytes payload atomically: temp file in the same directory, fsync, rename, verify.

  Parameters:
    filePath (str | Path): Destination path.
    payload (bytes): Raw bytes to write.

  Returns:
    dict: The verification record of the landed file (see VerifyFileArtifact).

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import AtomicWriteBytes

    # Write a bytes payload atomically: temp file in the same directory, fsync, rename, verify.
    result = AtomicWriteBytes(
      filePath="path/to/input",
      payload=None,
    )
    print(result)

  '''

  # Import the operating-system interface.
  import os
  # Resolve the destination path object.
  pathObject = Path(filePath)
  # Create the parent directory when missing.
  pathObject.parent.mkdir(parents=True, exist_ok=True)
  # Define the process-unique temporary path.
  tempPath = pathObject.with_name(pathObject.name + "." + str(os.getpid()) + ".tmp")
  try:
    # Open the temporary file for binary writing.
    with open(tempPath, "wb") as handle:
      # Write the payload.
      handle.write(payload)
      # Flush the user-space buffers.
      handle.flush()
      # Force the write to the storage device.
      os.fsync(handle.fileno())
    # Replace the destination with the completed temporary file.
    os.replace(tempPath, pathObject)
  except Exception as writeError:
    # Remove the orphaned temporary file when present.
    if (tempPath.exists()):
      # Delete the stale temporary file.
      tempPath.unlink()
    # Re-raise the failure (with its cause) for the caller to handle.
    raise RuntimeError(f"Atomic write of {pathObject} failed: {writeError}") from writeError
  # Verify the landed artifact and return the record.
  return VerifyFileArtifact(pathObject, minBytes=max(1, len(payload) - 8))


def AtomicWriteTextFile(filePath, text):
  r'''
  Write a UTF-8 text payload atomically (see AtomicWriteBytes).

  Parameters:
    filePath (str | Path): Destination path.
    text (str): Text to write.

  Returns:
    dict: The verification record of the landed file.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import AtomicWriteTextFile

    # Write a UTF-8 text payload atomically (see AtomicWriteBytes).
    result = AtomicWriteTextFile(
      filePath="path/to/input",
      text="A short example text.",
    )
    print(result)

  '''

  # Delegate to the bytes writer with the encoded payload.
  return AtomicWriteBytes(filePath, text.encode("utf-8"))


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


  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SerializationHelper import AppendOrCreateNewCSV

    # Append data to a CSV file or create a new one if it does not exist.
    AppendOrCreateNewCSV(
      fileName="path/to/input",
      data=np.zeros((4, 4)),
    )

  '''

  # Append data to a CSV file or create a new one if it does not exist.
  if (not os.path.exists(fileName)):
    # Create a new CSV file with the specified header.
    with open(fileName, "w", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      if (header is not None):
        writer.writerow(header)  # Write the header to the CSV file.

  # Append data to the CSV file.
  # newline="" is used to avoid extra blank lines in the CSV file.
  if (header is not None):
    mode = "a"  # Ensure append mode when header is provided.
  with open(fileName, mode, newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if (isinstance(data, list)):
      for row in data:
        # Validate row length against header if provided.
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
  header: Any = None,
  # Header for the CSV file; required if creating a new file and data is not a DataFrame with columns.
) -> None:
  r'''
  Append data to a CSV file or create a new one if it does not exist.
  Accepts data as either a pandas DataFrame or a list (of lists or dictionaries).

  Parameters:
    fileName (str): Path to the CSV file.
    data (list or pandas.DataFrame): Data to write. If list, must align with header.
    header (list, Optional): Column names. Required if creating a new file and data lacks column info.


  Examples
  --------
  .. code-block:: python

    import pandas as pd
    from HMB.SerializationHelper import AppendOrCreateNewDataFrameCSV

    # Append data to a CSV file or create a new one if it does not exist.
    AppendOrCreateNewDataFrameCSV(
      fileName="path/to/input",
      data=pd.DataFrame({"colA": [1, 2], "colB": [3.0, 4.0]}),
    )

  '''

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


def AppendRowsCsvSafe(filePath, newRows, dedupKeys=None):
  r'''
  Append rows to a CSV ledger atomically with optional de-duplication on key columns.

  Long loops (tuning trials, cross-validation folds) persist every completed
  unit immediately so an interrupted run resumes by reading the same file and
  skipping the already-recorded units.

  Parameters:
    filePath (str | Path): CSV ledger path.
    newRows (list[dict]): Row dictionaries to append.
    dedupKeys (list[str] | None): Column names identifying a unique unit; later rows win. Default: None.

  Returns:
    int: The number of rows in the ledger after the append.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import AppendRowsCsvSafe

    # Append rows to a CSV ledger atomically with optional de-duplication on key columns.
    result = AppendRowsCsvSafe(
      filePath="path/to/input",
      newRows=[1, 2, 3],
    )
    print(result)

  '''

  # Import the dataframe library.
  import pandas as pd
  # Coerce the new rows into a frame.
  newFrame = pd.DataFrame(newRows)
  # Return early when there is nothing to append.
  if (len(newFrame) == 0):
    # Resolve the current ledger length.
    existingFrame = pd.read_csv(filePath) if (Path(filePath).exists()) else None
    # Return the current row count.
    return 0 if (existingFrame is None) else len(existingFrame)
  # Load the existing ledger when present.
  existingFrame = None
  if (Path(filePath).exists()):
    # Read the existing ledger defensively.
    try:
      # Load the existing rows.
      existingFrame = pd.read_csv(filePath)
    except Exception:
      # Treat an unreadable ledger as absent.
      existingFrame = None
  # Concatenate the existing and new frames.
  combinedFrame = pd.concat([existingFrame, newFrame], ignore_index=True) if (existingFrame is not None) else newFrame
  # Drop duplicates on the requested keys when all of them exist.
  if (dedupKeys and all(key in combinedFrame.columns for key in dedupKeys)):
    # Keep the latest occurrence of every unit.
    combinedFrame = combinedFrame.drop_duplicates(subset=dedupKeys, keep="last")
  # Write the combined ledger through the atomic writer.
  AtomicWriteBytes(filePath, combinedFrame.to_csv(index=False).encode("utf-8"))
  # Return the ledger length.
  return len(combinedFrame)


def ExportTableBundle(dataFrame, outputBasePath, caption=None, exportCsv=True, exportMarkdown=True, exportLatex=True,
                      roundDigits=4):
  r'''
  Export one DataFrame as a CSV, a Markdown, and a LaTeX (booktabs) table sharing a base name.

  Parameters:
    dataFrame (pandas.DataFrame): The table to export.
    outputBasePath (str | Path): Base path without extension (e.g. "results/Table1").
    caption (str | None): LaTeX caption and Markdown bold heading. Default: None.
    exportCsv (bool): Write the ".csv" copy. Default: True.
    exportMarkdown (bool): Write the ".md" copy. Default: True.
    exportLatex (bool): Write the ".tex" copy. Default: True.
    roundDigits (int): Digits used to round float columns. Default: 4.

  Returns:
    list[str]: The written file paths.

  Examples
  --------
  .. code-block:: python

    import pandas as pd
    from HMB.SerializationHelper import ExportTableBundle

    # Export one DataFrame as a CSV, a Markdown, and a LaTeX (booktabs) table sharing a base name.
    result = ExportTableBundle(
      dataFrame=pd.DataFrame({"colA": [1, 2], "colB": [3.0, 4.0]}),
      outputBasePath="path/to/input",
    )
    print(result)

  '''

  # Import the dataframe library.
  import pandas as pd
  # Refuse an empty table.
  if ((dataFrame is None) or (len(dataFrame) == 0)):
    # Raise an actionable error.
    raise ValueError("ExportTableBundle requires a non-empty DataFrame.")
  # Copy and round the float columns.
  exportFrame = dataFrame.copy()
  # Round every float column.
  for column in exportFrame.columns:
    # Round the column when it is float-typed.
    if (pd.api.types.is_float_dtype(exportFrame[column])):
      # Round the column values.
      exportFrame[column] = exportFrame[column].round(roundDigits)
  # Resolve the base path object.
  basePath = Path(outputBasePath)
  # Create the parent directory when missing.
  basePath.parent.mkdir(parents=True, exist_ok=True)
  # Initialize the written file list.
  writtenFiles = []
  # Write the CSV copy.
  if (exportCsv):
    # Resolve the CSV path.
    csvPath = basePath.with_suffix(".csv")
    # Write the CSV atomically.
    AtomicWriteBytes(csvPath, exportFrame.to_csv(index=False).encode("utf-8"))
    # Record the path.
    writtenFiles.append(str(csvPath))
  # Write the Markdown copy.
  if (exportMarkdown):
    # Resolve the Markdown path.
    markdownPath = basePath.with_suffix(".md")
    # Compose the Markdown text.
    markdownText = (("**Table.** " + caption + "\n\n") if (caption) else "") + exportFrame.to_markdown(
      index=False) + "\n"
    # Write the Markdown atomically.
    AtomicWriteTextFile(markdownPath, markdownText)
    # Record the path.
    writtenFiles.append(str(markdownPath))
  # Write the LaTeX copy.
  if (exportLatex):
    # Resolve the LaTeX path.
    latexPath = basePath.with_suffix(".tex")
    try:
      # Compose the booktabs LaTeX table.
      latexText = exportFrame.to_latex(index=False, escape=True, longtable=False, caption=caption,
                                       label=("tab:" + basePath.name))
    except TypeError:
      # Fall back to the plain table export of older pandas versions.
      latexText = exportFrame.to_latex(index=False, escape=True)
    # Write the LaTeX atomically.
    AtomicWriteTextFile(latexPath, latexText)
    # Record the path.
    writtenFiles.append(str(latexPath))
  # Return the written file paths.
  return writtenFiles


def WriteStageMarker(stage, command, artifacts, markerDirectory):
  r'''
  Record a stage as done with a SHA-256 manifest of its output artifacts.

  Every artifact is verified (existence and size) before the marker is
  written; a stage that produced no verified artifact is refused, so a
  crashed stage cannot silently claim success.

  Parameters:
    stage (str): Stage identifier.
    command (str): Exact command line that ran the stage.
    artifacts (dict): Mapping of artifact label to file path.
    markerDirectory (str | Path): Directory holding the stage marker files.

  Returns:
    str: The path of the written marker file.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import WriteStageMarker

    # Record a stage as done with a SHA-256 manifest of its output artifacts.
    result = WriteStageMarker(
      stage="example",
      command="example",
      artifacts={"key": "value"},
      markerDirectory="example",
    )
    print(result)

  '''

  # Resolve the marker directory object.
  markerDir = Path(markerDirectory)
  # Create the marker directory when missing.
  markerDir.mkdir(parents=True, exist_ok=True)
  # Initialize the artifact manifest.
  manifest = {}
  # Verify and hash every artifact before recording it.
  for label, artifactPath in artifacts.items():
    # Verify the artifact exists and is non-empty.
    verification = VerifyFileArtifact(artifactPath, minBytes=1)
    # Refuse to mark the stage done when an artifact fails verification.
    if (not verification["Ok"]):
      # Raise the refusal with the verification reason.
      raise RuntimeError(
        "Stage '" + stage + "' artifact '" + label + "' failed verification: " + verification["Reason"])
    # Record the artifact manifest entry.
    manifest[label] = {
      "Path"  : str(artifactPath),
      "Bytes" : Path(artifactPath).stat().st_size,
      "Sha256": ComputeSha256Hash(artifactPath),
    }
  # Compose the marker record.
  from datetime import datetime
  marker = {
    "Stage"    : stage,
    "Command"  : command,
    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "Artifacts": manifest,
  }
  # Resolve the marker file path.
  markerPath = markerDir / (stage + ".json")
  # Write the marker atomically.
  AtomicWriteBytes(markerPath, json.dumps(marker, indent=2).encode("utf-8"))
  # Return the marker path.
  return str(markerPath)


def CheckStageDone(stage, command, artifacts, markerDirectory):
  r'''
  Check whether a stage already completed with the same command and intact artifacts.

  Parameters:
    stage (str): Stage identifier.
    command (str): Exact command line of the current invocation.
    artifacts (dict): Mapping of artifact label to file path.
    markerDirectory (str | Path): Directory holding the stage marker files.

  Returns:
    dict: Record with ``Done`` (bool) and ``Reason`` (str).

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import CheckStageDone

    # Check whether a stage already completed with the same command and intact artifacts.
    result = CheckStageDone(
      stage="example",
      command="example",
      artifacts={"key": "value"},
      markerDirectory="example",
    )
    print(result)

  '''

  # Resolve the marker file path.
  markerPath = Path(markerDirectory) / (stage + ".json")
  # Refuse when no marker exists.
  if (not markerPath.exists()):
    # Report the missing marker.
    return {"Done": False, "Reason": "no marker for stage '" + stage + "'"}
  # Load the marker defensively.
  try:
    # Parse the marker JSON.
    marker = json.loads(markerPath.read_text(encoding="utf-8"))
  except Exception:
    # Report the unreadable marker.
    return {"Done": False, "Reason": "unreadable marker for stage '" + stage + "'"}
  # Refuse a stage identifier mismatch.
  if (marker.get("Stage") != stage):
    # Report the mismatch.
    return {"Done": False, "Reason": "marker stage mismatch"}
  # Refuse a command drift (configuration changed between runs).
  if (marker.get("Command") != command):
    # Report the command drift.
    return {"Done": False, "Reason": "command changed since the recorded run; re-running"}
  # Resolve the recorded manifest.
  stored = marker.get("Artifacts", {})
  # Verify every expected artifact against the manifest.
  for label, artifactPath in artifacts.items():
    # Resolve the recorded entry.
    record = stored.get(label)
    # Refuse an unrecorded artifact.
    if (record is None):
      # Report the missing manifest entry.
      return {"Done": False, "Reason": "artifact '" + label + "' not recorded in the marker"}
    # Resolve the expected digest when the recorded path matches.
    expectedSha256 = record.get("Sha256") if (record.get("Path") == str(artifactPath)) else None
    # Verify the artifact.
    verification = VerifyFileArtifact(artifactPath, minBytes=1, expectedSha256=expectedSha256)
    # Refuse a failed verification.
    if (not verification["Ok"]):
      # Report the verification failure.
      return {"Done": False, "Reason": "artifact '" + label + "': " + verification["Reason"]}
  # Report the verified stage.
  return {"Done": True, "Reason": "stage '" + stage + "' verified done (" + str(len(stored)) + " artifacts)"}


def AppendHeartbeat(stage, message, logFilePath):
  r'''
  Append one timestamped heartbeat line to a log file (flushed immediately).

  When a long job hangs, the last heartbeat line tells exactly where it
  stopped.

  Parameters:
    stage (str): Stage identifier of the heartbeat.
    message (str): Human-readable progress message.
    logFilePath (str | Path): Heartbeat log path.

  Returns:
    bool: True when the line was written, False on an operating-system failure.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import AppendHeartbeat

    # Append one timestamped heartbeat line to a log file (flushed immediately).
    result = AppendHeartbeat(
      stage="example",
      message="A short example text.",
      logFilePath="path/to/input",
    )
    print(result)

  '''

  # Resolve the log path object.
  pathObject = Path(logFilePath)
  # Create the log parent directory when missing.
  pathObject.parent.mkdir(parents=True, exist_ok=True)
  # Compose the heartbeat line.
  from datetime import datetime
  line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " [" + stage + "] " + str(message)
  try:
    # Open the log in append mode.
    with open(pathObject, "a", encoding="utf-8") as handle:
      # Write the line.
      handle.write(line + "\n")
      # Flush the user-space buffer.
      handle.flush()
    # Report the successful write.
    return True
  except OSError:
    # Swallow operating-system failures (the heartbeat must never crash the job).
    return False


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

    from HMB.SerializationHelper import WriteLatestPointer, ReadLatestPointer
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ReadLatestPointer

    # Read the LATEST pointer file of an experiment results root.
    result = ReadLatestPointer(resultsDir="path/to/input")
    print(result)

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

    from HMB.SerializationHelper import BuildCacheKey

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

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SerializationHelper import SaveCachedArray

    # Atomically persist an array and its metadata under a content-addressed cache key.
    result = SaveCachedArray(
      cacheDir="path/to/input",
      cacheKey="example",
      array=np.zeros((4, 4)),
    )
    print(result)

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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import LoadCachedArray

    # Load a cached array and its metadata, or (None, None) on a miss.
    result = LoadCachedArray(
      cacheDir="path/to/input",
      cacheKey="example",
    )
    print(result)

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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import ConvertToJsonSerializable

    # Convert an object to a JSON-serializable format.
    result = ConvertToJsonSerializable(obj=[1, 2, 3])
    print(result)

  '''

  # Probe optional frameworks with importlib so the variables keep a stable type.
  import importlib
  # Resolve numpy, torch, and tensorflow without hard imports (they are optional).
  def _ProbeOptionalModule(moduleName):
    r'''
    Probe each optional framework once.

    Parameters:
      moduleName (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Probe each optional framework once (called inside its enclosing scope).
      result = _ProbeOptionalModule(moduleName="value")
      print(result)

    '''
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import SimpleSerializeForJson

    # Serialize an object into JSON-serializable primitives.
    result = SimpleSerializeForJson(obj={"key": "value"})
    print(result)

  '''

  # Note: If you need a more robust serializer that preserves type metadata.
  # (dtype, shape) and includes explicit type tags for reconstruction of.
  # tensors/arrays (NumPy, PyTorch, TensorFlow), consider using.
  # `ConvertToJsonSerializable` which is designed as a best-effort converter.
  # for many ML/data types. `ConvertToJsonSerializable` preserves metadata.
  # and adds type tags so data can be reconstructed or identified later;
  # it also tries many conversion strategies and falls back to string or.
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


def PrintHyperParamsList(hparamsFile: str, returnList: bool = False) -> Any:
  r'''
  Print the list of hyperparameter sets from a hyperparameters file.

  Parameters:
    hparamsFile (str): Path to the hyperparameters file.
    returnList (bool, Optional): If True, return the list of hyperparameter sets instead of printing. Default is False.


  Returns:
    list or None: If `returnList` is True, returns the list of hyperparameter sets; otherwise, returns None.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import PrintHyperParamsList

    # Print the list of hyperparameter sets from a hyperparameters file.
    result = PrintHyperParamsList(hparamsFile="path/to/input")
    print(result)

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


def GetFileHash(filePath: str, algorithm: str = "sha256", chunkSize: int = 65536) -> Any:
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import GetFileHash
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
    from HMB.SerializationHelper import ComputeArrayDigest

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

    from HMB.SerializationHelper import ResolvePath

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

    from HMB.SerializationHelper import FindLatestDirWith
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


def GenerateExperimentTag(prefix="Exp"):
  r'''
  Generate a sortable, collision-resistant experiment tag.

  The format "prefix-YYYYmmdd-HHMMSS-microhex" sorts chronologically and the
  microsecond suffix prevents collisions between two runs started in the
  same second.

  Parameters:
    prefix (str): Tag prefix. Default: "Exp".

  Returns:
    str: The generated experiment tag.

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import GenerateExperimentTag

    # Generate a sortable, collision-resistant experiment tag.
    result = GenerateExperimentTag(prefix="Exp")
    print(result)

  '''

  # Import the uuid helper and the datetime clock.
  import uuid
  from datetime import datetime
  # Resolve the current timestamp.
  now = datetime.now()
  # Compose the sortable time body.
  timeBody = now.strftime("%Y%m%d-%H%M%S")
  # Resolve the microsecond hex suffix for collision resistance.
  microHex = format(int(now.microsecond), "04x") + uuid.uuid4().hex[:2]
  # Return the composed tag.
  return str(prefix) + "-" + timeBody + "-" + microHex


def WarnIfDiskLow(pathObject, minimumFreeBytes=512 * (1 << 20)):
  r'''
  Print a loud warning when the volume holding the given path is nearly full.

  Parameters:
    pathObject (str | Path): Path whose volume is checked.
    minimumFreeBytes (int): Minimum free space in bytes. Default: 512 MiB.

  Returns:
    float: The free space in bytes (the check never raises).

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import WarnIfDiskLow

    # Print a loud warning when the volume holding the given path is nearly full.
    result = WarnIfDiskLow(pathObject="example")
    print(result)

  '''

  # Import the disk usage helper.
  import shutil as diskUsage
  # Import the shared console printer for the low-disk warning.
  from HMB.LoggingHelper import fprint
  try:
    # Resolve the free bytes of the volume.
    freeBytes = float(diskUsage.disk_usage(str(pathObject)).free)
    # Warn loudly when the free space is under the minimum.
    if (freeBytes < minimumFreeBytes):
      # Print the warning with the resolved free space.
      fprint("WARNING: low disk space (" + str(round(freeBytes / 1e9, 2)) + " GB free) near " + str(
        pathObject) + "; writes may fail.")
    # Return the free space.
    return freeBytes
  except Exception:
    # Return negative infinity when the check fails.
    return float("inf")


def GenerateRandomString(length: int = 12, useUppercase: bool = True, useDigits: bool = True,
                         seed: Optional[int] = None) -> str:
  r'''
  Generate a random string suitable for identifiers, run names, or temp labels.

  Parameters:
    length (int, Optional): Number of characters to generate. Default is 12.
    useUppercase (bool, Optional): Whether uppercase letters are allowed. Default is True.
    useDigits (bool, Optional): Whether digits are allowed. Default is True.
    seed (int, Optional): Seed for reproducible strings. Default is None.


  Returns:
    str: Random string built from the allowed alphabet (always non-empty).

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import GenerateRandomString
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


def GetUUID(version: int = 4, namespace: Any = None, name: Any = None) -> str:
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

  Examples
  --------
  .. code-block:: python

    from HMB.SerializationHelper import GetUUID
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
