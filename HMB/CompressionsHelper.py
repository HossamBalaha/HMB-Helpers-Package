r'''
Helper module of the HMB Helpers Package covering compressions helper.

'''

import os


class CompressionsHelper(object):
  r'''
  Convenience wrappers to extract various archive formats.
  This class provides methods to extract common archive formats such as `.tar`, `.zip`, `.7z`, and `.rar`.
  It uses the standard library for `.tar` and `.zip` files, and optional third-party libraries for `.7z` and `.rar` files.
  If the required third-party library is not installed, an ImportError will be raised.

  Examples
  --------
  .. code-block:: python

    from HMB.CompressionsHelper import CompressionsHelper

    # Convenience wrappers to extract various archive formats.
    instance = CompressionsHelper()

    instance.ExtractFileUsingTarfile(
      archivePath="path/to/input",
      destinationPath="path/to/input",
    )

  '''

  def ExtractFileUsingTarfile(self, archivePath, destinationPath):
    r'''
    Extract a tar/tar.gz/tar.bz2 archive.

    Parameters:
      archivePath (str): Path to the `.tar`, `.tar.gz`, or `.tar.bz2` file.
      destinationPath (str): Directory to extract files into. Will be created if missing.

    Note:
      - This method uses the standard library `tarfile` module.
      - Extraction always applies the `data` filter (PEP 706), which blocks
        tar-slip attacks (absolute paths, `..` traversal, devices, and links
        escaping the destination).

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Extract a tar/tar.gz/tar.bz2 archive.
      instance = CompressionsHelper()

      instance.ExtractFileUsingTarfile(
      archivePath="path/to/input",
      destinationPath="path/to/input",
      )

    '''

    import tarfile

    # Create destination if it doesn't exist.
    os.makedirs(destinationPath, exist_ok=True)

    # Determine the mode based on file extension.
    if (archivePath.endswith(".tar.gz") or archivePath.endswith(".tgz")):
      mode = "r:gz"
    elif (archivePath.endswith(".tar.bz2") or archivePath.endswith(".tbz2")):
      mode = "r:bz2"
    else:
      mode = "r:"

    # Open and extract with the data filter.
    with tarfile.open(archivePath, mode) as tar:
      # The data filter strips/refuses the dangerous member types and paths.
      # It is the default from Python 3.12 and backported to 3.9.4+/3.8.4+;
      # where the parameter is unavailable, extract member-by-member through.
      # a validated absolute path so no branch ever calls unfiltered.
      # extractall (CodeQL py/tarslip: the safety must not depend on the.
      # interpreter version).
      try:
        tar.extractall(path=destinationPath, filter="data")
      except TypeError:
        destinationReal = os.path.realpath(destinationPath)
        for member in tar.getmembers():
          # Reject devices, links, absolute names, and traversal outright:
          # links are refused because tar.extract would recreate them even.
          # with set_attrs=False, and a link can point outside the destination.
          if (
            member.isdev() or member.islnk() or member.issym()
            or os.path.isabs(member.name)
            or (".." in member.name.split(os.sep) + member.name.split("/"))
          ):
            raise ValueError(
              f"Refusing to extract {member.name!r}: it escapes the destination directory."
            )
          targetPath = os.path.join(destinationReal, member.name)
          targetReal = os.path.realpath(targetPath)
          if (not targetReal.startswith(destinationReal + os.sep)):
            raise ValueError(
              f"Refusing to extract {member.name!r}: it escapes the destination directory."
            )
          # Extract this single member into the validated destination.
          tar.extract(member, path=destinationReal, set_attrs=False)

  def ExtractFileUsingZipfile(self, path, destination):
    r'''
    Extract a ZIP archive using the standard library `zipfile`.

    Parameters:
      path (str): Path to the `.zip` file.
      destination (str): Directory to extract files into. Will be created if missing.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Extract a ZIP archive using the standard library `zipfile`.
      instance = CompressionsHelper()

      instance.ExtractFileUsingZipfile(
      path="path/to/input",
      destination="output",
      )

    '''

    import zipfile

    os.makedirs(destination, exist_ok=True)
    zipRef = zipfile.ZipFile(path, "r")
    zipRef.extractall(destination)
    zipRef.close()

  def ExtractFileUsing7zfile(self, path, destination):
    r'''
    Extract a 7-zip (.7z) archive using the optional `py7zr` package.
    If `py7zr` is not installed an ImportError will be raised.

    Parameters:
      path (str): Path to the `.7z` file.
      destination (str): Directory to extract files into. Will be created if missing.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Extract a 7-zip (.7z) archive using the optional `py7zr` package.
      instance = CompressionsHelper()

      instance.ExtractFileUsing7zfile(
      path="path/to/input",
      destination="output",
      )

    '''

    try:
      import py7zr
    except Exception as e:
      raise ImportError("py7zr is required to extract .7z archives: " + str(e))

    os.makedirs(destination, exist_ok=True)
    with py7zr.SevenZipFile(path, "r") as z:
      z.extractall(destination)

  def ExtractFileUsingRarfile(self, path, destination):
    r'''
    Extract a RAR archive using the optional `rarfile` package.
    If `rarfile` is not installed an ImportError will be raised.

    Parameters:
      path (str): Path to the `.rar` file.
      destination (str): Directory to extract files into. Will be created if missing.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Extract a RAR archive using the optional `rarfile` package.
      instance = CompressionsHelper()

      instance.ExtractFileUsingRarfile(
      path="path/to/input",
      destination="output",
      )

    '''

    try:
      import rarfile
    except Exception as e:
      raise ImportError("rarfile is required to extract .rar archives: " + str(e))

    os.makedirs(destination, exist_ok=True)
    with rarfile.RarFile(path) as rf:
      rf.extractall(destination)

  def ExtractFileUsingUnrar(self, path, destination):
    r'''
    Extract a RAR archive using the optional `unrar` package (alternate to rarfile).
    If `unrar` is not installed an ImportError will be raised.

    Parameters:
      path (str): Path to the `.rar` file.
      destination (str): Directory to extract files into. Will be created if missing.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Extract a RAR archive using the optional `unrar` package (alternate to rarfile).
      instance = CompressionsHelper()

      instance.ExtractFileUsingUnrar(
      path="path/to/input",
      destination="output",
      )

    '''

    try:
      import unrar
    except Exception as e:
      raise ImportError("unrar is required to extract .rar archives with unrar: " + str(e))

    os.makedirs(destination, exist_ok=True)
    rar = unrar.RarFile(path)
    rar.extractall(destination)

  def ExtractFileUsingUnzip(self, path, destination):
    r'''
    Extract an archive with a third-party `unzip` package if available.
    This is provided for environments that prefer a non-stdlib unzip utility.
    If the `unzip` package is not installed an ImportError will be raised.

    Parameters:
      path (str): Path to the archive file.
      destination (str): Directory to extract files into. Will be created if missing.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Extract an archive with a third-party `unzip` package if available.
      instance = CompressionsHelper()

      instance.ExtractFileUsingUnzip(
      path="path/to/input",
      destination="output",
      )

    '''
    try:
      import unzip
    except Exception as e:
      raise ImportError("unzip package is required for ExtractFileUsingUnzip: " + str(e))

    os.makedirs(destination, exist_ok=True)
    zip = unzip.ZipFile(path)
    zip.extractall(destination)

  def CompressFileUsingZipfile(self, source, destination):
    r'''
    Compress a directory or file into a ZIP archive using the standard library `zipfile`.

    Parameters:
      source (str): Path to the directory or file to compress.
      destination (str): Path to the output `.zip` file.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Compress a directory or file into a ZIP archive using the standard library `zipfile`.
      instance = CompressionsHelper()

      instance.CompressFileUsingZipfile(
      source="example",
      destination="output",
      )

    '''

    import zipfile

    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as zipf:
      if (os.path.isdir(source)):
        for root, dirs, files in os.walk(source):
          for file in files:
            filePath = os.path.join(root, file)
            arcname = os.path.relpath(filePath, start=source)
            zipf.write(filePath, arcname)
      else:
        zipf.write(source, os.path.basename(source))

  def CompressFileUsing7zfile(self, source, destination):
    r'''
    Compress a directory or file into a 7-zip (.7z) archive using the optional `py7zr` package.
    If `py7zr` is not installed an ImportError will be raised.

    Parameters:
      source (str): Path to the directory or file to compress.
      destination (str): Path to the output `.7z` file.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Compress a directory or file into a 7-zip (.7z) archive using the optional `py7zr` package.
      instance = CompressionsHelper()

      instance.CompressFileUsing7zfile(
      source="example",
      destination="output",
      )

    '''

    try:
      import py7zr
    except Exception as e:
      raise ImportError("py7zr is required to compress .7z archives: " + str(e))

    with py7zr.SevenZipFile(destination, "w") as z:
      if (os.path.isdir(source)):
        z.writeall(source, arcname=os.path.basename(source))
      else:
        z.write(source, arcname=os.path.basename(source))

  def CompressFileUsingTarfile(self, source, destination, mode="w:gz"):
    r'''
    Compress a directory or file into a tar archive using the standard library `tarfile`.
    The mode can be "w:gz" for gzip compression, "w:bz2" for bzip2 compression, or "w:xz" for xz compression.

    Parameters:
      source (str): Path to the directory or file to compress.
      destination (str): Path to the output `.tar`, `.tar.gz`, `.tar.bz2`, or `.tar.xz` file.
      mode (str): Compression mode. Default is "w:gz".

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Compress a directory or file into a tar archive using the standard library `tarfile`.
      instance = CompressionsHelper()

      instance.CompressFileUsingTarfile(
      source="example",
      destination="output",
      )

    '''

    import tarfile

    with tarfile.open(destination, mode) as tar:
      if (os.path.isdir(source)):
        tar.add(source, arcname=os.path.basename(source))
      else:
        tar.add(source, arcname=os.path.basename(source))

  def CompressFileUsingRarfile(self, source, destination):
    r'''
    Compress a directory or file into a RAR archive using the optional `rarfile` package.
    If `rarfile` is not installed an ImportError will be raised.

    Parameters:
      source (str): Path to the directory or file to compress.
      destination (str): Path to the output `.rar` file.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Compress a directory or file into a RAR archive using the optional `rarfile` package.
      instance = CompressionsHelper()

      instance.CompressFileUsingRarfile(
      source="example",
      destination="output",
      )

    '''

    try:
      import rarfile
    except Exception as e:
      raise ImportError("rarfile is required to compress .rar archives: " + str(e))

    with rarfile.RarFile(destination, "w") as rf:
      if (os.path.isdir(source)):
        for root, dirs, files in os.walk(source):
          for file in files:
            filePath = os.path.join(root, file)
            arcname = os.path.relpath(filePath, start=source)
            rf.write(filePath, arcname)
      else:
        rf.write(source, os.path.basename(source))

  def TestArchiveIntegrity(self, archivePath):
    r'''
    Verify that an archive can be fully read without corruption.

    Opens the archive with the best available backend (tarfile for tar
    formats, zipfile for zip, py7zr for 7z) and reads every member's full
    contents, catching CRC and truncation errors. This is the pre-upload /
    post-download sanity check the extraction methods lacked.

    Parameters:
      archivePath (str or Path): Path to the archive to verify.

    Returns:
      dict: {"isValid": bool, "backend": backend name, "memberCount": int, "error": error message or None}.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      helper = CompressionsHelper()
      report = helper.TestArchiveIntegrity("backup.zip")
      print(report)

    '''

    # Normalize the path once.
    archivePath = str(archivePath)
    # Tar family first (tar, tar.gz, tar.bz2).
    if (".tar" in archivePath.lower()):
      import tarfile
      try:
        with tarfile.open(archivePath) as archive:
          count = 0
          for member in archive.getmembers():
            if (member.isfile()):
              # Reading every byte surfaces CRC/truncation errors.
              archive.extractfile(member).read()
              count += 1
        return {"isValid": True, "backend": "tarfile", "memberCount": count, "error": None}
      except Exception as error:
        return {"isValid": False, "backend": "tarfile", "memberCount": 0, "error": str(error)}
    # Zip family.
    if (archivePath.lower().endswith(".zip")):
      import zipfile
      try:
        with zipfile.ZipFile(archivePath) as archive:
          # testzip reads every member's CRC.
          badMember = archive.testzip()
          if (badMember is not None):
            return {"isValid": False, "backend": "zipfile", "memberCount": len(archive.namelist()),
                    "error"  : f"Bad CRC in {badMember}"}
          return {"isValid": True, "backend": "zipfile", "memberCount": len(archive.namelist()), "error": None}
      except Exception as error:
        return {"isValid": False, "backend": "zipfile", "memberCount": 0, "error": str(error)}
    # 7z family via py7zr.
    if (archivePath.lower().endswith(".7z")):
      import py7zr  # Optional backend; the except path reports its absence.
      try:
        with py7zr.SevenZipFile(archivePath, mode="r") as archive:
          archive.readall()
          return {"isValid": True, "backend": "py7zr", "memberCount": len(archive.getnames()), "error": None}
      except ImportError:
        return {"isValid": False, "backend": "py7zr", "memberCount": 0, "error": "py7zr is not installed"}
      except Exception as error:
        return {"isValid": False, "backend": "py7zr", "memberCount": 0, "error": str(error)}
    # RAR has no reliable pure-Python integrity test; extraction is the check.
    if (archivePath.lower().endswith((".rar", ".cbr"))):
      return {"isValid": False, "backend": "rarfile", "memberCount": 0,
              "error"  : "RAR integrity testing is not supported; extract to verify"}
    # Unknown archive type.
    return {"isValid": False, "backend": None, "memberCount": 0, "error": f"Unrecognized archive type: {archivePath}"}

  def Is7zAvailable(self):
    r'''
    Check whether the optional `py7zr` backend for 7-zip archives is importable.

    Returns:
      bool: True when `py7zr` can be imported, False otherwise.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Check whether the optional `py7zr` backend for 7-zip archives is importable.
      instance = CompressionsHelper()

      result = instance.Is7zAvailable()
      print(result)

    '''

    # Try to import the optional 7-zip backend.
    try:
      import py7zr  # noqa: F401
    except ImportError:
      return False
    # The backend is available.
    return True

  def IsRarAvailable(self):
    r'''
    Check whether the optional `rarfile` backend for RAR archives is importable.

    Returns:
      bool: True when `rarfile` can be imported, False otherwise.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Check whether the optional `rarfile` backend for RAR archives is importable.
      instance = CompressionsHelper()

      result = instance.IsRarAvailable()
      print(result)

    '''

    # Try to import the optional RAR backend.
    try:
      import rarfile  # noqa: F401
    except ImportError:
      return False
    # The backend is available.
    return True

  def GetArchiveInfo(self, archivePath):
    r'''
    Report the file entries contained in a ZIP, TAR, 7z, or RAR archive.

    Parameters:
      archivePath (str): Path to the archive. The format is inferred from the file extension.

    Returns:
      list: A list of dictionaries, one per entry, with keys "name" and "size" (uncompressed bytes).

    Raises:
      ValueError: If the archive extension is unsupported or the archive cannot be opened.

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Report the file entries contained in a ZIP, TAR, 7z, or RAR archive.
      instance = CompressionsHelper()

      result = instance.GetArchiveInfo(archivePath="path/to/input")
      print(result)

    '''

    # Resolve the lowercase extension once for dispatch; compound TAR.
    # suffixes (.tar.gz, .tar.bz2, ...) need the double extension checked.
    # before the simple one, because splitext(".tar.gz") yields ".gz".
    archiveName = str(archivePath).lower()
    ext = os.path.splitext(archiveName)[1]
    entries = []
    if (archiveName.endswith((".tar.gz", ".tar.bz2", ".tar.xz"))):
      ext = ".tar"
    if (ext == ".zip"):
      # Read the ZIP central directory through the standard library.
      import zipfile
      with zipfile.ZipFile(archivePath, "r") as archive:
        for info in archive.infolist():
          entries.append({"name": info.filename, "size": info.file_size})
    elif (ext in (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
      # Read the TAR member table through the standard library.
      import tarfile
      with tarfile.open(archivePath, "r:*") as archive:
        for member in archive.getmembers():
          if (member.isfile()):
            entries.append({"name": member.name, "size": member.size})
    elif (ext == ".7z"):
      # Read the 7-zip entries through the optional py7zr backend.
      import py7zr
      with py7zr.SevenZipFile(archivePath, mode="r") as archive:
        for info in archive.list():
          entries.append({"name": info.filename, "size": info.uncompressed})
    elif (ext == ".rar"):
      # Read the RAR entries through the optional rarfile backend.
      import rarfile
      with rarfile.RarFile(archivePath) as archive:
        for info in archive.infolist():
          entries.append({"name": info.filename, "size": info.file_size})
    else:
      # Reject formats with no reader in this helper.
      raise ValueError(f"Unsupported archive extension: {ext}")
    # Return the collected entries.
    return entries

  def GetArchiveFormat(self, archivePath):
    r'''
    Determine the archive format of a file from its extension.

    Recognizes ZIP, TAR (including compressed TAR variants .tar.gz, .tgz,
    .tar.bz2, .tbz2, .tar.xz, .txz), 7z, RAR, and GZIP.

    Parameters:
      archivePath (str): Path to the archive file.

    Returns:
      str: One of "zip", "tar", "7z", "rar", "gzip", or "unknown".

    Examples
    --------
    .. code-block:: python

      from HMB.CompressionsHelper import CompressionsHelper

      # Determine the archive format of a file from its extension.
      instance = CompressionsHelper()

      result = instance.GetArchiveFormat(archivePath="path/to/input")
      print(result)

    '''

    # Resolve the lowercase name once for suffix matching.
    name = str(archivePath).lower()
    # Match compound TAR suffixes before plain extensions.
    if (name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz"))):
      return "tar"
    # Match the simple extensions.
    if (name.endswith(".zip")):
      return "zip"
    if (name.endswith(".tar")):
      return "tar"
    if (name.endswith(".7z")):
      return "7z"
    if (name.endswith(".rar")):
      return "rar"
    if (name.endswith(".gz")):
      return "gzip"
    # Nothing matched.
    return "unknown"

  def ExtractArchive(self, archivePath, destinationPath, removeTopLevel=False):
    r'''
    Extract an archive of any supported format into a directory.

    Detects the archive format from the file extension and dispatches to the
    matching extractor: ZIP, TAR (including .tar.gz/.tgz, .tar.bz2/.tbz2,
    .tar.xz/.txz), 7z, and RAR. This is the one-call entry point that the
    per-format methods lacked; the detected format is returned along with
    the extracted file count.

    Parameters:
      archivePath (str): Path to the archive file.
      destinationPath (str): Directory to extract into; created when missing.
      removeTopLevel (bool, optional): When the archive has exactly one top-level directory, move its contents up one level into the destination. Default is False.

    Returns:
    dict: A dictionary with keys "format" (the detected format), "destination"
    (the extraction directory), and "fileCount" (number of extracted files).

    Examples
    --------
    .. code-block:: python

      import os
      import tempfile
      import zipfile
      from HMB.CompressionsHelper import CompressionsHelper

      with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "demo.zip")
        with zipfile.ZipFile(archive, "w") as zf:
          zf.writestr("hello.txt", "hi")
        helper = CompressionsHelper()
        result = helper.ExtractArchive(archive, os.path.join(tmp, "out"))
        print(result["format"])  # zip

    '''

    import os

    # Create the destination directory when it is missing.
    os.makedirs(destinationPath, exist_ok=True)
    # Detect the archive format from the extension.
    archiveFormat = self.GetArchiveFormat(archivePath)
    # Guard against an unrecognized extension early, with a clear message.
    if (archiveFormat == "unknown"):
      raise ValueError(f"ExtractArchive cannot detect the format of {archivePath!r}.")
    # Dispatch to the per-format extractor.
    if (archiveFormat == "zip"):
      self.ExtractFileUsingZipfile(archivePath, destinationPath)
    elif (archiveFormat == "tar"):
      self.ExtractFileUsingTarfile(archivePath, destinationPath)
    elif (archiveFormat == "7z"):
      self.ExtractFileUsing7zfile(archivePath, destinationPath)
    elif (archiveFormat == "rar"):
      self.ExtractFileUsingRarfile(archivePath, destinationPath)
    elif (archiveFormat == "gzip"):
      # Decompress a bare .gz member into the destination directory.
      import gzip
      baseName = os.path.basename(archivePath)
      memberName = baseName[:-3] if (baseName.lower().endswith(".gz")) else baseName + ".out"
      outputPath = os.path.join(destinationPath, memberName)
      with gzip.open(archivePath, "rb") as source:
        with open(outputPath, "wb") as target:
          target.write(source.read())
    # Optionally flatten a single top-level directory.
    if (removeTopLevel):
      entries = [entry for entry in os.listdir(destinationPath) if (not entry.startswith("."))]
      onlyDir = (len(entries) == 1 and os.path.isdir(os.path.join(destinationPath, entries[0])))
      if (onlyDir):
        import shutil
        wrapperDir = os.path.join(destinationPath, entries[0])
        for item in os.listdir(wrapperDir):
          shutil.move(os.path.join(wrapperDir, item), os.path.join(destinationPath, item))
        os.rmdir(wrapperDir)
    # Count the extracted files inside the destination.
    fileCount = 0
    for _, _, files in os.walk(destinationPath):
      fileCount += len(files)
    return {
      "format"     : archiveFormat,
      "destination": destinationPath,
      "fileCount"  : fileCount,
    }
