import os


class CompressionsHelper(object):
  r'''
  Convenience wrappers to extract various archive formats.
  This class provides methods to extract common archive formats such as `.tar`, `.zip`, `.7z`, and `.rar`.
  It uses the standard library for `.tar` and `.zip` files, and optional third-party libraries for `.7z` and `.rar` files.
  If the required third-party library is not installed, an ImportError will be raised.
  '''

  def ExtractFileUsingTarfile(self, archivePath, destinationPath):
    r'''
    Extract a tar/tar.gz/tar.bz2 archive.

    Parameters:
      archivePath (str): Path to the `.tar`, `.tar.gz`, or `.tar.bz2` file.
      destinationPath (str): Directory to extract files into. Will be created if missing.
      
    Note:
      - This method uses the standard library `tarfile` module.
      - The `filter` parameter is used to avoid deprecation warnings in Python 3.
    '''

    import sys
    import tarfile

    # Create destination if it doesn't exist.
    os.makedirs(destinationPath, exist_ok=True)

    # Determine the mode based on file extension
    if (archivePath.endswith(".tar.gz") or archivePath.endswith(".tgz")):
      mode = "r:gz"
    elif (archivePath.endswith(".tar.bz2") or archivePath.endswith(".tbz2")):
      mode = "r:bz2"
    else:
      mode = "r:"

    # Open and extract with filter parameter to avoid deprecation warning.
    with tarfile.open(archivePath, mode) as tar:
      # Use filter="data" for Python 3.12+ compatibility.
      if sys.version_info >= (3, 12):
        tar.extractall(path=destinationPath, filter="data")
      else:
        tar.extractall(path=destinationPath)

  def ExtractFileUsingZipfile(self, path, destination):
    r'''
    Extract a ZIP archive using the standard library `zipfile`.

    Parameters:
      path (str): Path to the `.zip` file.
      destination (str): Directory to extract files into. Will be created if missing.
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
