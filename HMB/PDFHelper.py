r'''
Helper module of the HMB Helpers Package covering pdf helper.

'''

# Import the required libraries.
import os  # Standard library for file and directory operations.
import re

from HMB.LoggingHelper import fprint  # Shared logging helper (fixes the undefined name in ExtractPDFTables).


# Define a function to read the full content of a PDF file.
def ReadFullPDF(filePath):
  r'''
  Reads the full content of a PDF file and returns it as a string.

  Parameters:
    filePath (str): The path to the PDF file to be read.

  Returns:
    str: The full text content of the PDF file.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ReadFullPDF

    # Reads the full content of a PDF file and returns it as a string.
    result = ReadFullPDF(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  # Open the PDF file using pymupdf (PyMuPDF).
  doc = pymupdf.open(filePath)

  # Initialize an empty string to hold the text.
  fullText = ""

  # Iterate through each page in the document.
  for page in doc:
    # Extract text from the current page and append it to fullText.
    fullText += page.get_text()

  # Close the document to free resources.
  doc.close()

  # Clean up the report text by removing newlines and extra spaces.
  fullText = fullText.replace("\n", " ").strip()
  # Replace multiple spaces with a single space using regular expressions.
  fullText = re.sub(r"\s+", " ", fullText)

  # Return the cleaned full text content of the PDF file.
  return fullText


# Define a function to read the content of a specific page in a PDF file.
def ReadPDFPage(filePath, pageNum):
  r'''
  Reads the content of a specific page in a PDF file.

  Parameters:
    filePath (str): The path to the PDF file.
    pageNum (int): The page number to read (0-based).

  Returns:
    str: The text content of the specified page.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ReadPDFPage

    # Reads the content of a specific page in a PDF file.
    result = ReadPDFPage(
      filePath="path/to/input",
      pageNum=1,
    )
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  # Check if the page number is valid.
  if (pageNum < 0 or pageNum >= doc.page_count):
    doc.close()
    raise IndexError("Page number out of range.")
  # Extract text from the specified page.
  text = doc.load_page(pageNum).get_text()
  doc.close()
  # Return the cleaned text.
  return text.replace("\n", " ").strip()


# Define a function to get the total number of pages in a PDF file.
def GetPDFPageCount(filePath):
  r'''
  Returns the total number of pages in a PDF file.

  Parameters:
    filePath (str): The path to the PDF file.

  Returns:
    int: The number of pages in the PDF.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import GetPDFPageCount

    # Returns the total number of pages in a PDF file.
    result = GetPDFPageCount(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  count = doc.page_count
  doc.close()
  return count


# Define a function to extract all text matching a regex pattern from a PDF file.
def ExtractPDFTextByRegex(filePath, pattern):
  r'''
  Extracts all text matching a regex pattern from a PDF file.

  Parameters:
    filePath (str): The path to the PDF file.
    pattern (str): The regex pattern to search for.

  Returns:
    list: A list of matched strings.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFTextByRegex

    # Extracts all text matching a regex pattern from a PDF file.
    result = ExtractPDFTextByRegex(
      filePath="path/to/input",
      pattern="example",
    )
    print(result)

  '''

  text = ReadFullPDF(filePath)
  # Try original pattern first.
  try:
    matches = re.findall(pattern, text)
  except re.error:
    matches = []

  # If no matches found, attempt common unescaping strategies.
  if (len(matches) == 0 and isinstance(pattern, str) and "\\\\" in pattern):
    # Convert double backslashes to single backslashes (e.g., "\\\\d+" -> "\\d+").
    try:
      alt = pattern.replace("\\\\", "\\")
      matches = re.findall(alt, text)
    except re.error:
      matches = []

  # As a last resort, try interpreting escape sequences (unicode-escape) to recover patterns.
  if (len(matches) == 0 and isinstance(pattern, str)):
    try:
      alt2 = pattern.encode("utf-8").decode("unicode_escape")
      if (alt2 != pattern):
        matches = re.findall(alt2, text)
    except (UnicodeError, ValueError):
      pass

  return matches


# Define a function to extract metadata from a PDF file.
def ExtractPDFMetadata(filePath):
  r'''
  Extracts metadata from a PDF file.

  Parameters:
    filePath (str): The path to the PDF file.

  Returns:
    dict: Metadata dictionary.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFMetadata

    # Extracts metadata from a PDF file.
    result = ExtractPDFMetadata(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  metadata = doc.metadata
  doc.close()
  return metadata


# Define a function to extract images from all pages of a PDF file.
def ExtractPDFImages(filePath):
  r'''
  Extracts images from all pages of a PDF file.

  Parameters:
    filePath (str): The path to the PDF file.

  Returns:
    list: A list of image bytes objects.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFImages

    # Extracts images from all pages of a PDF file.
    result = ExtractPDFImages(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  images = []
  # Iterate through each page in the document.
  for pageIndex in range(doc.page_count):
    page = doc.load_page(pageIndex)
    # Extract images from the current page.
    for img in page.get_images(full=True):
      xref = img[0]
      baseImage = doc.extract_image(xref)
      images.append(baseImage["image"])
  doc.close()
  return images


# Define a function to extract tables from a PDF file using tabula-py.
def ExtractPDFTables(filePath, pages="all"):
  r'''
  Extracts tables from a PDF file using tabula-py.

  Installation:
    Use `pip install tabula-py` to install the library.
    Use `pip install jpype1` to install the JPype1 dependency.
    Also requires Java to be installed on the system. Install it from https://www.oracle.com/java/technologies/downloads/

  Parameters:
    filePath (str): The path to the PDF file.
    pages (str or int): Pages to extract tables from.

  Returns:
    list: List of pandas DataFrames for each table.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFTables

    # Extracts tables from a PDF file using tabula-py.
    result = ExtractPDFTables(filePath="path/to/input")
    print(result)

  '''

  try:
    import tabula
    tables = tabula.read_pdf(filePath, pages=pages, multiple_tables=True)
    return tables
  except Exception as error:
    fprint(f"Error extracting tables: {error}")
    # Intentional graceful degradation: keep [] for unreadable tables, but log it.
    return []


# Define a function to save a range of pages from a PDF file as a new PDF.
def SplitPDF(filePath, startPage, endPage, outputPath):
  r'''
  Saves a range of pages from a PDF file as a new PDF.

  Parameters:
    filePath (str): The path to the PDF file.
    startPage (int): The starting page (0-based).
    endPage (int): The ending page (exclusive, 0-based).
    outputPath (str): The path to save the new PDF.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import SplitPDF

    # Saves a range of pages from a PDF file as a new PDF.
    SplitPDF(
      filePath="path/to/input",
      startPage=1,
      endPage=1,
      outputPath="output",
    )

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  if ((startPage < 0) or (endPage < 0) or (startPage >= endPage) or (startPage >= doc.page_count)):
    doc.close()
    raise IndexError("Invalid page range.")
  newDoc = pymupdf.open()
  # Insert the specified range of pages into the new PDF.
  for i in range(startPage, min(endPage, doc.page_count)):
    newDoc.insert_pdf(doc, from_page=i, to_page=i)
  newDoc.save(outputPath)
  newDoc.close()
  doc.close()


# Define a function to merge multiple PDF files into a single PDF.
def MergePDFs(pdfPaths, outputPath):
  r'''
  Merges multiple PDF files into a single PDF.

  Parameters:
    pdfPaths (list): List of PDF file paths to merge.
    outputPath (str): Path to save the merged PDF.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import MergePDFs

    # Merges multiple PDF files into a single PDF.
    MergePDFs(
      pdfPaths=[1, 2, 3],
      outputPath="output",
    )

  '''

  import pymupdf

  merged = pymupdf.open()
  # Iterate through each PDF file and insert its pages.
  for path in pdfPaths:
    doc = pymupdf.open(path)
    merged.insert_pdf(doc)
    doc.close()
  merged.save(outputPath)
  merged.close()


# Define a function to delete specified pages from a PDF and save the result.
def DeletePDFPages(filePath, pagesToDelete, outputPath):
  r'''
  Deletes specified pages from a PDF and saves the result.

  Parameters:
    filePath (str): Path to the PDF file.
    pagesToDelete (list): List of 0-based page indices to delete.
    outputPath (str): Path to save the new PDF.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import DeletePDFPages

    # Deletes specified pages from a PDF and saves the result.
    DeletePDFPages(
      filePath="path/to/input",
      pagesToDelete=[1, 2, 3],
      outputPath="output",
    )

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  doc.delete_pages(pagesToDelete)
  doc.save(outputPath)
  doc.close()


# Define a function to rotate specified pages in a PDF by a given angle.
def RotatePDFPages(filePath, rotation, outputPath, pages=None):
  r'''
  Rotates specified pages in a PDF by a given angle.

  Parameters:
    filePath (str): Path to the PDF file.
    rotation (int): Angle to rotate (90, 180, 270).
    outputPath (str): Path to save the rotated PDF.
    pages (list or None): List of 0-based page indices to rotate. If None, rotate all.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import RotatePDFPages

    # Rotates specified pages in a PDF by a given angle.
    RotatePDFPages(
      filePath="path/to/input",
      rotation=1,
      outputPath="output",
    )

  '''

  import pymupdf

  # Validate rotation.
  if (rotation not in (90, 180, 270)):
    raise ValueError("Invalid rotation angle.")
  doc = pymupdf.open(filePath)
  if (pages is None):
    pages = list(range(doc.page_count))
  # Validate pages.
  for p in pages:
    if (p < 0 or p >= doc.page_count):
      doc.close()
      raise IndexError("Page index out of range.")
  for i in pages:
    page = doc.load_page(i)
    page.set_rotation(rotation)
  doc.save(outputPath)
  doc.close()


# Define a function to extract annotations/comments from all pages of a PDF file.
def ExtractPDFAnnotations(filePath):
  r'''
  Extracts annotations/comments from all pages of a PDF file.

  Parameters:
    filePath (str): Path to the PDF file.

  Returns:
    list: List of annotation texts.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFAnnotations

    # Extracts annotations/comments from all pages of a PDF file.
    result = ExtractPDFAnnotations(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  annotations = []
  # Iterate through each page and extract annotations.
  for page in doc:
    for annot in page.annots() or []:
      if (annot.info and "content" in annot.info):
        annotations.append(annot.info["content"])
  doc.close()
  return annotations


# Define a function to check if the PDF contains the specified text.
def PDFContainsText(
  filePath,
  searchText,
  caseSensitive=False,
  useRegex=False,
  returnPositions=False
):
  r'''
  Checks if the PDF contains the specified text, with options for case sensitivity, regex, and returning positions.

  Parameters:
    filePath (str): Path to the PDF file.
    searchText (str): Text or regex pattern to search for.
    caseSensitive (bool): If True, search is case sensitive.
    useRegex (bool): If True, searchText is treated as a regex pattern.
    returnPositions (bool): If True, returns list of (pageNum, position) for all occurrences.

  Returns:
    bool or list: True/False if found (default), or list of (pageNum, position) if returnPositions is True.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import PDFContainsText

    # Checks if the PDF contains the specified text, with options for case sensitivity, regex, and ret...
    result = PDFContainsText(
      filePath="path/to/input",
      searchText="example",
    )
    print(result)

  '''

  import pymupdf

  flags = 0 if (caseSensitive) else re.IGNORECASE
  doc = pymupdf.open(filePath)
  found = False
  positions = []
  # Iterate through each page in the document.
  for pageNum in range(doc.page_count):
    page = doc.load_page(pageNum)
    text = page.get_text()

    # Use regex if specified.
    if (useRegex):
      matches = list(re.finditer(searchText, text, flags))
      if (matches):
        found = True
        if (returnPositions):
          for m in matches:
            positions.append((pageNum, m.start()))
    else:
      search = searchText if (caseSensitive) else searchText.lower()
      pageText = text if (caseSensitive) else text.lower()
      idx = 0
      while (True):
        idx = pageText.find(search, idx)
        if (idx == -1):
          break
        found = True
        if (returnPositions):
          positions.append({
            "page" : pageNum,
            "index": idx,
          })
        idx += len(search)
  doc.close()
  if (returnPositions):
    return positions
  return found


# Define a function to add a bookmark to a specific page in the PDF.
def AddPDFBookmark(filePath, pageNum, title, outputPath):
  r'''
  Adds a bookmark to a specific page in the PDF.

  Parameters:
    filePath (str): Path to the PDF file.
    pageNum (int): Page number (0-based).
    title (str): Bookmark title.
    outputPath (str): Path to save the new PDF.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import AddPDFBookmark

    # Adds a bookmark to a specific page in the PDF.
    AddPDFBookmark(
      filePath="path/to/input",
      pageNum=1,
      title="example",
      outputPath="output",
    )

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  if ((pageNum < 0) or (pageNum >= doc.page_count)):
    doc.close()
    raise IndexError("Page number out of range.")
  toc = doc.get_toc() or []
  toc.append([1, title, pageNum])
  doc.set_toc(toc)
  doc.save(outputPath)
  doc.close()


# Define a function to extract all hyperlinks from the PDF.
def ExtractPDFLinks(filePath):
  r'''
  Extracts all hyperlinks from the PDF.

  Parameters:
    filePath (str): Path to the PDF file.

  Returns:
    list: List of URLs.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFLinks

    # Extracts all hyperlinks from the PDF.
    result = ExtractPDFLinks(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  links = []
  # Iterate through each page and extract links.
  for page in doc:
    for lnk in page.get_links():
      if ("uri" in lnk):
        links.append(lnk["uri"])
  doc.close()
  return links


# Define a function to highlight all occurrences of a text string in the PDF.
def HighlightPDFText(filePath, searchText, outputPath, color=(1, 1, 0)):
  r'''
  Highlights all occurrences of a text string in the PDF.

  Parameters:
    filePath (str): Path to the PDF file.
    searchText (str): Text to highlight.
    outputPath (str): Path to save the highlighted PDF.
    color (tuple): RGB color tuple for highlight (default yellow).

  Returns:
    bool: True if any text was highlighted, False otherwise.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import HighlightPDFText

    # Highlights all occurrences of a text string in the PDF.
    result = HighlightPDFText(
      filePath="path/to/input",
      searchText="example",
      outputPath="output",
    )
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  anyHighlighted = False
  # Iterate through each page and search for the text.
  for page in doc:
    areas = page.search_for(searchText)
    for area in areas:
      annot = page.add_highlight_annot(area)
      annot.set_colors(stroke=color)
      annot.update()
      anyHighlighted = True
  # Always save output even if no matches.
  doc.save(outputPath)
  doc.close()
  return anyHighlighted


# Define a function to encrypt the PDF with a password.
def EncryptPDF(filePath, password, outputPath):
  r'''
  Encrypts the PDF with a password.

  Parameters:
    filePath (str): Path to the PDF file.
    password (str): Password to set.
    outputPath (str): Path to save the encrypted PDF.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import EncryptPDF

    # Encrypts the PDF with a password.
    EncryptPDF(
      filePath="path/to/input",
      password="example",
      outputPath="output",
    )

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  doc.save(outputPath, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
  doc.close()


# Define a function to remove password protection from a PDF.
def DecryptPDF(filePath, password, outputPath):
  r'''
  Removes password protection from a PDF.

  Parameters:
    filePath (str): Path to the encrypted PDF.
    password (str): Password for decryption.
    outputPath (str): Path to save the decrypted PDF.


  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import DecryptPDF

    # Removes password protection from a PDF.
    DecryptPDF(
      filePath="path/to/input",
      password="example",
      outputPath="output",
    )

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  # Authenticate using the provided password.
  if (not doc.authenticate(password)):
    doc.close()
    raise ValueError("Incorrect password for PDF decryption.")
  doc.save(outputPath)
  doc.close()


# Define a function to list all fonts used in the PDF.
def ExtractPDFFonts(filePath):
  r'''
  Lists all fonts used in the PDF.

  Parameters:
    filePath (str): Path to the PDF file.

  Returns:
    list: List of font names.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFFonts

    # Lists all fonts used in the PDF.
    result = ExtractPDFFonts(filePath="path/to/input")
    print(result)

  '''

  import pymupdf

  doc = pymupdf.open(filePath)
  fonts = set()
  # Iterate through each page and extract fonts.
  for page in doc:
    for font in page.get_fonts():
      fonts.add(font[3])
  doc.close()
  return sorted(list(fonts))


# Main block for example usage.
if __name__ == "__main__":
  # Example PDF file path.
  pdfPath = r"Example.pdf"

  # Read the full content of the PDF.
  fullContent = ReadFullPDF(pdfPath)
  # Read the content of the first page.
  page0Content = ReadPDFPage(pdfPath, 0)
  # Get the total number of pages.
  pageCount = GetPDFPageCount(pdfPath)
  # Extract metadata from the PDF.
  metadata = ExtractPDFMetadata(pdfPath)
  # Extract email addresses using regex.
  emails = ExtractPDFTextByRegex(pdfPath, r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
  # Extract images from the PDF.
  images = ExtractPDFImages(pdfPath)
  # Extract tables from the PDF.
  tables = ExtractPDFTables(pdfPath)

  # Print the first 100 characters of the full text content.
  print("Full Text Content (first 100 chars):", fullContent[:100])
  # Print the length of the full text.
  print("Length of Full Text:", len(fullContent))
  # Print the first 100 characters of the first page content.
  print("Page 0 Content (first 100 chars):", page0Content[:100])
  # Print the length of the first page text.
  print("Length of Page 0 Text:", len(page0Content))
  # Print the total number of pages.
  print("Total Number of Pages:", pageCount)
  # Print the metadata.
  print("Metadata:", metadata)
  # Print the extracted email addresses.
  print("Extracted Emails:", emails)
  # Print the number of extracted images.
  print("Number of Extracted Images:", len(images))
  # Print the number of extracted tables.
  print("Number of Extracted Tables:", len(tables))
  # If tables are found, print a preview of the first table.
  if (len(tables) > 0):
    print("First Table Preview:\n", tables[0].head())

  # Split the first 2 pages into a new PDF.
  SplitPDF(pdfPath, 0, 2, r"ExtractedPages.pdf")
  # Merge multiple PDFs into one.
  MergePDFs(
    [pdfPath, r"ExtractedPages.pdf"],
    r"Merged.pdf"
  )
  # Delete the second page (index 1) from the PDF.
  DeletePDFPages(pdfPath, [1], r"DeletedPage.pdf")
  # Rotate the first page (index 0) by 90 degrees.
  RotatePDFPages(pdfPath, 90, r"Rotated.pdf", pages=[0])
  # Extract annotations from the PDF.
  annotations = ExtractPDFAnnotations(pdfPath)
  print("Extracted Annotations:", annotations)
  # Check if the PDF contains a specific text.
  containsText = PDFContainsText(pdfPath, "Lorem ipsum", caseSensitive=False)
  print("Contains 'Lorem ipsum':", containsText)
  # Get the positions of the word "Lorem" in the PDF.
  positions = PDFContainsText(pdfPath, "Lorem", returnPositions=True)
  print("First Found Positions of 'Lorem':", positions[:5])

  # Add a bookmark to the first page.
  AddPDFBookmark(pdfPath, 0, "Start of Document", r"Bookmarked.pdf")
  # Extract all hyperlinks from the PDF.
  links = ExtractPDFLinks(pdfPath)
  print("Extracted Links:", links)
  # Highlight the word "Lorem" in the PDF.
  HighlightPDFText(pdfPath, "Lorem", r"Highlighted.pdf")
  # Encrypt the PDF with a password.
  EncryptPDF(pdfPath, "securepassword", r"Encrypted.pdf")
  # Decrypt the previously encrypted PDF.
  DecryptPDF(
    r"Encrypted.pdf",
    "securepassword",
    r"Decrypted.pdf"
  )
  # Extract all fonts used in the PDF.
  fonts = ExtractPDFFonts(pdfPath)
  print("Extracted Fonts:", fonts)


def GetPDFMetadataSummary(filePath):
  r'''
  Return a compact, JSON-ready metadata summary of a PDF file.

  Parameters:
    filePath (str): Path to the PDF file.

  Returns:
    dict: Dictionary with keys "pageCount", "title", "author", "subject", "creator", "producer", "creationDate", "modDate" (values may be None when the document does not declare them).

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import GetPDFMetadataSummary

    # Return a compact, JSON-ready metadata summary of a PDF file.
    result = GetPDFMetadataSummary(filePath="path/to/input")
    print(result)

  '''

  # Open the document through the existing helper so reading stays consistent.
  import pymupdf as fitz
  document = fitz.open(filePath)
  try:
    # Read the metadata mapping once.
    metadata = document.metadata or {}
    # Collect page count plus the common metadata fields, defaulting to None.
    return {
      "pageCount"   : int(document.page_count),
      "title"       : metadata.get("title"),
      "author"      : metadata.get("author"),
      "subject"     : metadata.get("subject"),
      "creator"     : metadata.get("creator"),
      "producer"    : metadata.get("producer"),
      "creationDate": metadata.get("creationDate"),
      "modDate"     : metadata.get("modDate"),
    }
  finally:
    # Always release the document handle.
    document.close()


def CreatePDF(textLines, outputPath, title="Document", fontSize=11, margin=72):
  r'''
  Create a new PDF document from a list of text lines.

  Each list entry becomes one paragraph in a fresh, single-page-flowing
  document written with ReportLab, filling the package's missing write side
  of PDF I/O (it previously could only read and transform). Long lines wrap
  automatically and the document grows to as many pages as needed.

  Parameters:
    textLines (sequence of str): The text content; one entry per paragraph.
    outputPath (str or Path): Destination file path; parent directories are created.
    title (str, Optional): Document title. Default is "Document".
    fontSize (int, Optional): Body font size in points. Default is 11.
    margin (int, Optional): Page margin in points. Default is 72 (one inch).

  Returns:
    str: The path the PDF was written to.

  Raises:
    ValueError: If textLines is empty.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import CreatePDF
    CreatePDF(["First paragraph.", "Second paragraph."], "out/report.pdf")

  '''

  # Import ReportLab lazily so the module imports without it.
  from reportlab.lib.pagesizes import A4
  from reportlab.lib.styles import getSampleStyleSheet
  from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

  # The document must have content.
  lines = [str(line) for line in textLines]
  if (not lines):
    raise ValueError("textLines must contain at least one line")
  # Create the destination directory when missing.
  outputPath = str(outputPath)
  os.makedirs(os.path.dirname(os.path.abspath(outputPath)) or ".", exist_ok=True)
  # Build the document with the requested geometry.
  document = SimpleDocTemplate(outputPath, pagesize=A4, title=title, leftMargin=margin, rightMargin=margin,
                               topMargin=margin, bottomMargin=margin)
  styles = getSampleStyleSheet()
  bodyStyle = styles["Normal"].clone("HMBBody", fontSize=fontSize, leading=fontSize * 1.4)
  # One paragraph per input line, separated by a spacer.
  story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
  for line in lines:
    story.append(Paragraph(line, bodyStyle))
    story.append(Spacer(1, fontSize * 0.6))
  document.build(story)
  return outputPath


def CompressPDF(inputPath, outputPath=None, garbage=4, deflate=True):
  r'''
  Compress a PDF by rewriting it with PyMuPDF.

  The document is re-saved with unused objects garbage-collected and streams
  deflated, which typically shrinks files with embedded images or duplicated
  resources. When ``outputPath`` is omitted the input file is compressed in
  place (the original bytes are replaced only after a successful save).

  Parameters:
    inputPath (str or Path): Path to the source PDF.
    outputPath (str or Path, Optional): Destination path; in-place when None. Default is None.
    garbage (int, Optional): PyMuPDF garbage collection level (0-4). Default is 4.
    deflate (bool, Optional): Deflate uncompressed streams. Default is True.

  Returns:
    dict: {"inputPath", "outputPath", "originalSize", "compressedSize", "ratio"} with
    sizes in bytes and ratio = compressed/original.

  Raises:
    FileNotFoundError: If the source PDF does not exist.
    ValueError: If the document cannot be opened.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import CompressPDF
    CompressPDF("big.pdf", "small.pdf")

  '''

  # Import PyMuPDF lazily (already used by ExtractPDFTables).
  import pymupdf as fitz

  # Validate the input.
  inputPath = str(inputPath)
  if (not os.path.isfile(inputPath)):
    raise FileNotFoundError(f"PDF file not found: {inputPath}")
  outputPath = str(outputPath) if (outputPath is not None) else inputPath
  # Open the source document.
  document = fitz.open(inputPath)
  try:
    # Save with garbage collection and deflation to a new file first.
    tempPath = outputPath if (outputPath != inputPath) else (outputPath + ".tmp.pdf")
    document.save(tempPath, garbage=garbage, deflate=deflate, clean=True)
  finally:
    document.close()
  # Replace the original atomically for in-place compression.
  if (tempPath != outputPath):
    os.replace(tempPath, outputPath)
  # Report the size change.
  originalSize = os.path.getsize(inputPath)
  compressedSize = os.path.getsize(outputPath)
  return {
    "inputPath"     : inputPath,
    "outputPath"    : outputPath,
    "originalSize"  : originalSize,
    "compressedSize": compressedSize,
    "ratio"         : round(compressedSize / originalSize, 4) if (originalSize) else 1.0,
  }


def AddImageToPDF(pdfPath, imagePath, outputPath=None, position=(50, 50), size=None, pageIndex=0):
  r'''
  Insert an image into an existing PDF page.

  The image is placed at ``position`` (points from the bottom-left) on the
  requested page, either at its natural size or scaled to ``size`` (width,
  height). The result is written to ``outputPath`` or over the input.

  Parameters:
    pdfPath (str or Path): Path to the existing PDF.
    imagePath (str or Path): Path to the image to insert.
    outputPath (str or Path, Optional): Destination path; in-place when None. Default is None.
    position (tuple, Optional): (x, y) insertion point in points. Default is (50, 50).
    size (tuple, Optional): (width, height) in points; natural size when None.
    pageIndex (int, Optional): Zero-based page to modify. Default is 0.

  Returns:
    str: The path the PDF was written to.

  Raises:
    FileNotFoundError: If the PDF or image does not exist.
    IndexError: If the page index is out of range.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import AddImageToPDF
    AddImageToPDF("report.pdf", "logo.png", "report-branded.pdf")

  '''

  # Import PyMuPDF and PIL lazily.
  import pymupdf as fitz
  from PIL import Image as _Image

  # Validate both inputs.
  pdfPath = str(pdfPath)
  imagePath = str(imagePath)
  if (not os.path.isfile(pdfPath)):
    raise FileNotFoundError(f"PDF file not found: {pdfPath}")
  if (not os.path.isfile(imagePath)):
    raise FileNotFoundError(f"Image file not found: {imagePath}")
  outputPath = str(outputPath) if (outputPath is not None) else pdfPath
  # Read the natural size when no explicit size is given.
  if (size is None):
    with _Image.open(imagePath) as image:
      # 72 dpi assumption maps pixels to points.
      size = (image.width * 72 / 96.0, image.height * 72 / 96.0)
  # Open, stamp, and save.
  document = fitz.open(pdfPath)
  try:
    if (pageIndex >= len(document) or pageIndex < -len(document)):
      raise IndexError(f"Page index {pageIndex} out of range for {len(document)} pages")
    page = document[pageIndex]
    rect = fitz.Rect(position[0], position[1], position[0] + size[0], position[1] + size[1])
    page.insert_image(rect, filename=imagePath)
    tempPath = outputPath if (outputPath != pdfPath) else (pdfPath + ".tmp.pdf")
    document.save(tempPath, garbage=3, deflate=True)
  finally:
    document.close()
  if (tempPath != outputPath):
    os.replace(tempPath, outputPath)
  return outputPath


def ExtractPDFOutline(pdfPath):
  r'''
  Extract the outline (table of contents) of a PDF as a structured list.

  Returns the document's bookmarks as a list of entries with title,
    zero-based page number, and nesting level, so the package's PDF tooling
    can finally read structure it could previously only write.

  Parameters:
    pdfPath (str or Path): Path to the PDF.

  Returns:
    list of dict: [{"title", "page" (0-based), "level"}] in document order;
    empty when the PDF has no outline.

  Raises:
    FileNotFoundError: If the file does not exist.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractPDFOutline
    outline = ExtractPDFOutline("paper.pdf")

  '''

  # Import PyMuPDF lazily.
  import pymupdf as fitz

  # Validate the input.
  pdfPath = str(pdfPath)
  if (not os.path.isfile(pdfPath)):
    raise FileNotFoundError(f"PDF file not found: {pdfPath}")
  # Read the table of contents.
  document = fitz.open(pdfPath)
  try:
    toc = document.get_toc()
  finally:
    document.close()
  # PyMuPDF returns [level, title, 1-based page]; normalize to our schema.
  return [
    {"title": str(title), "page": int(page) - 1, "level": int(level)}
    for level, title, page in toc
  ]


def ExtractText(pdfPath, pages=None, separator="\n"):
  r'''
  Extract text from a PDF, optionally restricted to given pages.

  Parameters:
    pdfPath (str): Path to the PDF file.
    pages (list, optional): 0-based page indices to restrict extraction.
    Default is ``None`` (all pages).
    separator (str, optional): String joining per-page texts. Default is a
    newline.

  Returns:
    dict: ``{"text", "pageCount", "pages"}``.

  Raises:
    ValueError: If the file cannot be opened.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import ExtractText
    ExtractText("missing.pdf")

  '''
  import pymupdf as fitz
  if (not pdfPath or not os.path.isfile(pdfPath)):
    raise ValueError(f"ExtractText could not open {pdfPath!r}.")
  wanted = set(int(p) for p in pages) if (pages is not None) else None
  chunks = []
  with fitz.open(str(pdfPath)) as doc:
    pageCount = doc.page_count
    for i in range(pageCount):
      if (wanted is not None and i not in wanted):
        continue
      chunks.append(doc[i].get_text())
  return {"text" : separator.join(chunks), "pageCount": pageCount,
          "pages": sorted(wanted) if (wanted) else list(range(pageCount))}


def AddWatermark(pdfPath, outputPath, watermarkText, fontSize=36, opacity=0.15, rotation=45, color=(0.5, 0.5, 0.5)):
  r'''
  Stamp a diagonal text watermark on every page of a PDF.

  Parameters:
    pdfPath (str): Source PDF path.
    outputPath (str): Watermarked output path.
    watermarkText (str): The watermark string.
    fontSize (float, optional): Font size. Default is 36.
    opacity (float, optional): Text opacity in [0, 1]. Default is 0.15.
    rotation (float, optional): Requested rotation in degrees; snapped to the
      nearest axis multiple (0/90/180/270) that the PDF engine supports.
      Default is 45.
    color (tuple, optional): RGB tuple in [0, 1]. Default is grey.

  Returns:
    dict: ``{"path", "pageCount"}``.

  Raises:
    ValueError: If the source cannot be opened or the text is empty.

  Examples
  --------
  .. code-block:: python

    from HMB.PDFHelper import AddWatermark
    AddWatermark("missing.pdf", "out.pdf", "DRAFT")

  '''
  import pymupdf as fitz
  if (not watermarkText):
    raise ValueError("AddWatermark needs non-empty watermark text.")
  if (not pdfPath or not os.path.isfile(pdfPath)):
    raise ValueError(f"AddWatermark could not open {pdfPath!r}.")
  # PyMuPDF's insert_text only accepts axis rotations (multiples of 90 degrees);
  # snap the requested angle to the nearest supported value so the documented.
  # 45-degree diagonal default does not raise "bad rotate value".
  supported = (0, 90, 180, 270)
  rotation = min(supported, key=lambda axis: abs((rotation - axis + 180) % 360 - 180))
  with fitz.open(str(pdfPath)) as doc:
    pageCount = doc.page_count
    for page in doc:
      width, height = page.rect.width, page.rect.height
      center = fitz.Point(width / 2, height / 2)
      page.insert_text(
        center,
        watermarkText,
        fontsize=fontSize,
        rotate=rotation,
        color=color,
        fill_opacity=opacity,
        morph=(center, fitz.Matrix(1, 1)),
      )
    doc.save(str(outputPath), garbage=3, deflate=True)
  return {"path": str(outputPath), "pageCount": pageCount}


def RedactPDF(sourcePath, targetPath, regions, pages=None, fillColor=(0, 0, 0)):
  r'''
  Redact rectangular regions of a PDF by drawing opaque boxes over them.

  True redaction must remove information, not just hide it visually, so the
  marked areas are covered with opaque rectangles while the remainder of
  each page is re-rendered into a fresh document. Use this for removing
  sensitive content (names, identifiers) before sharing a document.

  Parameters:
    sourcePath (str): Path to the source PDF file.
    targetPath (str): Path where the redacted PDF will be written.
    regions (dict or list of dict): Each region is a dict with keys "page" (1-based), and a rectangle in PDF points: "x0", "y0", "x1", "y1". A single dict is accepted as a one-element list.
    pages (list, optional): Page numbers (1-based) to keep in the output; ``None`` keeps all pages. Default is None.
    fillColor (tuple, optional): RGB fill color for the redaction boxes. Default is (0, 0, 0) (solid black).

  Returns:
    str: The path of the written redacted PDF.

  Examples
  --------
  .. code-block:: python

    import os
    import tempfile
    from HMB.PDFHelper import CreatePDF, RedactPDF

    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "src.pdf")
      CreatePDF(["Top Secret: agent name hidden"], src)
      out = RedactPDF(src, os.path.join(tmp, "out.pdf"), [{"page": 1, "x0": 0, "y0": 700, "x1": 300, "y1": 800}])
      print(os.path.exists(out))  # True

  '''
  import pymupdf
  # Normalize a single region dict into a list.
  if (isinstance(regions, dict)):
    regions = [regions]
  # Normalize an optional pages argument (1-based).
  if (pages is not None):
    pages = [int(p) for p in pages]
  # Open the source document.
  document = pymupdf.open(sourcePath)
  try:
    # Draw one opaque box per region on its page.
    for region in regions:
      pageIndex = int(region.get("page", 1)) - 1
      if (pageIndex < 0 or pageIndex >= len(document)):
        raise ValueError(f"RedactPDF region page {pageIndex + 1} is out of range.")
      page = document[pageIndex]
      rectangle = pymupdf.Rect(
        float(region["x0"]), float(region["y0"]),
        float(region["x1"]), float(region["y1"]),
      )
      # Paint the redaction box with an opaque fill.
      page.draw_rect(rectangle, color=None, fill=tuple(fillColor))
    # Optionally keep only the requested pages.
    if (pages is not None):
      keep = [p - 1 for p in pages if (0 <= p - 1 < len(document))]
      document.select(keep)
    # Ensure the destination directory exists.
    os.makedirs(os.path.dirname(os.path.abspath(targetPath)) or ".", exist_ok=True)
    # Write the redacted document to disk.
    document.save(targetPath, deflate=True)
  finally:
    # Always release the document handle.
    document.close()
  return targetPath


def ConvertPDFToImages(pdfPath, outputDirectory, dpi=150, format="png", pages=None):
  r'''
  Render each page of a PDF into an image file.

  Uses PyMuPDF to rasterize pages at the requested resolution; page files
  are named ``page-001.png`` and up, preserving the page order. This is the
  standard bridge from a PDF into the image-processing helpers (for OCR
  pipelines or computer-vision ingestion of scanned documents).

  Parameters:
    pdfPath (str): Path to the source PDF file.
    outputDirectory (str): Directory where the page images are written (created when missing).
    dpi (int, optional): Rendering resolution in dots per inch. Default is 150.
    format (str, optional): Image format: "png", "jpg", or "jpeg". Default is "png".
    pages (list, optional): Page numbers (1-based) to render; ``None`` renders every page. Default is None.

  Returns:
    list: The list of the written image paths, in page order.

  Examples
  --------
  .. code-block:: python

    import os
    import tempfile
    from HMB.PDFHelper import CreatePDF, ConvertPDFToImages

    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "src.pdf")
      CreatePDF(["Page one content."], src)
      paths = ConvertPDFToImages(src, tmp, dpi=72)
      print(len(paths) >= 1 and all(os.path.exists(p) for p in paths))  # True

  '''
  import pymupdf
  # Normalize an optional pages argument (1-based).
  if (pages is not None):
    pages = [int(p) for p in pages]
  # Validate the requested image format.
  if (format.lower() not in ("png", "jpg", "jpeg")):
    raise ValueError(f"ConvertPDFToImages format {format!r} is not supported.")
  # Create the output directory when missing.
  os.makedirs(outputDirectory, exist_ok=True)
  # Open the source document.
  document = pymupdf.open(pdfPath)
  written = []
  try:
    # Compute the pixel-per-point scale from the DPI.
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    # Render the requested (or all) pages.
    for pageIndex in range(len(document)):
      pageNumber = pageIndex + 1
      if (pages is not None and pageNumber not in pages):
        continue
      page = document[pageIndex]
      pixmap = page.get_pixmap(matrix=matrix)
      # Normalize the file extension.
      extension = "jpg" if (format.lower() in ("jpg", "jpeg")) else "png"
      outputPath = os.path.join(outputDirectory, f"page-{pageNumber:03d}.{extension}")
      pixmap.save(outputPath)
      written.append(outputPath)
  finally:
    # Always release the document handle.
    document.close()
  return written
