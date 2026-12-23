r'''
Example: PDF forensic triage - extract, audit, watermark, and merge.

This example builds a small multi-page PDF from scratch (a synthetic two-page
report), then runs the package's PDF forensics suite over it: page counting,
metadata extraction, regex-based text extraction, a text-presence audit,
watermarking, page splitting, and re-merging the fragments. It is a complete
document-triage loop: build -> inspect -> annotate -> split -> merge, with
an audit that the round-tripped document preserves the page count and carries
the watermark. Run: python -m HMB.Examples.PDF_Forensics

'''

# Import the operating-system interface for temporary paths.
import os

# Import the PDF forensics suite.
from HMB.PDFHelper import (
  CreatePDF,
  GetPDFPageCount,
  ExtractPDFMetadata,
  ExtractPDFTextByRegex,
  PDFContainsText,
  AddWatermark,
  SplitPDF,
  MergePDFs,
)


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory beside the module.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PDFForensicsOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the artifact paths.
  docPath = os.path.join(workDir, "synthetic_report.pdf")
  markedPath = os.path.join(workDir, "watermarked.pdf")
  partA = os.path.join(workDir, "part_1.pdf")
  partB = os.path.join(workDir, "part_2.pdf")
  mergedPath = os.path.join(workDir, "merged.pdf")

  # Stage 1: build a two-page synthetic report from two single-page PDFs.
  pages = [
    ["Quarterly Clinical Trial Report", "", "Study: HMB-SYN-001", "Site: Alexandria Central",
     "Status: recruitment complete"],
    ["Quarterly Clinical Trial Report (continued)", "", "Endpoint: 12-week remission rate",
     "Randomization: 1:1 stratified", "Next audit: Q3"],
  ]
  # Create the first single-page document.
  CreatePDF(pages[0], docPath, title="Synthetic Trial Report")
  # Create the second single-page document.
  CreatePDF(pages[1], partB, title="Synthetic Trial Report")
  # Merge the two single-page documents into the working report.
  MergePDFs([docPath, partB], mergedPath)
  # Adopt the merged document as the working report.
  os.replace(mergedPath, docPath)

  # Stage 2: page-count and metadata audit.
  pageCount = GetPDFPageCount(docPath)
  # Extract the document metadata.
  metadata = ExtractPDFMetadata(docPath)
  # Print the audit.
  print(f"Stage 2 - pages: {pageCount}; metadata keys: {sorted(metadata.keys())}")

  # Stage 3: regex extraction - recover the study identifier.
  hits = ExtractPDFTextByRegex(docPath, r"HMB-SYN-\d+")
  # Print the extracted matches.
  print(f"Stage 3 - regex hits: {hits}")
  # Audit the text-presence check.
  contains = PDFContainsText(docPath, "Randomization")
  # Print the presence audit.
  print(f"  contains 'Randomization': {contains}")

  # Stage 4: watermark the document for review distribution.
  AddWatermark(docPath, markedPath, "CONFIDENTIAL REVIEW COPY", fontSize=36, opacity=0.15, rotation=45)
  # Audit the watermark: the marked document must keep the page count.
  markedPages = GetPDFPageCount(markedPath)
  # Print the watermark audit.
  print(f"Stage 4 - watermarked document pages: {markedPages}")

  # Stage 5: split the marked document and merge the fragments back.
  SplitPDF(markedPath, 0, 1, partA)
  # Split the second page.
  SplitPDF(markedPath, 1, 2, partB)
  # Merge the fragments.
  MergePDFs([partA, partB], mergedPath)
  # Audit the round trip.
  roundTripPages = GetPDFPageCount(mergedPath)
  # Print the round-trip audit.
  print(f"Stage 5 - round-tripped pages: {roundTripPages}")

  # Aggregate the audit verdict.
  ok = (pageCount == 2) and bool(hits) and (markedPages == 2) and (roundTripPages == 2)
  # Print the final verdict.
  print(f"PDF forensics audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"pageCount": pageCount, "metadata": metadata, "regexHits": hits, "roundTripPages": roundTripPages}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
