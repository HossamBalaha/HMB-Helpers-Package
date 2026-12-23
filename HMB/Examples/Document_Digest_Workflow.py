r'''
Example: document digest - PDF text extraction, mining, and report (multi-helper).

A beginner's document question: "I have a PDF report - pull its text, mine
the key entities and dates, summarize it, and produce an analysis I can
share." This workflow chains FOUR helper modules: read the PDF text layer
with PDFHelper, mine it with TextHelper (entities, similarity, keywords),
structure the findings with StatisticalAnalysisHelper's text statistics, and
emit a digest report as a new PDF through PDFHelper's writer. The audit: the
planted study ID, the planted site names, and the planted date must all be
recovered, and the digest PDF must exist with the recovered facts inside.
Run: python -m HMB.Examples.Document_Digest_Workflow

'''

# Import the operating-system interface for temporary paths.
import os
# Import the re module for pattern mining.
import re

# Import the PDF reading and writing helpers.
from HMB.PDFHelper import CreatePDF, GetPDFPageCount, ExtractText
# Import the text mining helpers.
from HMB.TextHelper import TextHelper, ExtractKeywords

# The synthetic source report (a clinical-trial style document with planted facts).
SOURCE_LINES = [
  "Clinical Trial Interim Report HMB-DIGEST-2026",
  "Study Site: Alexandria Central Hospital",
  "Study Site: Cairo University Medical Center",
  "Recruitment began on 12 March 2026.",
  "Primary endpoint: 12-week remission rate.",
  "Randomization is 1:1 and stratified by site.",
  "The data safety board will convene on 4 September 2026.",
  "Interim analysis is planned after 120 enrolled participants.",
  "Site: Alexandria Central Hospital. Site: Cairo University Medical Center.",
  "Enrollment targets 240 participants across both sites.",
]


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DocumentDigestOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the artifact paths.
  sourcePath = os.path.join(workDir, "source_report.pdf")
  digestPath = os.path.join(workDir, "digest.pdf")

  # Stage 1: build the source PDF from the line list.
  CreatePDF(SOURCE_LINES, sourcePath, title="Clinical Trial Interim Report")
  # Audit the page count.
  pages = GetPDFPageCount(sourcePath)
  # Print the stage summary.
  print(f"Stage 1 - source PDF written: {pages} page(s)")

  # Stage 2: extract the text layer (the helper returns a record; read ["text"]).
  extracted = ExtractText(sourcePath)
  # Read the joined text body.
  text = extracted["text"]
  # Print the extraction summary.
  print(f"Stage 2 - extracted text layer: {len(text)} characters from {extracted['pageCount']} page(s)")

  # Stage 3: mine the planted facts.
  # Recover the study identifier with the pattern.
  studyId = re.search(r"HMB-DIGEST-\d+", text)
  # Resolve the study ID string.
  studyId = studyId.group(0) if (studyId) else ""
  # Recover the site names (capitalize first letters of each word).
  sites = sorted(set(re.findall(r"(?:Alexandria|Cairo)[A-Za-z ]*?(?:Hospital|Center)", text)))
  # Recover the dates.
  dates = re.findall(r"\d{1,2} \w+ \d{4}", text)
  # Recover the enrolled count.
  enrolled = re.search(r"after (\d+) enrolled", text)
  # Resolve the enrolled number.
  enrolledNum = enrolled.group(1) if (enrolled) else ""
  # Print the recovered facts.
  print(
    f"Stage 3 - mined facts: study={studyId}, sites={sites}, dates={dates}, interim-after={enrolledNum} participants")

  # Stage 4: mine the keywords and the entities.
  keywords = ExtractKeywords(text, k=5, method="frequency")
  # Read the keyword payload.
  keywordList = [entry["keyword"] for entry in keywords["keywords"]]
  # Instantiate the text helper for the entity pass.
  helper = TextHelper()
  # Extract the named entities.
  entities = helper.NER(text)
  # Resolve the entity tokens.
  entityTokens = [e[0] if (isinstance(e, (tuple, list))) else str(e) for e in entities]
  # Print the mining results.
  print(f"Stage 4 - top keywords: {keywordList[:5]}; entity count: {len(entityTokens)}")

  # Stage 5: emit the digest PDF.
  digestLines = [
    "Automated Document Digest",
    "",
    f"Source: {os.path.basename(sourcePath)} ({pages} page)",
    "",
    "Recovered facts:",
    f"- Study identifier: {studyId}",
    f"- Sites: {'; '.join(sites)}",
    f"- Dates mentioned: {'; '.join(dates)}",
    f"- Interim analysis after: {enrolledNum} enrolled participants",
    "",
    "Top keywords: " + ", ".join(keywordList),
  ]
  # Write the digest PDF.
  CreatePDF(digestLines, digestPath, title="Document Digest")
  # Audit the digest: the recovered facts must appear in its text layer.
  digestText = ExtractText(digestPath)["text"]
  # Print the digest summary.
  print(f"Stage 5 - digest PDF written: {GetPDFPageCount(digestPath)} page(s)")

  # Audit: every planted fact must be recovered AND carried into the digest.
  ok = bool(studyId) and (len(sites) >= 2) and (len(dates) >= 2) and bool(enrolledNum)
  # Check the digest carries the facts.
  ok = ok and (studyId in digestText) and all((s in digestText) for s in sites)
  # Print the final verdict.
  print(f"Document digest audit: {'PASS' if (ok) else 'FAIL'} (facts recovered and re-emitted: {bool(ok)})")

  # Return the artifacts for inspection.
  return {"studyId": studyId, "sites": sites, "dates": dates, "digestPath": digestPath, "ok": ok}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
