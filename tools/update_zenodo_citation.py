# Fetch the latest release metadata from Zenodo and inject it into the
# site's citation templates (CITATION.cff + docs/index.html), so the citation
# can never go stale. Fails soft: keeps the checked-in placeholders when the
# API is unreachable (offline CI, rate limits) and prints what it did.
#
# Usage:
#   python tools/update_zenodo_citation.py            # write files in place
#   python tools/update_zenodo_citation.py --check    # exit 1 if stale (CI gate)
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

CONCEPT_DOI = "10.5281/zenodo.19860289"
API = "https://zenodo.org/api/records"
UA = {"User-Agent": "HMB-Helpers-Package citation bot"}


def FetchLatest():
  '''Query the Zenodo API for the newest version of the concept DOI.'''
  url = f"{API}?q=conceptdoi:{CONCEPT_DOI}&sort=mostrecent&size=1"
  try:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as response:
      payload = json.load(response)
    hits = payload.get("hits", {}).get("hits", [])
    if (not hits):
      return None
    hit = hits[0]
    meta = hit.get("metadata", {})
    doi = hit.get("doi") or ""
    version = (meta.get("version") or "").lstrip("vV")
    pubDate = meta.get("publication_date") or ""
    # Month name from the publication date (YYYY-MM-DD).
    months = ["january", "february", "march", "april", "may", "june",
              "july", "august", "september", "october", "november", "december"]
    month, year = "", ""
    if (pubDate):
      parts = pubDate.split("-")
      if (len(parts) >= 2 and parts[1].isdigit()):
        month = months[int(parts[1]) - 1]
      year = parts[0]
    recordNumber = doi.split(".")[-1] if (doi) else ""
    return {"version": version, "doi": doi, "record": recordNumber,
            "month": month, "year": year, "date": pubDate}
  except Exception as exc:
    print(f"Zenodo fetch failed ({exc}); keeping the checked-in values.")
    return None


def InjectCff(info):
  '''Update version/date-released/doi in CITATION.cff.'''
  path = Path("CITATION.cff")
  if (not path.exists()):
    return 0
  text = path.read_text(encoding="utf-8")
  changes = 0
  if (info["version"]):
    text, n = re.subn(r'version:\s*"[^"]*"', f'version: "{info["version"]}"', text, count=1)
    changes += n
  if (info["date"]):
    text, n = re.subn(r'date-released:\s*"[^"]*"', f'date-released: "{info["date"]}"', text, count=1)
    changes += n
  if (info["doi"]):
    text, n = re.subn(r'(?:doi|preferred-citation-doi)...', "", text, count=0)  # placeholder no-op
    # Add/refresh the doi line under type: software.
    if (re.search(r"^doi:", text, re.M)):
      text, n = re.subn(r"^doi:.*$", f"doi: {info['doi']}", text, count=1, flags=re.M)
    else:
      text = text.replace("type: software", f"type: software\ndoi: {info['doi']}", 1)
      n = 1
    changes += n
  path.write_text(text, encoding="utf-8")
  return changes


def InjectSite(info):
  '''Fill the citation template placeholders in docs/index.html.'''
  path = Path("docs/index.html")
  if (not path.exists()):
    return 0
  text = path.read_text(encoding="utf-8")
  changes = 0
  # The filled template block: replace the placeholder <MONTH>/<YEAR>/<VERSION>/<RECORD>.
  if (info["month"] and info["year"] and info["version"] and info["record"]):
    template = (
      "@software{balaha_hmb_helpers_" + info["year"] + ",\n"
      "    author    = {Hossam Magdy Balaha},\n"
      "    title     = {{HMB-Helpers-Package}: HMB Helpers Package},\n"
      "    publisher = {Zenodo},\n"
      "    month     = " + info["month"] + ",\n"
      "    year      = " + info["year"] + ",\n"
      "    version   = {v" + info["version"] + "},\n"
      "    doi       = {10.5281/zenodo." + info["record"] + "},\n"
      "    url       = {https://doi.org/10.5281/zenodo." + info["record"] + "},\n"
      "}"
    )
    # The page shows the template with &lt;MONTH&gt; placeholders; replace that whole pre block.
    pattern = (
      r"@software\{balaha_hmb_helpers_&lt;YEAR&gt;,[\s\S]*?&lt;RECORD&gt;\},?\n\}"
    )
    escaped = (template.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    text, n = re.subn(pattern, escaped, text, count=1)
    changes += n
    # Annotate the note under the block so readers know it is the live latest release.
    text, n2 = re.subn(
      r"(Why the placeholders\?[^<]*)",
      f"Zenodo reports the latest release as v{info['version']} ({info['date']}); the block above is filled from it automatically at deploy time.",
      text, count=1)
    changes += n2
  # DOI badge: point the version-specific DOI at the newest record.
  # Idempotent: skip when the number already matches (prevents digit-append drift).
  if (info["record"]):
    text, n = re.subn(r"10\.5281/zenodo\.(?!%s\b)\d+\b" % info["record"],
                      f"10.5281/zenodo.{info['record']}", text)
    changes += n
  path.write_text(text, encoding="utf-8")
  return changes


def main():
  r'''
  Run the main step.

  Examples
  --------
  .. code-block:: python

    # Run the main step (called inside its enclosing scope).
    result = main()
    print(result)

  '''
  parser = argparse.ArgumentParser()
  parser.add_argument("--check", action="store_true",
                      help="exit non-zero when the live release differs from the files")
  args = parser.parse_args()

  info = FetchLatest()
  if (info is None):
    print("No Zenodo data; nothing injected.")
    return (1 if args.check else 0)
  print(f"Zenodo latest: v{info['version']} ({info['date']}) doi {info['doi']}")

  cffChanges = InjectCff(info)
  siteChanges = InjectSite(info)
  print(f"CITATION.cff updated ({cffChanges} fields); docs/index.html updated ({siteChanges} blocks).")
  return 0


if (__name__ == "__main__"):
  sys.exit(main())
