# Build docs/assets/data/search-index.js: the JSON index powering the site's
# API search modal (symbol, signature, summary, parameters, returns, example).
# Run by the gh-pages workflow on every deploy, so the site always matches the code.
# Generate docs/assets/data/search-index.js: a JSON index of every public symbol
# in the HMB package with its signature, docstring summary, parameters, returns,
# and the runnable Examples code — the payload for the site's search modal.
import ast
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
HMB_DIR = os.path.join(ROOT, "HMB")
OUT_PATH = os.path.join(ROOT, "docs", "assets", "data", "search-index.js")
RTD_BASE = "https://hmb-helpers-package.readthedocs.io/en/latest"


def SplitDocstring(doc):
  '''Split a docstring into (summary, parameters, returns, example) blocks.'''
  if (doc is None):
    return "", [], "", ""
  text = doc.strip()
  # Summary: up to the first section header or blank line run.
  summary = ""
  m = re.match(r"(.*?)(?=\n\n|\n\s*(?:Parameters|Returns|Raises|Examples|Note|References|See Also|..)|\Z)", text, re.S)
  if (m):
    summary = " ".join(m.group(1).split())
  # Parameters block.
  params = []
  pm = re.search(r"Parameters:\s*\n((?:[ \t]+[^\n]*\n)+)", text)
  if (pm):
    block = pm.group(1)
    current = None
    for line in block.splitlines():
      if (not line.strip()):
        continue
      m2 = re.match(r"([ \t]+)(\w+)\s*(?:\(([^)]*)\))?\s*:?\s*(.*)", line)
      if (m2 and line[:len(m2.group(1))] == m2.group(1) and m2.group(1).count(" ") % 2 == 0):
        if (current):
          params.append(current)
        current = {"name": m2.group(2), "type": m2.group(3) or "", "desc": m2.group(4).strip()}
      elif (current):
        current["desc"] += " " + line.strip()
    if (current):
      params.append(current)
  # Returns block (first line(s) until next header).
  returns = ""
  rm = re.search(r"Returns:\s*\n((?:[ \t]+[^\n]*\n?)+)", text)
  if (rm):
    returns = " ".join(rm.group(1).split())[:260]
  # Examples block (the code inside .. code-block:: python).
  # Line-based extraction: code lines are blank or >=2-space indented; a
  # section header (0-2 indented, non-blank) ends the block.
  example = ""
  lines = text.splitlines()
  startIdx = next((i for i, l in enumerate(lines) if ".. code-block:: python" in l), None)
  if (startIdx is not None):
    block = []
    for l in lines[startIdx + 1:]:
      if (l.strip() == ""):
        block.append("")
        continue
      if (l.startswith("  ") or l.startswith("\t") or l.lstrip().startswith("#")):
        block.append(l)
        continue
      break
    while block and block[-1] == "":
      block.pop()
    raw = "\n".join(block)
    indents = [len(l) - len(l.lstrip()) for l in raw.splitlines() if l.strip()]
    cut = min(indents) if indents else 0
    example = "\n".join(l[cut:] if (len(l) >= cut) else "" for l in raw.splitlines()).strip()
  else:
    # Legacy 'Examples:' plain paragraphs (pre-unification leftovers).
    em2 = re.search(r"Examples:\s*\n((?:[ \t]+[^\n]*\n?)+)", text)
    if (em2):
      example = " ".join(em2.group(1).split())[:400]
  return summary, params, returns[:400], example[:1400]


def BuildIndex():
  r'''
  Run the build index step.

  Examples
  --------
  .. code-block:: python

    # Run the build index step (called inside its enclosing scope).
    result = BuildIndex()
    print(result)

  '''
  records = []
  for fname in sorted(os.listdir(HMB_DIR)):
    if (not fname.endswith(".py") or fname in ("__init__.py", "version.py")):
      continue
    module = fname[:-3]
    src = open(os.path.join(HMB_DIR, fname), encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
      kind = None
      if (isinstance(node, ast.FunctionDef) and not node.name.startswith("_")):
        kind = "function"
      elif (isinstance(node, ast.ClassDef) and not node.name.startswith("_")):
        kind = "class"
      elif (isinstance(node, ast.Assign)):
        for t in node.targets:
          if (isinstance(t, ast.Name) and t.id.isupper() and not t.id.startswith("_")):
            constDoc = None
            if (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
              constDoc = node.value.value
            records.append({
              "symbol": t.id, "module": module, "kind": "constant", "file": f"HMB/{fname}",
              "signature": t.id,
              "url": f"{RTD_BASE}/{module}.html",
              "summary": " ".join((constDoc or "").split())[:300],
              "params": [], "returns": "", "example": "",
            })
      if (kind is None):
        continue
      doc = ast.get_docstring(node)
      summary, params, returns, example = SplitDocstring(doc)
      # Signature line.
      if (kind == "class"):
        sig = f"class {node.name}"
        try:
          bases = [ast.unparse(b) for b in node.bases if ast.unparse(b) != "object"]
          if (bases):
            sig += "(" + ", ".join(bases) + ")"
        except Exception:
          pass
      else:
        args = []
        defaults = {}
        for d in node.args.defaults:
          defaults[None] = None
        try:
          argList = [a.arg for a in node.args.args]
          kwonly = [a.arg for a in node.args.kwonlyargs]
          sig = f"{node.name}({', '.join(argList + ['*' + k for k in kwonly])})"
        except Exception:
          sig = f"{node.name}(...)"
      records.append({
        "symbol": node.name, "module": module, "kind": kind, "file": f"HMB/{fname}",
        "signature": sig,
        "url": f"{RTD_BASE}/{module}.html#{module}.{node.name}" if kind == "function" else f"{RTD_BASE}/{module}.html",
        "summary": summary, "params": params, "returns": returns, "example": example,
      })
  return records


records = BuildIndex()
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
payload = "window.HmbSearchIndex = " + json.dumps(records, ensure_ascii=False, separators=(",", ":")) + ";\n"
open(OUT_PATH, "w", encoding="utf-8").write(payload)
withExample = sum(1 for r in records if r["example"])
withParams = sum(1 for r in records if r["params"])
withReturns = sum(1 for r in records if r["returns"])
print(f"records: {len(records)} | with example: {withExample} | with params: {withParams} | with returns: {withReturns}")
print(f"file: {OUT_PATH} ({os.path.getsize(OUT_PATH)} bytes)")
