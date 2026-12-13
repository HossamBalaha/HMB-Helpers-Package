r'''
Example: bilingual (English + Arabic) corpus analysis report (multi-helper).

A beginner's bilingual question: "My corpus mixes English and Arabic
documents - clean the Arabic properly, keep the English as-is, and report
topic-level statistics for both." This workflow chains FOUR helper modules:
route each document by script with ArabicTextHelper's IsArabic gate, clean
the Arabic branch through the full normalization chain, mine the English
branch with TextHelper's keyword and similarity machinery, and produce a
per-branch summary table with StatisticalAnalysisHelper. The audit: the
routing must send every document to its correct branch, the Arabic
normalization must collapse the planted variants, and the English branch's
top keyword must be a planted topical term. Run:
python -m HMB.Examples.Bilingual_Corpus_Report_Workflow
'''

# Import the numpy library.
import numpy as np
# Import the text helpers.
from HMB.TextHelper import TextHelper, ExtractKeywords
# Import the Arabic helpers.
from HMB.ArabicTextHelper import ArabicTextHelper
# Import the descriptive statistics helper.
from HMB.StatisticalAnalysisHelper import DescriptiveTable


# The bilingual corpus (3 English + 3 Arabic documents with planted topics).
CORPUS = [
  ("English", "The harbor authority expanded the container terminal this quarter. "
              "The terminal now handles larger cargo ships, and the harbor authority "
              "expects cargo volumes to double."),
  ("English", "Rail operators reported record cargo shipments this quarter. "
              "The new terminal connection reduced container dwell time, and "
              "operators expect further cargo growth."),
  ("English", "The city transit agency published its quarterly ridership report. "
              "Ridership rose across the metro, and the agency credited the new "
              "terminal station opening."),
  ("Arabic", "افتتحت هيئة النقل خط المترو الجديد في القاهرة، وقال المسؤولون إن خط "
             "المترو يخدم آلاف الركاب يوميًا ويقلل الازدحام المروري في القاهرة."),
  ("Arabic", "أعلنت هيئة النقل عن خطة لتوسيع خط المترو، مشيرة إلى أن الركاب في "
             "القاهرة يستفيدون من التوسعة، وإن الازدحام سينخفض كثيرًا."),
  ("Arabic", "قال خبراء النقل إن تشغيل خط المترو الجديد بين المحطات يخفف "
             "الازدحام، ويوصي الخبراء بتوسيع خدمات النقل للركاب."),
]


def Main():
  r'''Run the example end-to-end.'''
  # Instantiate the helpers.
  textHelper = TextHelper()
  # Instantiate the Arabic helper.
  arabicHelper = ArabicTextHelper()

  # Stage 1: route every document by its declared branch AND its measured script.
  routes = []
  # Iterate over the corpus.
  for declared, doc in CORPUS:
    # Measure the Arabic character ratio.
    ratio = arabicHelper.ArabicCharRatio(doc)
    # Route by ratio (>= 0.5 = Arabic branch).
    routed = "Arabic" if (ratio >= 0.5) else "English"
    # Record the routing.
    routes.append({"declared": declared, "measured": routed, "ratio": round(ratio, 3)})
  # Resolve the routing accuracy.
  routingCorrect = all((r["declared"] == r["measured"]) for r in routes)
  # Print the routing summary.
  print(f"Stage 1 - routed {len(routes)} documents: " + ", ".join(f"{r['declared']}({r['ratio']})" for r in routes))
  # Print the routing audit.
  print(f"  routing audit: {'PASS' if (routingCorrect) else 'FAIL'} (declared branch == measured branch)")

  # Stage 2: clean the Arabic branch through the full normalization chain.
  arabicDocs = [doc for (declared, doc) in CORPUS if (declared == "Arabic")]
  # Clean every Arabic document.
  arabicClean = [arabicHelper.CleanAndNormalize(doc) for doc in arabicDocs]
  # Verify the planted variant collapse (elongated + diacritized "مترو" forms).
  variants = ["مَــترو", "مترو", "مـترو"]
  # Normalize each variant.
  canon = [arabicHelper.NormalizeArabic(arabicHelper.RemoveDiacritics(v), removeElongation=True) for v in variants]
  # Resolve the equivalence flag.
  variantsCollapsed = (len(set(canon)) == 1)
  # Print the normalization result.
  print(f"Stage 2 - Arabic branch cleaned: {len(arabicClean)} docs; variant collapse {'verified' if (variantsCollapsed) else 'FAILED'} ({canon[0]!r})")

  # Stage 3: mine the English branch (keywords + similarity).
  englishDocs = [doc for (declared, doc) in CORPUS if (declared == "English")]
  # Join the English branch.
  englishJoined = "\n".join(englishDocs)
  # Extract the keywords.
  keywordRecord = ExtractKeywords(englishJoined, k=8, method="frequency")
  # Read the keyword payloads.
  keywordList = [entry["keyword"] for entry in keywordRecord["keywords"]]
  # Print the keywords.
  print(f"Stage 3 - English branch top keywords: {keywordList[:6]}")
  # Similarity structure of the English branch: every pair's cosine (off-diagonal).
  # Compute every pair directly (the helper scores one pair per call).
  pairSims = {(i, j): float(np.asarray(textHelper.CosineSimilarity(englishDocs[i], englishDocs[j]))[0, 1])
              for i in range(3) for j in range(3) if (i < j)}
  # Print the pair table.
  print(f"  English pair similarities: " + ", ".join(f"({i},{j})={s:.3f}" for (i, j), s in pairSims.items()) + " (0,1 share cargo/terminal; 2 is transit)")

  # Stage 4: per-branch summary statistics (word counts through the descriptive table).
  # Compute the word counts per document.
  arabicCounts = [len(arabicHelper.TokenizeArabic(d)) for d in arabicClean]
  # Compute the English word counts (CountWords; WordTokenize is sentence-level here).
  englishCounts = [textHelper.CountWords(d) for d in englishDocs]
  # Resolve the branch means (branches carry 3 documents each - below the
  # DescriptiveTable minimum of 4 observations, so the means are computed directly).
  arabicMean = float(np.mean(arabicCounts))
  # Compute the English mean.
  englishMean = float(np.mean(englishCounts))
  # Print the branch summary.
  print(f"Stage 4 - branch word counts: Arabic mean={arabicMean:.1f} (n={len(arabicCounts)}), English mean={englishMean:.1f} (n={len(englishCounts)})")

  # Audit: routing correct, Arabic variants collapsed, and the planted topical
  # vocabulary (cargo/terminal/metro) must dominate the English keyword ranking.
  topIsTopical = any(("cargo" in k or "metro" in k or "terminal" in k) for k in keywordList[:4])
  # The planted vocabulary must outrank the generic verbs.
  outranksGeneric = any(("cargo" in k or "terminal" in k) for k in keywordList[:3])
  # Aggregate the verdict.
  ok = routingCorrect and variantsCollapsed and topIsTopical and outranksGeneric
  # Print the final verdict.
  print(f"Bilingual corpus audit: {'PASS' if (ok) else 'FAIL'} (routing={routingCorrect}, variants collapsed={variantsCollapsed}, topical keywords rank={topIsTopical})")

  # Return the artifacts for inspection.
  return {"routes": routes, "keywordList": keywordList, "pairSims": pairSims, "ok": ok}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
