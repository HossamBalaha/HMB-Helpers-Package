r'''
Example: cleaning and mining a small Arabic-language corpus.

This example runs the Arabic-specific normalization chain over a tiny news
corpus written in Modern Standard Arabic: regex pre-processing, diacritics
and punctuation removal, hamza/elongation normalization, Arabic-to-English
digit conversion, stop-word removal, and light stemming. It then audits the
chain: diacritized/elongated variants must normalize to the same clean form,
and the Arabic character ratio of the cleaned corpus must stay high. Run:
python -m HMB.Examples.Arabic_Corpus

'''

# Import the Arabic text helper.
from HMB.ArabicTextHelper import ArabicTextHelper

# A tiny synthetic Arabic news corpus (transport and health topics).
CORPUS = [
  "افتتحت هيئة النقل في القاهرة خط مترو الأنفاق الجديد الذي يقلّل الازدحام المروري بشكل كبير.",
  "قال مسؤولو هيئة النقل إن خط المترو الجديد يخدم مئات الآلاف من الركاب يوميًا في القاهرة.",
  "أعلنت وزارة الصحة عن حملة توعية بالتغذية السليمة للحد من أمراض القلب والسكري بين المواطنين.",
  "أشار الأطباء إلى أن التغذية السليمة والرياضة اليومية تقلّل خطر الإصابة بأمراض القلب.",
  "شهدت شوارع القاهرة ازدحامًا مروريًا خفيفًا بعد تشغيل خط المترو الجديد بين المحطات.",
  "أوصى خبراء الصحة بالمشي اليومي والتغذية السليمة لتحسين صحة القلب والوقاية من السكري.",
]


def Main():
  r'''Run the example end-to-end.'''
  # Instantiate the Arabic helper.
  helper = ArabicTextHelper()

  # Stage 1: clean and normalize every document through the full chain.
  cleaned = []
  # Iterate over the raw corpus.
  for doc in CORPUS:
    # Run the combined cleaning + normalization chain.
    clean = helper.CleanAndNormalize(doc)
    # Collect the cleaned documents.
    cleaned.append(clean)
  # Print the stage summary.
  print(f"Stage 1 - cleaned {len(cleaned)} documents")

  # Stage 2: language audit - the cleaned corpus must stay Arabic.
  ratios = [helper.ArabicCharRatio(doc) for doc in cleaned]
  # Print the per-document Arabic ratios.
  print(f"Stage 2 - Arabic character ratios: {[round(r, 3) for r in ratios]}")
  # Resolve the language check flag.
  allArabic = all(r > 0.7 for r in ratios)
  # Print the language audit.
  print(f"  language audit: {'PASS' if (allArabic) else 'FAIL'}")

  # Stage 3: normalization equivalence - diacritized and elongated variants
  # of the same word must collapse to one canonical form.
  variants = ["مُدُن", "مدن", "مــدن", "مــــــدن"]
  # Normalize each variant through the diacritics strip + normalization chain.
  canon = [helper.NormalizeArabic(helper.RemoveDiacritics(v), removeElongation=True) for v in variants]
  # Print the canonical forms.
  print(f"Stage 3 - canonical forms: {canon}")
  # Resolve the equivalence flag.
  equivalent = (len(set(canon)) == 1)
  # Print the equivalence audit.
  print(f"  normalization audit: {'PASS' if (equivalent) else 'FAIL'}")

  # Stage 4: digits audit - Arabic-Indic digits must convert to ASCII.
  arabicDigits = "العدد ١٢٣٤ ونسبة ٥٦٪"
  # Convert the digits.
  converted = helper.ArabicToEnglishNumbers(arabicDigits)
  # Print the converted string.
  print(f"Stage 4 - digit conversion: {arabicDigits!r} -> {converted!r}")
  # Resolve the digit flag.
  digitsOk = ("1234" in converted) and ("56" in converted)
  # Print the digit audit.
  print(f"  digit audit: {'PASS' if (digitsOk) else 'FAIL'}")

  # Stage 5: stop-word removal and stemming over the first document.
  tokens = helper.TokenizeArabic(cleaned[0])
  # Remove the Arabic stop-words (the helper consumes a list of documents).
  kept = helper.ArabicStopwordsRemovalPreprocessing([cleaned[0]])[0]
  # Print the token counts before/after.
  print(f"Stage 5 - stop-word removal: {len(tokens)} -> {len(kept.split())} tokens")
  # Resolve the content-word flag.
  stopsOk = (0 < len(kept.split()) < len(tokens))
  # Print the stop-word audit.
  print(f"  stop-word audit: {'PASS' if (stopsOk) else 'FAIL'}")

  # Aggregate the audit verdict.
  ok = (allArabic and equivalent and digitsOk and stopsOk)
  # Print the final verdict.
  print(f"Arabic corpus audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"cleaned": cleaned, "ratios": ratios, "canon": canon, "converted": converted}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
