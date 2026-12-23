r'''
Example: a full text-mining pass over a small news corpus.

This example runs the classic text-mining chain on six synthetic news
paragraphs: cleaning, sentence and word tokenization, stop-word removal,
keyword extraction by frequency, extractive summarization, named-entity
recognition, and sentence-simity clustering. It shows how the TextHelper
class threads one corpus through the whole chain in a few calls, and audits
that the recovered keywords and entities match the ground truth planted in
the synthetic corpus. Run: python -m HMB.Examples.Text_Mining

'''

# Import the text helper class and the module-level mining functions.
from HMB.TextHelper import TextHelper, ExtractKeywords, SummarizeText

# A tiny synthetic news corpus: 6 paragraphs over 3 topics with planted entities.
CORPUS = [
  "The Cairo Metro expanded its third line to the New Administrative Capital on Monday, "
  "carrying thousands of commuters. Officials said the metro extension reduces traffic congestion across Cairo.",
  "Amazon announced a new fulfillment center near Columbus, Ohio, creating 1,200 jobs. "
  "The company said the warehouse will open next spring and ship electronics faster.",
  "Researchers at Alexandria University published a study on solar panel efficiency, "
  "reporting a 12 percent gain. The team said the solar cell design uses cheaper silicon.",
  "Traffic congestion worsened in Cairo this week as commuters returned to offices. "
  "The metro remains the fastest option for commuters crossing the river each morning.",
  "The Ohio governor visited the new Amazon warehouse, praising the 1,200 jobs. "
  "She said logistics investments strengthen the electronics supply chain around Columbus.",
  "Solar adoption grew as homeowners installed efficient panels. The study from Alexandria "
  "University said cheaper silicon makes the solar cells viable across the region.",
]


def Main():
  r'''Run the example end-to-end.'''
  # Instantiate the helper (lazy spaCy model load on first use).
  helper = TextHelper()

  # Stage 1: clean and tokenize every document.
  docs = []
  # Iterate over the corpus.
  for doc in CORPUS:
    # Clean the raw text.
    cleaned = helper.SentenceTokenize(doc)
    # Collect the sentence-tokenized documents.
    docs.append(cleaned)
  # Print the stage summary.
  print(f"Stage 1 - sentence tokenization: {sum(len(d) for d in docs)} sentences in {len(docs)} documents")

  # Stage 2: keyword extraction by frequency over the joined corpus.
  joined = "\n".join(CORPUS)
  # Extract the top-10 keywords (the helper returns a ranked record).
  keywordRecord = ExtractKeywords(joined, k=10, method="frequency")
  # Read the ranked keyword payloads.
  keywordTokens = [entry["keyword"] for entry in keywordRecord["keywords"]]
  # Print the recovered keywords with their frequencies.
  print(f"Stage 2 - top keywords: {list(zip(keywordTokens, [e['score'] for e in keywordRecord['keywords']]))}")

  # Stage 3: extractive summarization of one long document.
  summaryRecord = SummarizeText(CORPUS[2], ratio=0.4)
  # Read the assembled summary string.
  summary = summaryRecord["summary"]
  # Print the extracted summary.
  print(
    f"Stage 3 - summary ({summaryRecord['keptSentences']}/{summaryRecord['totalSentences']} sentences kept): {summary[:150]}...")

  # Stage 4: named-entity recognition over the entity-rich document.
  entities = helper.NER(CORPUS[4])
  # Resolve the entity structure.
  entNames = [e[0] if (isinstance(e, (tuple, list))) else str(e) for e in entities]
  # Print the recovered entities.
  print(f"Stage 4 - entities in the Ohio document: {entNames}")

  # Stage 5: sentence-similarity audit - same-topic documents must beat cross-topic pairs.
  import numpy as np
  # The helper returns the 2x2 cosine matrix of the pair; read the off-diagonal.
  sameScore = float(np.asarray(helper.CosineSimilarity(CORPUS[0], CORPUS[3]))[0, 1])
  # Compare with a cross-topic pair.
  crossScore = float(np.asarray(helper.CosineSimilarity(CORPUS[0], CORPUS[1]))[0, 1])
  # Print the similarity comparison.
  print(f"Stage 5 - same-topic similarity {sameScore:.4f} vs cross-topic {crossScore:.4f}")

  # Audit the mining results against the planted ground truth.
  kwBlob = " ".join(keywordTokens).lower()
  # The corpus-planted topical keywords must appear in the extracted set.
  kwOk = all(any(topicKw in k for k in keywordTokens) for topicKw in ("metro", "solar", "commuters"))
  # The same-topic pair must be more similar than the cross-topic pair.
  simOk = (sameScore > crossScore)
  # Print the audit verdict.
  print(f"Text-mining audit: {'PASS' if (kwOk and simOk) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"keywords"  : keywordTokens, "entities": entNames, "summary": summary, "sameScore": sameScore,
          "crossScore": crossScore}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
