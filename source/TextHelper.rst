TextHelper Module
=================

Helper functions and classes for text processing: cleaning and normalization, grammar
correction, summarization, keyword extraction, readability, language-script detection,
dates and n-grams, and the NLP resource setup (NLTK corpora and spaCy models) the text
suite depends on.

NLP resource setup
------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Helper
     - What it does
   * - ``DownloadNLTKPackages``
     - Fetch and verify the NLTK corpora the text helpers rely on (punkt, stopwords, wordnet, ...).
   * - ``NLTKFindDownload``
     - Find and download a single named NLTK resource if it is not already available.
   * - ``LoadEnglishModelSpacy``
     - Load a cached spaCy English pipeline (``en_core_web_sm`` by default) once per process.

Processing tour
---------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Helper
     - What it does
   * - ``CleanText``
     - One-stop normalization: contractions, lemmatization, stop words, casing, and optional
       non-English word filtering.
   * - ``HuggingFaceTextSummarizer``
     - Pipeline-backed abstractive summarization with device selection and input chunking.
   * - ``CorrectGrammar`` / ``ApplyLanguageToolCorrections``
     - Grammar repair with masked-likelihood rescoring of candidate corrections.
   * - ``CalculateReadability`` / ``DetectLanguageScript``
     - Readability scores and script identification for corpus triage.
   * - ``ExtractKeywords`` / ``SummarizeText`` / ``ExtractDates`` / ``GetNGrams``
     - Frequency/YAKE keywords, extractive summaries, date parsing, and n-gram building.

Pipeline overview
-----------------

.. mermaid::

   flowchart LR
     S["DownloadNLTKPackages<br/>+ LoadEnglishModelSpacy"] --> C["CleanText<br/>normalize"]
     C --> G["CorrectGrammar<br/>language-tool + masking"]
     G --> A["Analysis<br/>readability, keywords, dates, n-grams"]
     C --> SU["HuggingFaceTextSummarizer<br/>abstractive summaries"]

.. automodule:: HMB.TextHelper
   :members:
   :undoc-members:
   :show-inheritance:
