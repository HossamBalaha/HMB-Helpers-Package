# Changelog

All notable changes to the **HMB Helpers Package** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] - 2026-12-23

### Changed

- **`HMB.Utils` reorganized into topical helper modules (the general-utility split)**: every function and class
  that remained in `HMB.Utils` moved to a single canonical home — the console family (`fprint`, `SetVerbosity`,
  `GetVerbosity`, `SafeCall`, `Logger`) lives in the new `HMB.LoggingHelper`; the path family (`EnsureDirectory`,
  `ListFiles`, `GetDirectorySize`, `GetUniquePath`, `SanitizeFileName`, `FormatBytes`, `ParseSizeString`,
  `DownloadFile`, `FindDuplicates`) lives in the new `HMB.FileSystemHelper`; the numeric family (`SafeTrapz`,
  `Clamp`, `Rescale`, `NormalizeList`, `SafeDivide`, `IsClose`, `RoundToSignificantFigures`, `MovingAverage`)
  lives in the new `HMB.NumericHelper`; the container family (`IsIterable`, `ChunkIterable`, `Flatten`,
  `DeepMergeDicts`) lives in the new `HMB.CollectionsHelper`; and the time family (`GetTimestamp`,
  `TimerContext`, `TimeIt`, `Retry`, `RetryCall`, `FormatTimeDelta`) lives in the new `HMB.TimingHelper`.
  The string utilities (`ConvertToCamelCase`, `Slugify`, `TruncateText`, `NormalizeUnicode`) joined
  `HMB.StringsHelper`, the identifier pair (`GenerateRandomString`, `GetUUID`) joined
  `HMB.SerializationHelper`, and the environment reporters (`GetGitInfo`, `GetEnvironmentReport`,
  `_CollectHostSnapshot`) joined `HMB.Initializations` beside `GetSystemInfo`. The umbrella `HMB.Utils` module
  itself was removed: every import — package-internal call sites, examples, and tests — now uses the canonical
  topical home directly, which keeps the import graph explicit and cycle-free. The README module map, the Sphinx
  pages, the API index, the symbols glossary, the site module grid, and the search index all carry the 55-module map.
- **`HMB.GPUHelper` (new module)**: the single home of GPU discovery, CUDA availability checks, utilization
  monitoring, the NVIDIA probe, and the cross-process GPU lease
  (`AcquireGpuLease`/`ReleaseGpuLease`/`EnsureGpuWindow`). Import them with
  `from HMB.GPUHelper import ...`; the package modules (`TFHelper`, `ExplainabilityHelper`, and the tests)
  all use this canonical path.
- **`HMB.SerializationHelper` (new module)**: the single home of every file-format, hashing, cache-key, and
  experiment run-directory concern — the pickle/text/JSON/YAML readers and writers, the atomic writer family
  (`AtomicWriteText/Json/Yaml/Bytes`), CSV ledgers (`AppendRowsCsvSafe`, `ExportTableBundle`), stage markers and
  heartbeats, latest-version pointers, the content-addressed array cache (`BuildCacheKey`, `SaveCachedArray`,
  `LoadCachedArray`), `NumpyEncoder`/`ComputeSha256Hash`/`VerifyFileArtifact`, the best-effort JSON converters
  (`ConvertToJsonSerializable`, `SimpleSerializeForJson`), `PrintHyperParamsList`, `GetFileHash`,
  `ComputeArrayDigest`, and the run-directory atoms (`ResolvePath`, `FindLatestDirWith`, `GenerateExperimentTag`,
  `WarnIfDiskLow`). Import them with `from HMB.SerializationHelper import ...`; all package modules, examples,
  and tests use this canonical path.
- **`HMB.Initializations` slimmed to its own responsibility** (environment/seeding configuration), leaving zero
  import-time cycles. The module count settles at 55; README, docs site, API index, and Sphinx pages carry the
  55-module map.
- **Domain relocations out of `HMB.Utils`**: the statistical summary cell parsers (`ParseTrialArraysFromCell`,
  `ExtractPValueFromCell`, `ExtractCiBoundsFromCell`) and `FormatNumericWithDelta` now live in
  `HMB.StatisticalAnalysisHelper`; the effective-number class weighting (`ComputeEffectiveNumberOfSamples`) and
  the canonical feature-matrix coercion (`ToFeatureMatrix`) live in `HMB.MachineLearningHelper`; the contour point
  tests (`IsPointInsideContour`, `IsIntersectingWithOtherContours`) and the class-balanced image selection
  (`GroupImagesByClass`, `SelectBalancedImages`) live in `HMB.ImagesHelper`. Every caller
  (`WSIHelper`, `ExplainabilityHelper`, `PyTorchTrainingPipeline`, `PyTorchClassificationLosses`,
  `MachineLearningHelper`, and the tests) imports from the new canonical homes.
- **Docstring style unified across the package**: every `Examples` section now uses the
  `Examples / -------- / .. code-block:: python` layout with the canonical import of the symbol; the remaining
  legacy `>>>` doctest fragments and plain-text examples were rewritten (211 docstrings), and the moved functions
  received new canonical examples. Redundant `Returns: None` / `Parameters: None` noise sections were removed
  from 190 docstrings (void functions no longer state an empty return).
- **`source/SymbolsGlossary.rst` regenerated from code**: 1,018 symbol rows across the 55 modules, generated from
  the actual module definitions, so every row matches the single canonical home of its symbol (the stale
  `HMB.Utils`/`HMB.Initializations` rows for relocated symbols and 152 missing symbols were corrected).
- **`HMB.PlotsHelper` is the single home of Matplotlib styling**: `UpdateMatplotlibSettings` lives beside
  `ApplyPublicationStyle`; import it with `from HMB.PlotsHelper import UpdateMatplotlibSettings`. The internal
  call sites (`StatisticalAnalysisHelper`, `TFHelper`, `MachineLearningHelper`) and the example scripts all use
  this canonical path.
- **Second relocations pass out of `HMB.Utils` and `HMB.Initializations`**: the color conversion
  (`Hex2RGB`) lives in `HMB.PlotsHelper` beside the colormap utilities; the probability parser
  (`SafeParseProbabilities`) lives in `HMB.PerformanceMetrics`; the carbon estimator
  (`CodeCarbonCodeEstimation`) lives in `HMB.ResourceMonitorHelper`; the environment-variable reader
  (`GetEnvVariable`) lives in `HMB.Initializations` beside the other environment knobs; and the NLP resource
  setup (`NLTKFindDownload`, `DownloadNLTKPackages`, `LoadEnglishModelSpacy`) lives in `HMB.TextHelper`.
  Every caller (examples, tests, and `TextGenerationMetrics`) imports from the canonical homes, and the
  glossary rows, module pages, and site search index were regenerated to match.
- **Docstring example completion pass**: every `.. code-block:: python` example in the package now carries its
  canonical `from HMB...` import (60+ example blocks gained one), the leftover REPL `...` continuation lines and
  doctest markers were rewritten as plain runnable code, expression-result notation (`Func(x) -> value`) became
  executable calls with comment results, and broken examples were repaired — unclosed calls, missing-call
  parentheses, instance-methods called on the class, and four truncated examples (including the empty
  `TimmModel` example and the mid-sentence `CreateUNet` note) were completed.
- **Documentation counts recomputed from the tree**: the README, the docs landing page, and the site meta now
  state the measured inventory — 936 test cases (924 main-suite + 12 heavy-lane), 110k+ lines of package code,
  and 1,000+ documented callables — replacing the stale 893/919/96k figures, and the stale heavy-lane file
  references (`Test_Framework_Improvements.py`, `Test_Migration_Heavy.py`) now name the three files that
  actually ship in `HeavyTests/`.
- Version bumped to 0.8.0 across version, setup, citation, documentation, and README files.

### Added

- **Statistical evidence suite** (`HMB.StatisticalAnalysisHelper`): `CorrectedResampledTTest` (Nadeau-Bengio corrected
  resampled paired t-test for CV-fold comparisons), `DelongTest` (fast structural-components DeLong test for two
  correlated ROC curves), `GroupBootstrapConfidenceInterval` (percentile CI by resampling groups, not rows),
  `LabelPermutationTest` (empirical p against the "predictions carry no information" null), `ComputeTostEquivalence`
  (two one-sided tests equivalence verdict with 90% CI), and `ComputeClusterLevelPairedTest` (cluster-aggregated paired
  t + McNemar-style discordance counts).
- **Publication figure kit** (`HMB.PlotsHelper`): `ApplyPublicationStyle` (Okabe-Ito colourblind-safe palette, 8 pt
  fonts, despined axes, fonttype 42, 600 dpi), `AddPanelLabel`/`LabelPanels`, `GetSignificanceStars`,
  `AnnotateSignificanceBracket`, `DespineAxis`, `DrawSchematicBox`, `DrawSchematicArrow`, plus the `OKABE_ITO_PALETTE`
  and journal column-width constants.
- **Tabular building blocks** (`HMB.PyTorchTabularModelsZoo`): `SwiGLUFeedForward`, `FiLMConditioning`
  (identity-initialized), `CrossAttentionFusion`, `GatedFusion`, `ModalityRelevanceGate` (registers `lastGates` for
  interpretation), `FeatureBlockTokenizer` (semantic block boundaries), `MaskedFeatureReconstructionHead`,
  `MaskFeatureColumns` (MAE/VIME-style masked-feature pre-training), and `MaskedReconstructionLoss`.
- **Losses and training primitives** (`HMB.PyTorchClassificationLosses`): `UncertaintyWeightedMultiTaskLoss`
  (Kendall-style with clamped log-variance and `GetTaskWeights`), `MonotonicityPenalty`, `RangePenalty`,
  `OrthogonalityPenalty`, `MixupBatch`, `SharpnessAwareMinimizationPerturb` (SAM first step),
  `ExponentialMovingAverageUpdate`, and `RDropConsistencyLoss`.
- **Tuned classical baseline zoo** (`HMB.MachineLearningHelper`): `GetBaselineModelZoo` (fair-comparison search spaces
  for Dummy/Ridge/ElasticNet/KNN/SVR/RF/HistGB/MLP in both task types) and `FitBaselineWithSearch` (inner randomized
  search with tiny-class fold clamping).
- **Dataset quality-control audits** (`HMB.DatasetsHelper`): `ComputeRowDigest` (rounding-tolerant row hash),
  `SummarizeMatrixDataset` (duplicates, missing, constant and infinite feature counts, group fractions),
  `ComputeFeatureStatisticsTable` (quartiles, skew, kurtosis, Tukey-fence outlier percentage), and
  `AuditCrossSetOverlap` (cross-set duplicate and shared-identifier leakage audit).
- **Docs and site enrichment**: the README embeds the modules-by-domain figure, adds a two-tier testing lane
  table, and carries the architecture mermaid diagram; CONTRIBUTING gained a make-target reference table and a
  development-workflow mermaid diagram; the icon suite (96 px favicon, MS tile, `browserconfig.xml`) completes the
  cross-browser set; `.env.example` now documents every package-read environment variable (GPU lease overrides,
  hash seed, thread caps, device order).
- **Regression tests for the new hardening**: five tests cover the safe attribute-path resolver (dotted/bracket
  resolution, code-injection rejection, unsupported-segment rejection; framework-guarded) and the process-liveness
  malformed-record guards (non-numeric, negative, zero, and numeric-string identifiers).
- **Shift and association screening** (`HMB.StatisticalAnalysisHelper`): `ComputeCovariateShiftAudit` (per-feature
  two-sample KS tests with BH-adjusted p-values and Cohen's d), `ComputeUnivariateAssociations` (Spearman for
  regression, Mann-Whitney AUC for classification, with direction signs and FDR), and `FormatMeanStdTable`
  (publication-style "mean ± std" group tables).

### Removed

- **`HMB.Utils.BuildDeterministicCacheKey`**: identical algorithm to `BuildCacheKey` with zero callers; removed
  — use `from HMB.SerializationHelper import BuildCacheKey` instead.
- **`HMB.PlotsHelper.PlotConfusionMatrix`**: duplicate with zero callers; `HMB.PerformanceMetrics.PlotConfusionMatrix`
  (richer API: normalize, save, dpi, metrics annotations) is the single canonical implementation, as used by the
  training pipelines and `MachineLearningHelper`.
- **Duplicated hash implementations collapsed**: `HMB.SerializationHelper.ComputeSha256Hash` is now a documented
  thin alias of `GetFileHash` (the generalized streaming hasher) instead of a second, independent streaming loop.
- **Duplicated host-report collectors collapsed**: `HMB.Initializations.GetSystemInfo` and
  `HMB.Utils.GetEnvironmentReport` now share one private collector (`HMB.Utils._CollectHostSnapshot`) for the
  interpreter, platform, CPU, RAM, and package-version fields, keeping their distinct output shapes.
- **Duplicated OpenCV probe collapsed**: the `_HasOpenCV` guard existed verbatim in `ImagesHelper`,
  `ImagesComparisonMetrics`, and `VideosHelper`; the single implementation lives in `ImagesHelper` (imported by
  `VideosHelper`, delegated to lazily by `ImagesComparisonMetrics` to avoid the module-level cycle).
- **CAM explainer copy-paste collapsed**: `CAMExplainerPyTorch` and `CAMExplainerTensorFlow` each carried identical
  copies of `ApplyHeatmapOverlay`, `CamTypeToFolderName`, `CreateAnnotatedVisualization`, and `ProcessDirectory`;
  all four now live once on the private shared base `_CAMExplainerSharedUtils` and are inherited by both classes.

- **Legacy import paths retired**: the transitional re-export shims in `HMB.Utils` and `HMB.Initializations`
  were removed together with every legacy import inside the package, examples, and tests. Import serialization
  helpers from `HMB.SerializationHelper`, GPU helpers from `HMB.GPUHelper`, and `UpdateMatplotlibSettings` from
  `HMB.PlotsHelper`.
- **Mid-code banner comment blocks removed**: every `====`/`----` section banner sandwich, divider run, and lone
  divider line was swept from the package modules and example scripts (67 removal operations across 30 files);
  the `PyTorchTabularModelsZoo` header kept its section text and lost only the divider rules. Code files now
  separate definitions with blank lines and docstrings only.
- **Versioning mentions removed from code**: comments no longer reference what was added or moved in a specific
  version; the changelog is the single home for that history.

### Fixed

- **GPU lease stale-takeover now works on Windows** (`HMB.GPUHelper.IsProcessAlive`): CPython maps
  `os.kill(pid, 0)` on Windows to `GenerateConsoleCtrlEvent(CTRL_C_EVENT, pid)`, which neither probes liveness
  nor fails reliably for dead identifiers, so a crashed owner could hold the lease forever on Windows hosts.
  Liveness is now probed through the Win32 API (`OpenProcess` + `GetExitCodeProcess` via ctypes, with the
  access-denied case still reporting an existing process); POSIX keeps the zero-signal probe. Malformed lock
  records (non-integer pids) are also rejected instead of raising during the takeover check.
- **`TimerContext` measures with nanosecond precision** (`HMB.TimingHelper`): the context manager now reads
  `time.perf_counter_ns()` so the elapsed value never loses precision to float clock subtraction, and the
  timing test compares against the observed wall time with a scheduling tolerance instead of assuming
  `time.sleep` never wakes early (it can, by up to half a millisecond, on Windows).
- **Remote-code-execution vector closed in attention-map target layers** (`HMB.AttentionMapsHelper`): the
  `targetLayer` string was resolved with `eval`; it is now resolved by `ResolveModelAttributePath`, a safe
  attribute/index walker (supports `blocks[-1].norm1`, `stages["a"][1]`, and dotted numeric segments) that
  rejects anything outside plain attribute paths.
- **Text-mode file reads and writes now pin UTF-8 package-wide**: 24 `open()` calls that relied on the
  locale default encoding (cp1252 on Windows) now pass `encoding="utf-8"`, so configs, JSON/YAML, ledgers,
  and reports round-trip identically on every platform.
- **Directory-creation races removed**: three check-then-create `makedirs` sequences
  (`ExplainabilityHelper`, `LoggingHelper`, `WSIHelper`) were replaced with `os.makedirs(..., exist_ok=True)`,
  eliminating the check/create race under concurrent writers.
- **Duration math is now monotonic**: elapsed-time measurements in `ExplainabilityHelper`,
  `PyTorchModelMemoryProfiler`, and `ResourceMonitorHelper` (phase durations, benchmark loops, total
  monitored seconds) use `time.perf_counter()`, so wall-clock adjustments (NTP steps, DST) can no longer
  produce negative or skewed durations; absolute timestamps stay on the wall clock.
- **Wheel-content regression test corrected** (`tests/Test_Repo_Regression.py`): the suite asserted that the
  retired `HMB/Utils.py` ships inside the wheel; it now asserts the opposite, matching the module split.
- **Docstring layout normalized for every remaining callable**: the closing ''' of multi-line docstrings
  was re-aligned to its opening indentation (364 repairs), trailing whitespace inside docstrings was
  stripped, 93 previously undocumented functions, methods, and closures received docstrings with
  `Examples / .. code-block:: python` sections, and all 56 modules gained module docstrings; the public
  API keeps full example coverage (1,004 of 1,019 public symbols carry a runnable example).
- **Broad exception handlers narrowed in the core utilities**: the `SafeTrapz` fallback cascade now catches
  only `TypeError/ValueError/AttributeError`, the environment-snapshot version probe catches
  `ImportError/AttributeError`, and the PDF unicode-escape probe catches `UnicodeError/ValueError`, so a
  genuine bug can no longer hide inside a best-effort fallback.
- **Duplicate and unused imports removed**: a shadowed `shutil` import in the `PyTorchTrainingPipeline`
  demo, a duplicate `os` import in `YOLOHelper`, a re-imported `Conv2D` in the `TFAttentionBlocks` demo,
  and an unused lazy `torch` import in `InferenceServerHelper` are gone; the pyflakes budget ratchets
  from 44 down to 38 findings.
- **Site icon suite completed**: `favicon-96x96.png`, `mstile-150x150.png`, and `browserconfig.xml` were
  added and wired into both site pages, completing the cross-browser favicon set.
- **`make.bat` gained the `wheel` target**: the Windows helper advertised the target in its help text but
  never implemented the label.
- **Removed-API crash fixed on the supported matplotlib range**: an active `plt.cm.get_cmap` call in
  `StatisticalAnalysisHelper` (removed in matplotlib 3.9, which the requirements allow) was replaced with the
  compatible `plt.get_cmap` form; the commented-out copies of the same pattern were updated to match.
- **Sphinx build warnings cut from 240 to 50**: 181 "explicit markup ends without a blank line" warnings came
  from 572 example-call continuation lines dedented to the docstring base column and 2,510 docstrings missing
  the reST-required blank line after their final code block; four RST title underlines were too short and one
  stale `:doc:` reference pointed at the removed Utils page. The remaining warnings are framework imports that
  only occur when the frameworks are not installed (Read the Docs installs them).
- **Stale version and module claims corrected**: SECURITY.md still declared 0.5.x the supported line and 44
  modules; the examples README and the installation guide advertised Python 3.8 while the package requires
  3.10; the Read the Docs index carried a broken `Utils` link, a stale toctree entry, and an outdated
  line-count figure.
- **Changelog header de-duplicated** and stale wording referencing internal review iterations was removed
  from the changelog, the lint budget history, the coverage ratchet note, and two source comments.

- **`HMB.Utils` facade removed outright**: the umbrella module no longer exists; every import (package-internal call
  sites, examples, and the test suite) uses the canonical topical homes (`HMB.LoggingHelper`, `HMB.FileSystemHelper`,
  `HMB.NumericHelper`, `HMB.CollectionsHelper`, `HMB.TimingHelper`, `HMB.StringsHelper`, `HMB.SerializationHelper`,
  `HMB.Initializations`), so the import graph stays explicit and cycle-free. The Sphinx facade page, the API index rows,
  the module map, and the site module grid were regenerated for the 55-module layout.
- **Examples coverage completed for every public symbol**: every function, method, and class docstring now carries the
  canonical `Examples / -------- / .. code-block:: python` section (1,646 new blocks on top of the existing ones;
  full-package coverage 2,073 of 2,073). Each block is compile-checked, imports the symbol from its canonical home, and
  shows plausible inputs derived from the documented parameter types.
- **Docstring quote layout normalized package-wide**: every docstring opens with `r'''` alone on its line and closes
  with `'''` alone on its own line at the same indentation (43 closings and 33 openings repaired); single-line
  docstrings were expanded to the canonical multi-line form, and the six remaining `"""`-quoted docstrings and the
  verbose Arabic regex literal were converted to `'''` so the package uses one quote style everywhere.
- **`mypy.ini` repaired** (issue found in the sweep): the `[mypy]` section header and the typing-pilot module list had
  lost their opening `[myp` characters, so the typing configuration silently never applied; both lines are restored.
- **`Logger` no longer mutates the host application's root logging** (`HMB.LoggingHelper`): the constructor attaches a
  private `StreamHandler` to the named logger (propagation disabled, duplicate construction never stacks handlers)
  instead of calling `logging.basicConfig`, so importing the package can never reconfigure a user's logging setup.
- **`DownloadFile` fails fast on permanent client errors** (`HMB.FileSystemHelper`): transport faults, HTTP 5xx, and
  429 rate limiting are retried with the same exponential backoff, while permanent 4xx responses (404, 403, ...) raise
  immediately instead of burning the retry budget; the docstring documents the refined contract.
- **NumPy 2 compatibility unlocked in the published metadata** (`setup.py`): the core requirement now accepts
  `numpy>=1.26.4,<3` (both the 1.x and 2.x lines pass the test suite); the development lock in `requirements.txt` stays
  at 1.26.4 for reproducible CI runs, and the Known Issues page documents the split.
- **`ReadWSIThumbnail` honors the documented `level` parameter** (`HMB.WSIHelper`): the function documented a pyramid
  level selector but always read level 0 through `get_thumbnail`; it now validates the level and reads the requested
  pyramid level (level 0 keeps OpenSlide's optimized path), so the parameter works as documented.
- **Dead-code and lint-debt sweep across the framework modules**: the pyflakes finding count dropped from 122 to 44
  (the budget ratchet in `.lint-warning-budget` was also repaired — the file had drifted to 122 against its recorded
  120, which would have failed CI). The sweep removed 36 dead import lines, 20 dead locals, the channel-bookkeeping
  leftovers in the TF U-Net/attention builders, the vestigial TF Ablation-CAM compute block (the documented
  Score-CAM fallback stays), and a swallowed atomic-write error that now re-raises with its cause. The remaining 44
  findings are the documented-intentional ones (tf.keras star imports, demo `__main__` imports, availability probes).
- **Docstring parameter audit**: twelve docstrings documented parameters that do not exist in the actual signatures
  (`trace_type` vs `traceType`, `attentionMask` vs `attention_mask`, `point`/`anListCoords` vs
  `pointOrPolygon`/`contours`, `weight`/`reduction`/`smoothing` vs `classWeight`/`reductionMode`/`labelSmoothing`
  in the focal/cross-entropy losses, `returnPreds`, `referenceText`, `bins`); all now match the real signatures, so
  copy-pasting from the docs can no longer raise `TypeError`.
- **Comment-style normalization**: 650 code comments gained the missing terminal period required by the house style;
  commented-out code, banners, and sentence continuations were deliberately left untouched.
- **Actionable spaCy guidance** (`HMB.TextHelper`): `NER` no longer surfaces the raw spaCy `OSError` when the
  English model is missing; it raises an `ImportError` that names the exact fix
  (`python -m spacy download en_core_web_sm`).
- **Windows launchers repaired**: the example `.bat` launchers carried `n::`-prefixed comment lines (invalid batch
  syntax that would error on launch); all three are now proper `REM` remarks.
- **Metadata hygiene**: the `pyproject.toml` build-system comment no longer references a historical pull request
  number, and the site `sitemap.xml` `lastmod` matches the release date.
- **Robustness evaluator metric guards** (`HMB.PyTorchHelper`): `EvaluateModelOnPerturbations` no longer crashes with
  `KeyError: 'Accuracy'` when the subset evaluator returns only weighted metric keys or an empty metrics payload. The
  headline accuracy now resolves through a `Weighted Accuracy -> Accuracy -> direct recount` fallback chain, and
  ECE/duration tolerate missing keys.
- **Brier score robustness** (`HMB.PerformanceMetrics`): `ComputeBrierScore` drops non-finite pairs (failed predictions
  store `None` confidences) instead of returning `NaN` for the whole level.
- **Confidence aggregation**: per-level `MeanConfidence` and `ConfAccGap` ignore `None` entries through
  `_MeanIgnoringNone`.
- **UMAP import guard** (`HMB.ExplainabilityHelper`): `UMAPFeaturesExplainability` now raises an actionable
  `ImportError` telling the user to `pip uninstall umap && pip install umap-learn` when the PyPI stub package shadows
  the real library, instead of a bare `AttributeError: module 'umap' has no attribute 'UMAP'`.
- **ViT model-name alias resolution** (`HMB.PyTorchClassificationModelsZoo`): `BuildViTModel` normalizes shortened
  experiment-folder names (`Hierarchical` -> `HierarchicalViT`, `Fast` -> `FastViT`, `SwinV2` -> `SwinTransformerV2`,
  and 20 more) through the new `ResolveViTModelName` + `VIT_MODEL_NAME_ALIASES` table, so downstream phases reading
  names from `Exp-*` folders no longer fail with `Unsupported ViT model`.
- **shutup/matplotlib warning crash** (`HMB.Initializations`): `IgnoreWarnings` captured the pristine `warnings.warn`
  before `shutup.please()` replaces it with its rigid `_warn` stub, removed the duplicate trailing `shutup.please()`
  call that re-broke the shim after installation, and installs a compatibility shim that filters modern kwargs
  (`skip_file_prefixes`, `source`) and swallows residual `TypeError`. This fixes the Phase12 forest-plot
  `TypeError: _warn() got an unexpected keyword argument 'skip_file_prefixes'` crash on matplotlib >= 3.10 / Python
  3.12+.
- **EfficiencyPlotter custom metric** (`HMB.PlotsHelper`): the constructor now accepts `metricName` (default "Accuracy")
  and resolves the headline metric column through a requested -> "Accuracy" -> first-numeric-column fallback chain,
  fixing the `TypeError: EfficiencyPlotter.__init__() got an unexpected keyword argument 'metricName'` crash of the
  inference-efficiency phase; the Pareto plot reads the resolved column.
- **Statistical helpers hardened**: `FormatMeanStdTable` renders per-group cells correctly (no duplicated columns),
  `ParseTrialArraysFromCell` handles numpy-style space-separated array cells (with a token-based fallback parser), and
  `MultipleComparisonCorrection` results are consumed through their documented dictionary interface.
- **NVIDIA probe error handling**: `ProbeNvidiaGpus` now raises its documented `RuntimeError` when the `nvidia-smi`
  binary is missing (previously leaked `FileNotFoundError`).

## [0.7.0] - 2026-12-12

### Added

- `HMB/DatasetsHelper.py`: Added the leakage-safe "split-then-fit" tabular preparation layer, ported from the research
  hardened-split protocol. `FitColumnScreen`/`ApplyColumnScreen` drop constant and infinity-polluted columns using
  train-only statistics; `FitMedianImputer`/`ApplyMedianImputer` and `FitNormalizer`/`ApplyNormalizer` fit per-column
  medians and z-score/min-max scales on the training rows only and apply them unchanged to held-out partitions;
  `SplitIndices` partitions raw row indices with a label-stratified mode and a group-aware mode (whole groups never
  span partitions, closing the patient/incident/session leakage gap); `PrepareHardenedSplits` composes the full
  protocol into one call returning the partitions, the fitted preprocessors, and the post-screen feature names;
  `ChronologicalSplit` slices an ordered corpus into temporal partitions with no shuffling; `CountDuplicateRows`
  audits exact-duplicate rows with per-class composition and a deduplicated keep-index; `ValidateSchemaCompatibility`
  refuses cross-dataset transfers on feature/label-space mismatch; `SubsampleMinority` thins the minority class
  deterministically to build rare-class stress regimes; `GetCSVTrainTestData` and `GetEmbeddingsTrainTestData`
  load labeled CSV/embedding-LUT corpora, encode the labels, and split them stratified with the fitted encoder and
  case identifiers returned; `CreateSequenceWindows` cuts a labeled signal frame into non-overlapping per-class
  windows (never straddling a class boundary) in the (samples, steps, features) layout consumed by the sequence models.
- `HMB/StatisticalAnalysisHelper.py`: Added post-hoc power analysis and standalone paired tests. `ComputeAchievedPowerT`
  computes the achieved two-sided power of a paired t-test from its observed statistic via the noncentral t
  distribution; `ComputeAchievedPowerMcNemar` does the same for the McNemar test via the noncentral chi-square;
  `ComputeMinimumDetectableEffect` recovers the paired-difference sd from the t statistic and reports the minimum
  detectable mean difference at a target power; `PairedTTest`, `WilcoxonSignedRankTest`, and `McnemarTest` expose the
  three canonical paired comparisons as standalone dict-returning functions (identical samples short-circuit to a
  neutral result; small discordant counts use the exact binomial test).
- `HMB/PerformanceMetrics.py`: Added multiclass calibration diagnostics and fitted calibrator classes.
  `ComputeEqualWidthEce` is the scalar mass-weighted expected calibration error building block;
  `ComputePerClassReliability` produces one-vs-all reliability curves and a class-level ECE that the global
  top-confidence curve averages away; `ComputeRegionWiseEce` decomposes the ECE within each argmax simplex region;
  `ComputeMulticlassBrierScore` computes the matrix-form (one-hot) Brier score; `ComputeAUCPR` computes the macro
  one-vs-rest AUC-PR in pure NumPy with score-tie handling at tie boundaries; `PlattCalibrator` fits a hardened
  multinomial logistic recalibration (NaN/inf sanitization, degenerate single-class and failed-fit fallbacks);
  `TemperatureScaler` fits a temperature by deterministic 161-point log-grid search with optional LBFGS refinement
  adopted only when it verifiably lowers the validation NLL, a 0.05 sharpening floor, and degenerate-fit resets.
- `HMB/MachineLearningHelper.py`: `ComputeClassWeights` gained the `effectiveNumber` method (Cui et al. 2019 effective-
  number weighting with the max-to-min ratio capped at 50:1, `beta` passed through kwargs); `GetScalerObject` gained
  the `Power`/`PowerTransformer` entry; added `LightGBMClassBalancedLearner`, a LightGBM wrapper fitted with
  effective-number sample weights; added `EstimatePerFeatureIPWEffects`, a per-feature causal-effect scan via
  causallib IPW with median binarization of continuous treatments (optional dependency).
- `HMB/PyTorchClassificationLosses.py`: Added `ComputeEffectiveNumberOfSamples` and `ClassBalancedCrossEntropyLoss`
  (effective-number weighted cross-entropy with a torch forward and a NumPy fallback sharing the same weighted-mean
  semantics), registered as "classbalancedcrossentropy" in `GetLossByName`/`ListAvailableLosses`.
- `HMB/PyTorchTabularModelsZoo.py`: Added `ResidualCNN1DModel` (a 1-D residual CNN for tabular feature vectors with a
  contrastive projection head via `ForwardEmbed`) and `LSTMClassifierModel` (a recurrent LSTM/GRU/SimpleRNN classifier
  for windowed signals, bidirectional by default) - the first recurrent models in the PyTorch zoo - both wired into
  the `GetModel` factory ("ResidualCNN1D", "LSTM", "GRU", "BiLSTM", "SimpleRNN") and `ListAvailableModels`.
- `HMB/PyTorchTrainingPipeline.py`: Added `PredictLearnerProba`, a unified batched probability accessor for
  sklearn-style and torch learners that sanitizes diverged models (NaN/inf logits become valid uniform rows); and
  `TrainClassBalancedLearner`, a generic class-balanced cross-entropy + supervised-contrastive training loop for any
  torch learner (optional projection head, gradient clipping, non-finite-batch skipping, lazy-layer materialization).
- `HMB/VotingHelper.py`: Added `RidgeStackingMetaLearner`, a trained stacking fusion over concatenated base-learner
  probability blocks: per-column standardization before the ridge solve, eta selected by a deterministic log-grid (or
  optional Bayesian) search maximizing 3-fold CV macro F1 with a full search trace, un-standardized weights, an
  optional post-fusion `FitCalibrator` temperature stage, and sanitized `Predict`/`PredictProba` inference.
- `HMB/ExplainabilityHelper.py`: Added `ComputeBinnedMutualInformation` (deterministic histogram tabular MI with
  equal-width or quantile-fitted bins); `ReduceShapToImportance` (layout-agnostic SHAP reduction: list-of-classes,
  3-D, 2-D, and Explanation objects); `ComputeSHAPImportance` (bounded, seeded SHAP importance with a TreeExplainer
  fast-path, bounded permutation explainer, and a deterministic permutation-importance fallback);
  `ComputeRedundantShap` (redundancy-aware residual importance for greedy subset selection); `AuditGroup` (pairwise
  Spearman/Kendall/top-k Jaccard stability with consensus and coverage sets); and the `SHAPExplainer` alias so the
  shipped example imports resolve.
- `HMB/Utils.py`: Added the content-addressed cache and run-directory atoms: `ComputeArrayDigest` (chunked BLAKE2b of
  an in-memory array including shape/dtype), `BuildCacheKey` (canonical-JSON key), `SaveCachedArray`/
  `LoadCachedArray` (atomic pid-unique writes, corrupt-entry-as-miss), `WriteLatestPointer`/`ReadLatestPointer`
  (the LATEST pointer convention, written only after a run directory is fully populated), `ResolvePath`
  (root-relative path resolution), and `FindLatestDirWith` (newest complete experiment directory by prefix and
  required artifact).
- `HMB/LaTeXHelper.py` (new module): publication-ready LaTeX export with `FormatLatexNumber` (scientific notation
  under 1e-4), `FlattenLatexRows` (nested metric flattening), `SaveAsLatexTable` (metric dict to booktabs table with
  a 95% CI column), `SaveMultiMetricLatexTable` (multi-column comparison with resizebox), and `WriteGeneratedMacros`
  (newcommand macro file for manuscript numbers).
- `HMB/TFSequenceModelsZoo.py` (new module): TensorFlow-side recurrent sequence models: `CreateSequenceModel`
  (stacked LSTM/GRU/BiLSTM/SimpleRNN classifier with dropout, batch normalization, and a dense softmax head),
  `CreateOptimizerByName` (name-string optimizer factory for adam/sgd/rmsprop/adagrad/adadelta/adamax/nadam), and
  `ListAvailableSequenceCells`.
- `HMB/TFHelper.py`: Added `CreateOptimizerByName` (the name-string optimizer factory) and
  `PeriodicTestMetricsCallback`, a Keras callback that evaluates a held-out set through
  `CalculatePerformanceMetrics` every N epochs and stores the latest record on `LatestMetrics`; and
  `PlotPredictionDistribution`, a violin plot of the per-class probability draws of one sample from
  the (N, C, T) tensor produced by `MCDropoutPredictions` (top-2 classes by mean probability by default).
- `HMB/HandCraftedFeatures.py`: Added `ComputeSignalWindowFeatures`, the signal-domain counterpart of the image
  texture features: 19 rolling feature families per signal column (distribution statistics, zero-crossings, peaks,
  lag-1 autocorrelation, time-to-peak, spectral energy, dominant frequency, spectral entropy), with optional
  timestamp sorting and per-group rolling.
- `HMB/InferenceServerHelper.py` (new module): model-serving atoms and a FastAPI app factory:
  `ValidateAndLoadImage` (typed validation + cv2 load + RGB + resize), `PreprocessImageToTensor` (HWC uint8 to
  normalized NCHW), `PredictImage` (tuple-tolerant softmax reduction), `ExtractImageFeatures`
  (forward_features pooling for ViT/CNN backbones), and `BuildInferenceApp` (health, single/batch prediction, upload
  prediction, feature extraction, and ONNX export wrapping `HMB.PyTorchHelper.ExportModelToONNX`).
- `HMB/StreamlitHelper.py` (new module): `RenderMatplotlibExport` and `RenderPlotlyExport`, format-dropdown +
  download-button widgets for any Matplotlib/Plotly figure (kaleido fallback to interactive HTML).
- `HMB/SpatialAnalysisHelper.py` (new module): spatial graph analysis over tile grids: `BuildSpatialGraph` (cKDTree
  radius or k-nearest-neighbor graph), `CalculateMoransI` (spatial autocorrelation), `IdentifyHighRiskFoci`
  (connected supra-threshold clusters with centroids), and `SimulateTemporalEvolution` (reaction-diffusion growth
  over the tile graph).
- `HMB/WSIHelper.py`: Added `ParseTileCoordinatesFromFilenames`, the round-trip companion of the tile extractors:
  it reads a directory tree of ID_X_Y_Index tiles back into an ImagePath/CoordX/CoordY metadata frame (with an
  optional CSV export), defaulting off-convention files to (0, 0).
- `HMB/Examples/`: Added `Tabular_Hardened_Splits_Stacking.py` (the full split-then-fit + two-learner stacking
  walkthrough on a synthetic imbalanced corpus) and `Inference_Server_Demo.py` (the FastAPI inference app probed
  through the test client).
- `tests/Test_V070_Additions.py` (new): 74 tests covering every addition above, including the leakage invariants
  (group-aware splits never span partitions, train-only fit statistics), the calibration guards (NaN survival,
  sharpening floor, flat-landscape boundedness), reference-verified statistics (achieved power vs the statsmodels
  solver, Moran's I vs a manual computation), determinism (SHAP importance, subsampling, windowing), and the
  serving/spatial/LaTeX utilities end-to-end.
- `setup.py`: Added the `server` (fastapi/uvicorn/python-multipart), `apps` (streamlit/kaleido), and `causal`
  (causallib) optional extras; extended the keyword list.

### Added

- Sixteen new deep-dive example scripts under `HMB/Examples/` covering real-problem
  workflows beyond model training: audio VAD segmentation, image quality control,
  segmentation evaluation beyond Dice, perceptual image similarity, text mining,
  Arabic corpus normalization, PDF forensic triage, video frame sampling, spatial
  cluster detection, metaheuristic benchmarking, statistical model comparison,
  probability calibration, causal IPW screening, ensemble voting strategies, a
  radiomics feature study, and LaTeX results reporting. Every example is
  self-contained (synthetic seeded inputs, CPU-only), prints a stage-by-stage
  narrative, and ends with a self-audit line asserting a planted ground truth,
  so each doubles as a workflow regression smoke test.
- A full documentation suite for the examples: `HMB/Examples/EXAMPLES_GUIDE.md`
  (complete 30-example catalog, difficulty ratings, a mermaid curriculum map, and
  per-audience study paths) plus 16 companion guides in `HMB/Examples/guides/`,
  each covering the real-world problem, the underlying theory, a mermaid pipeline
  diagram, an API table with exact signatures and return shapes, annotated reading
  of the expected output, and the pitfalls the example's code deliberately encodes.
- `HMB/Examples/README.md` gained the full entries (purpose, inputs/outputs,
  run commands, guide links) for all twenty-two new examples alongside the existing
  training-pipeline entries.
- Six additional multi-helper workflow examples, each chaining three to five helper
  modules on a common beginner task: image-folder triage (quality scoring, defect
  triage, KMeans style clustering), audio event tagging (silence segmentation,
  spectral descriptors, Mann-Whitney separation, nearest-mean tagging), document
  digest (PDF text extraction, pattern and NLP mining, digest re-emission with a
  round-trip audit), radiomics screening (per-feature tests, redundancy detection,
  phenotype clustering), video event detection (temporal-median background reference,
  bimodal SSIM event window), and a bilingual corpus report (script routing plus
  English/Arabic branch-specific pipelines). All six follow the self-audit
  convention.
- The documentation suite moved to the documentation folder and now covers every
  example: the master catalog lives at `docs/EXAMPLES_GUIDE.md` and each of the 36
  scripts has a companion guide in `docs/guides/` named after the script it
  documents (the sixteen original guides were renamed from `Guide_XX_*` to the
  script-name convention; fourteen new guides cover the established
  training/deployment scripts; six new guides cover the workflows).
- The static site's citation facts were refreshed to the new Zenodo DOI (10.5281/zenodo.19860289) and the current test
  figure (893+).

### Changed

- Repository-wide style pass over the code: every module docstring now uses the package's `r'''`
  convention (392 docstrings converted from the triple-double-quote style; the single
  `re.VERBOSE` pattern constant in `ArabicTextHelper` keeps its original quotes as string data),
  all section-banner comments and test names were scrubbed of release-version markers so the
  code reads as a continuous library rather than accreted release layers, and comment
  indentation was normalized against the AST statement structure.
- Redundancy consolidation so HMB functions help each other: the effective-number weighting of
  Cui et al. (2019) now has a single canonical implementation in
  `HMB/Utils.py:ComputeEffectiveNumberOfSamples`, with `ComputeClassWeights`,
  `ClassBalancedCrossEntropyLoss`, and the LightGBM class-balanced learner delegating to it;
  `HMB/Utils.py:ToFeatureMatrix` is the single nameless-float32 matrix coercion shared by the
  training pipeline, the LightGBM learner, and `ComputeSHAPImportance`;
  `HMB/PerformanceMetrics.py:SanitizeProbabilityMatrix` is the single probability-matrix
  sanitizer shared by both fitted calibrators, the unified probability accessor, and the
  ridge-stacking meta learner; `TFSequenceModelsZoo.CreateOptimizerByName` re-exports
  `TFHelper.CreateOptimizerByName` instead of duplicating the dispatch; and the
  `GetCSVTrainTestData`/`GetEmbeddingsTrainTestData` loaders share the encode/split tail
  through `_SplitEncodedFrame`, as do `PairedTTest`/`WilcoxonSignedRankTest` through
  `_CheckPairedSamples`. All delegated values were verified identical to the previous inline
  computations.
- `tests/Test_V070_Additions.py` renamed to `tests/Test_Package_Additions.py` with
  version-neutral class names (the legacy `Test*V060` classes renamed likewise), keeping the
  suite discoverable without referencing any release.

### Fixed

- `HMB/ImagesComparisonMetrics.py`: `ORBFeatureMatchCount` crashed with a ValueError on
  near-duplicate images because OpenCV's `knnMatch` returns a 1-tuple for descriptors
  with fewer than two candidates; the ratio-test unpack is now guarded per match.
- `HMB/PDFHelper.py`: `AddWatermark` raised `bad rotate value` for its own documented
  45-degree default because the PDF text engine only accepts axis rotations; the
  requested angle is now snapped to the nearest supported multiple of 90 degrees.
- `HMB/ExplainabilityHelper.py`: The shipped example `Explain_TF_Pretrained_Attention_Model_from_DataFrame.py`
  imports `SHAPExplainer`, a name that did not exist in the module; the new alias maps it to
  `OptunaMLPipelineSHAPExplainer` so the example resolves without modification.
- `HMB/PerformanceMetrics.py`: `ComputeAUCPR` called `np.trapezoid`, which only exists on
  NumPy 2.0+, so the tie-aware AUC-PR crashed with AttributeError on the pinned NumPy
  1.26.4 environments; the integration now goes through `Utils.SafeTrapz`, which prefers
  `np.trapezoid` on NumPy 2.0+ and falls back to `np.trapz` (plus the pure-Python rule)
  on older generations.
- `HMB/StatisticalAnalysisHelper.py`: The `ComputeMinimumDetectableEffect` docstring used
  `|meanDiff|` and `|t|` prose, which reST parses as undefined substitution references (two build ERRORs in the Sphinx
  documentation); the formula is now spelled without
  the pipe characters.
- `HMB/MachineLearningHelper.py` and `HMB/PyTorchTabularModelsZoo.py`: three docstring
  phrasings (`treatment (unused)`, a bare `Module` return type) surfaced as unresolved
  cross-reference targets in the nitpicky documentation build; they are rephrased, and
  the framework base classes autodoc inherits but intersphinx cannot resolve (`fastapi.FastAPI`,
  `plotly.graph_objects.Figure`,
  `keras.src.callbacks.callback.Callback`, short-form `Module`) joined the documented
  `nitpick_ignore` exemptions.
- `make.bat`: Rewrote the target dispatch from parenthesized `IF (...)` command blocks to
  single-line `IF ... GOTO label` dispatch and removed every `...` token from `ECHO`
  banners; cmd.exe parses those blocks up front and aborted `make docs` with "was
  unexpected at this time" before any target could run. The pyflakes file-list loop also
  no longer embeds quotes inside the delayed-expansion list (the quotes reached pyflakes
  as literal path characters).
- `HMB/StatisticalAnalysisHelper.py`: Both Anderson-Darling call sites (`GeneralStatisticsHelper.AndersonDarlingTest`
  and `NormalityTests`) now pass
  `method="interpolate"` on SciPy 1.17+ (which deprecated the method-less call with a
  FutureWarning) and keep the classic critical-value path on older SciPy; the results
  now also carry a real `pValue` on every SciPy generation instead of `None`.
- `HMB/PDFHelper.py`: Replaced all six lazy `import fitz` statements with the
  modern `import pymupdf as fitz` alias so PyMuPDF's own deprecation FutureWarning ("The `fitz` API is deprecated and
  will be removed in future") no longer fires on
  PDF metadata, compression, stamping, outline, redaction, or rasterization calls;
  the two direct `fitz` imports in the test suite were updated the same way.
- `HMB/ImagesHelper.py`: `ColorClustering` now clusters the DISTINCT colors (weighted by frequency) instead of every
  pixel, and pads degenerate palettes back
  to the requested k; fitting fewer distinct colors than k (a solid test image, for
  example) no longer raises sklearn's ConvergenceWarning, and unique-color clustering
  returns the same palettes with exact proportions.
- `pytest.ini`: Registered four families of benign third-party warnings as ignored (shap's internal colormap
  PendingDeprecationWarnings, scipy's by-design precision-loss
  RuntimeWarning from the paired-t identity test, matplotlib's pyparsing bridge, and
  sklearn->scipy L-BFGS-B internals) so the suite runs warning-clean at zero.
- `make.bat` + `Makefile`: The lint gate now mirrors the CI job exactly: the
  undefined-name check greps "undefined name" only after filtering the "unable to
  detect" star-import lines (the old phrasing false-failed `make lint` on the
  intentional tf.keras/sklearn star imports), and a budget-ratchet step compares the
  live finding count against `.lint-warning-budget`. The ratchet itself moved
  122 -> 120: the unused bare `matplotlib` import and the direct `wilcoxon` import
  were removed from `HMB/StatisticalAnalysisHelper.py` along with three dead locals.
- Documentation site (`docs/index.html`): The "What's new" release section, the
  JSON-LD `softwareVersion`, the tests badge, and every module-count claim were
  refreshed to v0.7.0 figures (893 passing, 49 modules); the six module-group cards
  now list all 49 modules (24 chips were missing, including every v0.7.0 addition);
  and the sitemap lastmod was refreshed.
- Documentation: The redundant `source/Examples.rst` page was folded into
  `source/EXAMPLES_GUIDE.md` (which already catalogued every script) so the examples
  material lives in one place; its unique how-to-run and platform-wrapper notes moved
  into the guide, and all cross-references (`index.rst`, `HowTos`, `GettingStarted`,
  `Tutorials`) now point at `EXAMPLES_GUIDE`.
- Documentation: The example guides and the master catalog now live inside the Sphinx
  tree (`source/guides/` and `source/EXAMPLES_GUIDE.md`) instead of the GitHub Pages
  folder, are listed in the index toctrees so they render at Read the Docs, render their
  mermaid pipeline diagrams via the new `sphinxcontrib-mermaid` dependency, and link to
  companion scripts through absolute GitHub URLs. Stale figures on the Sphinx landing
  pages were refreshed (49 modules, 893 tests, the v0.7.0 version line, and the current
  Zenodo DOI in the FAQ and index).
- `make.bat`: Fixed the inverted pyflakes gate exit-code handling that made `make lint`
  print "FAIL: undefined names found (latent runtime crashes)" on a clean tree: `findstr`
  returns 0 when a line MATCHES and 1 when nothing matches, so the undefined-name gate
  must fail on exit 0 and fall through to the budget on exit 1 (the previous check did
  the opposite). The budget step likewise captured `find /C /V ""`'s exit code, which is
  1 exactly when the finding count is zero, so a zero-finding tree failed the ratchet;
  the printed count is now captured into a variable and compared with label-based
  dispatch (no parenthesized `IF` block, matching the file-header contract), and the
  failing gate prints the offending pyflakes lines like the CI job does.
- `.github/scripts/sync_version.py`: Dropped the stale `source/index.rst` `**Version:**`
  rewrite target (the landing page no longer carries that field), which made
  `make sync-version` exit 1 on every run; the FAQ, version-eyebrow, and PyPI badge
  targets are unchanged.
- Documentation: The leftover `source/Examples.rst` orphan (its content was already
  folded into `source/EXAMPLES_GUIDE.md` but the file deletion never happened) is now
  removed, clearing the "document isn't included in any toctree" build warning.
- `source/conf.py`: The six `.. card-footer::` directives on the landing page are now
  backed by a version-safe fallback registered at setup time when the installed
  sphinx-design predates the native card-header/card-footer sub-directives (older local
  build environments printed six "Unknown directive type" ERRORS); `docs-requirements.txt`
  pins `sphinx-design>=0.8` so fresh environments use the native implementation, and
  `custom.css` styles the footer rows for both paths.
- `source/conf.py`: The nitpicky-build exemptions gained the reference targets that only
  older framework generations render: the TF 2.10-2.15-era keras base-class paths (`keras.engine.base_layer.Layer`,
  `keras.engine.training.Model`,
  `keras.utils.data_utils.Sequence`, `keras.losses.Loss`, `keras.callbacks.Callback`),
  the short-form `Image.Image` Pillow spelling, the `color spec` colormap pseudo-type,
  and `json.encoder.JSONEncoder` (the internal module path autodoc renders for
  `NumpyEncoder`'s base class), so `make docs` runs warning-clean on both toolchains.
- `HMB/TextHelper.py`: Removed the five stray leading dashes inside the Google-style
  `Parameters:`/`Returns:` fields of the `TextSemanticShield` methods; Napoleon parsed
  the dash as the field TYPE and emitted five unresolved `py:class -` cross-reference
  targets in the docs build.
- `HMB/Utils.py`: `ConvertToJsonSerializable`'s `Returns:` field now declares its
  `Any:` type prefix explicitly; Napoleon previously consumed the first sentence of the
  return description as a type annotation and emitted two unresolved cross-reference
  targets.
- `HMB/MachineLearningHelper.py`: `LightGBMClassBalancedLearner` now fits and predicts
  through identically named synthetic feature frames; LightGBM auto-generates
  "Column_i" feature names for nameless numpy inputs behind scikit-learn's back, and
  the resulting feature-name consistency mismatch warned on every `PredictProba` call ("X does not have valid feature
  names, but LGBMClassifier was fitted with feature
  names").
- `HMB/ImagesComparisonMetrics.py`: `FeatureBasedSimilarity`'s no-keypoints guard now also
  treats empty descriptor/keypoint containers as the no-features case; some OpenCV builds
  return empty tuples instead of None for keypoint-free images, which previously fell through
  to a ZeroDivisionError at the match-count normalization.
- `HMB/DataAugmentationHelper.py` and `HMB/VotingHelper.py`: Every `random.randint`
  call site now coerces its arguments with `int()`; float arguments (accepted with a
  DeprecationWarning on Python 3.10/3.11) raise TypeError outright on Python 3.12+.
- `pytest.ini`: Registered five further families of third-party deprecation noise as
  ignored (TensorFlow <= 2.15's `np.bool8` dtype-table reference, shap's astroid import
  chain, FastAPI's httpx/starlette test-client notice, the Python 3.10/3.11
  non-integer `randrange` deprecation raised from inside older scientific stacks, and
  LightGBM 4.5's internal call to scikit-learn's renamed `force_all_finite` helper), so
  the suite stays warning-clean across dependency generations.
- Citation: The README BibTeX block, the Sphinx landing page, and the GitHub Pages site
  now carry the GENERAL citation template with `<MONTH>`, `<YEAR>`, `<VERSION>`, and
  `<RECORD>` placeholder fields plus a note directing readers to fill in the values of
  the release they used (every release mints its own dynamic Zenodo DOI, so the previous
  hardcoded example went stale with each release). The Sphinx landing page gained a
  Citation section with copy-button code blocks in BibTeX, APA, IEEE, and MLA formats
  behind tabs, plus link buttons to the releases page, the Zenodo record, and
  `CITATION.cff`; `check_repo.py`'s BibTeX drift guard now validates the template's
  placeholder fields and that `CITATION.cff` still describes the current release.
- Documentation: The Sphinx landing page gained an "at a glance" facts table, a
  modules-by-domain figure, a ten-row domain map table with flagship entry points, and
  a mermaid layering diagram; `GettingStarted.rst` gained a tour-stop table and a
  mermaid tour flow; `ARCHITECTURE.md`'s module map now lists all 49 modules (seven
  v0.7.0 additions were missing) and embeds the same layering diagram.
- Version sweep: `source/conf.py`'s fallback version literals, the bug-report template
  placeholder, and the DISCLAIMER version-coverage line were bumped from 0.6.0 to
  0.7.0 (the release-dated surfaces were already current).

## [0.6.0] - 2026-12-08

### Added

- `HMB/Utils.py`: Added 17 new utility functions covering safe file writes and general-purpose
  helpers. `AtomicWriteText`, `AtomicWriteJson`, and `AtomicWriteYaml` write through a temporary
  file and an atomic `os.replace`, so concurrent readers never observe partially written files.
  `Slugify`, `TruncateText`, `FormatBytes`, and `ParseSizeString` provide string/size formatting;
  `IsIterable` and `ChunkIterable` provide iteration helpers; `RetryCall` adds exponential-backoff
  retries; `GetTimestamp` and `GetUniquePath` generate collision-free run artifacts;
  `ReadFileWithFallbackEncodings` decodes files of unknown encoding; `DeepMergeDicts` merges
  configuration trees; and `Clamp`, `Rescale`, `NormalizeList` handle numeric range mapping.
- `HMB/CompressionsHelper.py`: Added `Is7zAvailable` and `IsRarAvailable` backend probes plus
  `GetArchiveInfo`, which reports the file entries (name and uncompressed size) inside ZIP, TAR,
  7z, and RAR archives with the format inferred from the extension.
- `HMB/ImagesComparisonMetrics.py` (`ORBFeatureMatchCount`): Added an ORB-based similarity helper
  that counts descriptor matches surviving Lowe's ratio test between two images.
- `HMB/ImagesComparisonMetrics.py` (`HammingHashDistance`): Added a perceptual-hash (DCT-based)
  Hamming distance so large image sets can be screened for near-duplicates cheaply.
- `HMB/ImagesHelper.py`: Added `ComputeImageStatistics` (min/max/mean/std/median over all pixels),
  `PadToSquare` (centered padding with optional offset reporting), and `EnsureGrayscale`
  (idempotent grayscale conversion handling alpha and 3-channel inputs).
- `HMB/PerformanceMetrics.py`: Added `BalancedAccuracyScore` and `CohenKappaScore` wrappers so the
  two most requested chance-corrected classification metrics are available next to the existing
  confusion-matrix report.
- `HMB/StatisticalAnalysisHelper.py` (`GeneralStatisticsHelper.CoefficientOfVariation`): Added a
  CV method with sample/population switch and explicit guards for zero means and tiny samples.
- `HMB/MetaheuristicsHelper.py`: Added `GeneticAlgorithmOptimizer` (real-coded GA with rank
  selection, flat crossover, uniform mutation, and elitism) and `ParticleSwarmOptimizer`
  (inertia/cognitive/social PSO), both returning the best solution, its fitness, and the
  convergence history.
- `HMB/WSIHelper.py` (`ReadWSIThumbnail`): Added a whole-slide thumbnail reader that works through
  OpenSlide with a pyvips fallback and returns an RGB array at the requested size.
- `HMB/TextHelper.py`: Added `StripAccents` (Unicode NFD accent removal) and `IsBlankString`
  (whitespace-aware blank check).
- `HMB/PDFHelper.py` (`GetPDFMetadataSummary`): Added a compact, JSON-ready metadata summary (page count, title, author,
  dates, producer) for PDF documents.
- `HMB/PyTorchHelper.py`: Added `GetAutoDevice` (cuda/mps/cpu preference order) and `ModelSummary`
  (per-tensor parameter report with trainable/non-trainable totals).
- `HMB/ImagesHelper.py`: Added illumination and resolution conditioning plus spatial descriptors migrated from
  the legacy Common helpers: `CorrectIllumination`/`CorrectIlluminationFolder` (flat-field Gaussian division),
  `RescaleToMpp`/`RescaleToMppFolder` (physical microns-per-pixel rescaling), `GetTissueMask`/`IsTissueTile`
  (intensity-based foreground masking and tile keeping), `CalculateFractalDimension` (box-counting dimension of
  any binary mask), and `CalculatePairwiseDistances` (symmetric Euclidean distance matrix for point sets).
  `ConvertColorSpace` gained six codes: BGR2XYZ/XYZ2BGR, BGR2LUV/LUV2BGR, BGR2YCrCb/YCrCb2BGR.
- `HMB/DatasetsHelper.py`: Added dataset-level utilities migrated from the legacy Common helpers:
  `MergeDatasetClasses` (copy/move class folders into coarser label groups across splits), `LoadEmbeddingsLUT`
  (read a `{case: vector}` pickle lookup table with first-token class labels), `CombineEmbeddingsLUTs`
  (concat/average multiple LUTs aligned by case key, with optional persistence), and
  `GetBalancedSubsetIndices` (seeded, class-balanced index draw from any label sequence).
- **Utility-layer additions (~60 helpers across 30 modules)**: statistics gained `CalculateCorrelation`
  (Pearson/Spearman/Kendall), `CalculateCorrelationMatrix` (with heatmap), `MannWhitneyUTest`,
  `KruskalWallisTest`, and `PerformPowerAnalysis`; `PerformanceMetrics` gained
  `ComputeRegressionMetrics`, `ComputeClassificationReport`, `ComputeAUROCMultiClass`, and
  `PlotPrecisionRecallMultiClass`; image modules gained `MultiScaleSSIM`, `ComputeDifferenceMap`,
  `BatchCompareImages`, `ComputeSurfaceDice`, and `ComputeSegmentationMetricsTable`.
- **Missing write/read paths**: `ImagesHelper` gained `RotateImage`, `FlipImage`, `CropToContent`,
  `BatchProcessImages`, `BlurImage`, and `AdjustGamma`; `PlotsHelper` gained scatter/box/area/violin
  plots; `AudioHelper` gained `SaveAudio`, `PlotWaveform`, `ResampleAudio`, and
  `CalculateAudioSNR`; `VideosHelper` gained `GetVideoMetadata`, `ResizeVideo`, and
  `ConcatenateVideos`; `PDFHelper` gained `CreatePDF`, `CompressPDF`, `AddImageToPDF`, and
  `ExtractPDFOutline`.
- **Text and string utilities**: `StringsHelper` gained `GetLongestCommonSubsequence`,
  `GetLevenshteinDistance`, and `IsBalancedBrackets`; `TextHelper` gained `ExtractDates`,
  `GetNGrams`, `CalculateReadability`, and `DetectLanguageScript`; `Utils` gained `DownloadFile`,
  `ReadExcelFile`, and `GetEnvVariable`.
- **ML and explainability**: `MachineLearningHelper` gained `PerformClustering`, `SaveMLModel`/
  `LoadMLModel`, `PlotLearningCurve`, and `ComputeClassWeights`; `ExplainabilityHelper` gained
  `ComputePermutationImportance`, `PlotPartialDependence`, and `ExplainPrediction`.
- **Factory/discovery helpers**: `GetLossByName` + `ListAvailableLosses` in all three loss modules;
  `ListAvailableModels`/`ListAvailableUNetModels` for every model zoo; `GetScheduler` +
  `ListAvailableSchedulers` and `GetTFDeviceName`; `ConvertBoundingBoxFormat` +
  `ValidateYoloLabels` (YOLO); `GetWSIMetadata` (WSI); `SaveNormalizer`/`LoadNormalizer`;
  `StackingVoting` + `EvaluateVotingMethods`; `TrainAgent`/`SaveAgent`/`LoadAgent`/
  `PlotEpisodeRewards` (RL); `PlotConvergenceCurve` (metaheuristics); `NGTDMFeatures` (texture);
  `SaveAttentionMaps`; `TestArchiveIntegrity`; `ListSupportedAugmentations`;
  `GetSystemInfo`/`GetGPUInfo`.
- **Code fixes (22)**: five duplicated `SafeCall` placeholder copies replaced with the shared
  `HMB.Utils` helper; `SentenceTokeize` renamed to `SentenceTokenize` (with a deprecated alias);
  import-time `COLORS` shuffle moved to a per-call `ShuffleColors(seed)`; bare `except:` clauses
  narrowed to `Exception` (PyTorchHelper, TFHelper, MachineLearningHelper); the stale quantization
  review marker was resolved;
  `ExtractPDFTables` logs via `fprint`; `ComputeECE`'s legacy `nBins` marked deprecated;
  `HistoryPlotter` renamed `PlotTrainingHistory` (alias kept); `SaveFigureRGBA`'s hardcoded dpi
  documented; `SafeReadCsv` retry documented and logged; `BRISQUE` placement noted and re-exported
  from ImagesHelper; `ReadGeoJSONAnnotations` graceful-[] policy documented; YOLO None-return
  policy documented; `ReadVideo` raises on unreadable files; hardcoded `BestModel.pth` and
  thread-count defaults parameterized; `ParseSizeString` annotation fixed to str; dead VotingHelper
  phase code renamed; the UNet comment corrected to exact-match semantics.
- **Documentation**: docstring quote style unified to `r'''` across the 8 holdout modules (79
  docstrings); 34 docstrings gained Raises sections; Sphinx gained Architecture and Changelog pages
  plus enriched FAQ entries.
- **GitHub Pages**: refreshed test/LOC figures, added a What's-new section, a modules badge,
  per-group documentation links, a copy-paste quickstart, a client-side module filter, and a PyPI
  QR code.
- **Repository/CI**: PR template added; the CI core test list extended to the three new test files;
  the coverage ratchet rose 3 -> 16 (measured 16.44% branch coverage); a Sphinx linkcheck job was
  added to docs.yml; a `make test-migration` target added. The pyflakes budget dropped 133 -> 122.

- **Consolidated improvement batch (58 new helpers)**: statistics gained
  `ChiSquareTest`, `ANOVATest` (Levene-gated Welch fallback), `NormalityTests`,
  `PostHocTests` (Tukey + Dunn/BH), `EffectSize`, `BootstrapConfidenceInterval`,
  `FisherExactTest`, `OutlierDetection`, and `DescriptiveTable`;
  `PerformanceMetrics` gained `CohensKappa`, `BalancedAccuracy`,
  `ComputeCalibrationMetrics` (ECE+Brier+NLL), `TopKAccuracy`,
  `ComputeDetectionMetrics`, and `RocCurveData`; `ImagesHelper` gained the
  quality/threshold/cluster/pad/autocrop set; `ImagesComparisonMetrics` gained
  ORB, color-aware histograms, FSIM, and the all-metrics table;
  `ImageSegmentationMetrics` gained boundary, instance, and multi-class
  metrics; `MachineLearningHelper` gained stratified splitting, leakage
  detection, cross-validation, and feature selection; `TextHelper` gained
  keyword extraction, summarization, similarity, entity extraction, and text
  statistics; `Utils` gained `FindDuplicates`, `Retry`, `TimeIt`,
  `WriteYamlFile`, and `Flatten`; `PlotsHelper` gained ROC/CM/learning-curve
  plots and `SaveFigureBundle`; and the audio/video/PDF/explainability modules
  gained their write-and-analysis paths.
- **Bug fix**: `OptunaTuningClassificationTesting` referenced an undefined
  `pm` variable (latent `NameError`); the metrics dict is now materialized
  before use.
- **Console discipline**: 546 bare `print()` calls migrated to `fprint` across
  six pipeline modules so all library output honors `SetVerbosity`.
- **Tests**: the two per-batch improvement test files were consolidated into
  one `tests/Test_Improvements.py` (63 preserved + 37 new tests); the CI list
  and Makefile targets follow the single file.
- **HeavyTests**: the suite is now shipped with the repository (three test
  modules, 12 tests) while staying excluded from the main run —
  `pytest.ini` pins `testpaths = tests` and `check_repo.py` enforces the
  exclusion.
- **Version plumbing**: `make sync-version` +
  `.github/scripts/sync_version.py` propagate `HMB/version.py` into every
  version-literal surface; `check_repo.py` verifies page freshness (test
  count, module count, `og:description`) so the site can no longer go stale.
- **Repository/CI**: `requirements-dev.txt` (one dev-dependency list),
  `.pre-commit-config.yaml`, a `pip-audit` job, nitpicky Sphinx builds, and a
  `DEPLOYMENT.md` that ships with sdists and renders as a Sphinx page.
- **Documentation**: every public function now documents its return; new
  `APIIndex`, `SymbolsGlossary` (848 symbols), and `Deployment` pages; two new
  FAQ entries; the mypy typing-pilot section in CONTRIBUTING.
- **GitHub Pages**: refreshed `og:description` (stale 731+ figure), added
  `twitter:image` + `og:image:alt`, OS-preference dark-mode bootstrap,
  lazy QR images, docs preconnect, and a release-feed link.
- Repository governance: Added `.github/FUNDING.yml`, issue templates (`bug_report.yml`,
  `feature_request.yml`, `config.yml` with a security contact link), `stale.yml` issue/PR hygiene
  workflow, `docs.yml` documentation build workflow, and `release.yml` tag-driven release
  pipeline with a tag/version consistency guard. Added `.github/scripts/check_repo.py` (governance
  surface validation) and `.github/scripts/smoke_test.py` (module import smoke test that treats
  missing optional frameworks as skips). Added `.env.example` documenting every environment
  variable the package reads, and `.lint-warning-budget` establishing the pyflakes ratchet.

- **v0.6.0 completion round (deferred promises landed)**: the round-1 proposal items that
  never shipped under any name are now in: `GreyWolfOptimizer`, `WhaleOptimization`, and
  `HarrisHawksOptimization` (MetaheuristicsHelper); `ExportModelToONNX`, `WarmupScheduler`,
  `GradientAccumulationSupport`, and `TestTimeAugmentation` (PyTorchHelper);
  `NormalizeUnicode`, `GetGitInfo`, `GetEnvironmentReport`, and `FormatTimeDelta` (Utils);
  `MultipleComparisonCorrection` with the Bonferroni/Holm/BH trio (StatisticalAnalysisHelper);
  `TemperatureScaling` and `ComputeYoudensJ` (PerformanceMetrics); `ComputeHaarPSI`
  (ImagesComparisonMetrics); `ComputePanopticQuality` (ImageSegmentationMetrics); `RedactPDF`
  and `ConvertPDFToImages` (PDFHelper); `ReadDicomSeries` (WSIHelper, DICOM series volumes);
  and `ExtractArchive` (CompressionsHelper, one-call format-detecting dispatch).
- **v0.6.0 completion round (documentation debt)**: 133 public docstrings that lacked a
  Returns section gained one, and the five previously undocumented inner helpers are
  documented, so every return-bearing public function now declares its return contract.

### Changed

- **Dependency floors (dependabot #7-#10 plus the follow-up bumps)**: `tensorflow` minimum raised
  to `>=2.22.0` (was `>=2.12.0` in the extra and unpinned in requirements), `tensorboard` to
  `>=2.22.0` (was `>=2.12.0`), `keras` floor to `>=2.22.0` in the tensorflow extra, `tf-keras`
  pinned to `2.22.0` (was `2.21.0`), `setuptools` build requirement raised to `>=84.2.1` (was
  `>=61.0`), `trimesh` to `5.2.2` (was `4.12.2`) with extras floors moved to `>=5.2.2`, `jpype1`
  to `1.8.1` (was `1.7.1`) with extras floors at `>=1.8.1`, and `ultralytics` to `8.4.227`
  (was `8.4.220`) with extras floors raised accordingly.
- **Python version floor**: `python_requires` raised from `>=3.8` to `>=3.10`, matching the CI
  matrix (3.10/3.11/3.12) and the floors of the core scientific dependencies (`numpy>=1.26.4`,
  `scikit-learn>=1.7.2`). The 3.8/3.9 trove classifiers were removed and the README badge and
  docs prerequisites were updated to 3.10+.
- Continuous integration (`ci.yml`) now runs a dedicated `static-checks` job before the test
  matrix: full-tree byte-compilation, a pyflakes undefined-name gate, the lint budget ratchet,
  and the repository structure check. The packaging job uploads built distributions as artifacts.
- `HMB/version.py`, `setup.py`, `README.md`, `CITATION.cff`, and `source/index.rst` all now carry
  version `0.6.0`, single-sourced from `HMB/version.py`.
- `MANIFEST.in` now ships the governance documents (CITATION.cff, SECURITY.md,
  CODE_OF_CONDUCT.md, DISCLAIMER.md, ARCHITECTURE.md, ATTRIBUTION.md), the configuration files (`.env.example`,
  `.readthedocs.yaml`, `.lint-warning-budget`), and the `.github` CI surface in
  source distributions.
- `docs-requirements.txt` no longer installs the unused `sphinx-rtd-theme`; the documentation
  builds with `furo` (the theme `source/conf.py` actually selects).
- `.readthedocs.yaml` modernized: ubuntu-24.04 image, Python 3.12 toolchain, and PDF/HTMLZIP
  output formats enabled.
- `.github/dependabot.yml`: enabled the `github-actions` ecosystem now that the repository ships
  a full workflow suite.

### Fixed

- `HMB/HandCraftedFeatures.py` (`ShapeFeatures3D`): Fixed a latent `NameError` — `trimesh` was
  used to build the marching-cubes mesh but never imported. The import now happens lazily inside
  the function, so the optional 3D dependency is only required when 3D shape features are
  requested.
- `HMB/ImagesComparisonMetrics.py` (`GradientMagnitudeSimilarityDeviation`): Fixed a latent
  `NameError` — the metric referenced an undefined `sobel` helper. Gradients are now computed
  with `cv2.Sobel` (CV_64F, ksize=3), matching the module's existing OpenCV conventions.
- **Mutable default arguments removed from 16 public APIs** (shared-list/dict bugs): the
  defaults were replaced with `None` sentinels plus a per-call copy, preserving the documented
  default behavior exactly. Affected functions: `MachineLearningHelper.GetFilteredClassifiers`,
  `GetFilteredRegressors`, `GetMLClassificationModelObject`, `GetMLRegressorModelObject`,
  `OptunaTuningClassificationTesting`, `OptunaTuningClassificationTrials`,
  `OptunaTuningClassificationTrialsStatistics`, `TFHelper.TrainPretrainedAttentionModelFromDataFrame`,
  `EvaluatePretrainedAttentionModelFromDataFrame`, `CompileTrainTFUNetModel`,
  `PyTorchTrainingPipeline.ImageryInferenceWithPlots`, `StatisticalAnalysisHelper.Percentiles`,
  `PlotMetrics`, `WSIHelper.FreeFormDeformationHandler`, `ImagesHelper.ReadVolumeSpecificClasses`,
  `FreeFormDeformationImproved`, `AttentionMapsHelper.HuggingFaceModel` (mean/std lists), and
  `DatasetsHelper.__init__` (`requiredSplits` set).
- `HMB/Utils.py` (`LoadYaml`): switched from `yaml.load(..., Loader=yaml.FullLoader)` to
  `yaml.safe_load`, preventing arbitrary object construction from untrusted YAML files.
- `HMB/Utils.py` (`SaveYaml`): fixed a nested double-open — the non-safe branch opened the
  target file a second time inside the outer `with`, truncating the outer handle and leaking it.
  The file is now opened exactly once for both dumpers.
- `HMB/Utils.py` (`WriteTextFile`, `ReadTextFile`, `LoadYaml`, `SaveYaml`): all text-mode file
  operations now pass `encoding="utf-8"` explicitly so non-ASCII content round-trips identically
  on every platform instead of depending on the locale default.
- `HMB/YOLOHelper.py` (two sites): fixed environment variable mangling — CamelCase keys were
  uppercased directly (`CudaVisibleDevices` -> `CUDAVISIBLEDEVICES`, an invalid variable that
  libraries silently ignore). Keys are now converted to the underscore form the underlying
  libraries read (`CUDA_VISIBLE_DEVICES`, `CUDA_LAUNCH_BLOCKING`, `TORCH_USE_CUDA_DSA`).

- `HMB/AudioHelper.py`: Fixed two latent `NameError` crashes — `SplitAudio` and
  `ComputeSpectrogram` referenced a module-level `os` that was only imported as a
  function-local `_os` alias elsewhere in the file. `os` is now imported at module scope (and the `_os` alias removed).
- `CITATION.cff`: Fixed the stale DOI — the identifiers block still pointed at the v0.4.0
  Zenodo record (10.5281/zenodo.22961799) while every other surface carries the current
  concept DOI (10.5281/zenodo.19860289).
- `HMB/PyTorchHelper.py` (`TestTimeAugmentation`): Fixed the inverse-transform table for the
  dihedral variants (transposeFlipH/V pairs are mutual inverses), and device inference no
  longer raises on parameter-free models.

- `HMB/PlotsHelper.py` (`PlotBoxPlot`): Fixed the `TypeError: boxplot() got an unexpected keyword
  argument 'labels'` on matplotlib >= 3.9 — the tick-label argument is now passed under its current
  name (`tick_labels`) with the legacy spelling as a fallback, so the helper works from old
  versions through 3.11 where the old name is removed.
- `HMB/PyTorchHelper.py` (`ExportModelToONNX`): Fixed the hard dependency crash on torch>=2.15 —
  `torch.onnx.export` imports `onnxscript` unconditionally in its dynamo exporter, raising
  `ModuleNotFoundError` in environments without it. The helper now falls back to the legacy
  TorchScript exporter (`dynamo=False`) automatically and only raises a clear, actionable error
  when even that path is unavailable; `onnxscript` was also added to the `pytorch` extra.
- Sphinx build errors (6 errors, 14 warnings — now 0/0): the `heading_offset` include option (myst-parser v5.2 supports
  it only in the hyphenated `heading-offset` form, and only inside
  Markdown) was replaced by converting `Architecture.rst`/`Changelog.rst` into myst `.md` wrappers
  — this also fixes the empty `Architecture.html`/`Changelog.html` pages; the SymbolsGlossary
  header row declared 3 columns while body rows have 4 (added the missing `Page` header);
  `index.rst` carried stray toctree lines and a dangling underline under "Getting Help"; a bare
  `coef_` in `GetFeatureImportances` was an RST reference; the duplicate-definition myst warnings
  from the empty `[//]: # ()` template comments in the changelog scaffold were removed; and the
  docutils definition-list warnings (broken multi-line `Raises:`/`Parameters:` continuations in
  six docstrings) were joined into single lines.
- Documentation: the `Deployment` page was removed with all of its mentions (index toctree,
  APIIndex pointer, README quick table row, Makefile comment) — release procedures live in the
  repository release workflow itself, and the page had no matching source document.

- `HMB/PyTorchHelper.py` (`ExportModelToONNX`): The export now preflights the ONNX exporter
  packages before calling torch, so an environment missing them raises one actionable
  `ModuleNotFoundError` naming the missing packages and the install command (`pip install onnxscript onnx`) instead of a
  deep traceback from torch internals — the legacy
  TorchScript exporter also requires `onnx` to serialize the graph, not just `onnxscript`.
  `onnx>=1.16.0` was added to the `pytorch` extra alongside `onnxscript`, and the export round-trip
  test now skips its load assertions when the optional ONNX stack is absent while still asserting
  the clear error path.
- `make.bat`: Rewritten to mirror the Makefile gates on Windows instead of the stock Sphinx-only
  template: `make docs` now runs the actual HTML build (`python -m sphinx -b html source
  build\html`) — previously any non-Sphinx target fell through to `sphinx-build -M docs`, which
  failed with "Builder name docs not registered" — and `test`, `fast-test`, `test-migration`,
  `lint` (pyflakes budget + undefined-names gate), `type`, `check`, `smoke`, `coverage`,
  `build`/`wheel`, `clean`, and `sync-version` all match their Makefile counterparts.

- `make.bat` (lint target): The gate now fails loudly when `pyflakes` is not
  installed instead of silently printing `No module named pyflakes` and reporting a
  false `0`/`OK` — the preflight `python -m pyflakes --version` check exits with an
  actionable install hint. `pyflakes` was also added to `docs-requirements.txt` so
  documentation environments can run the same lint gate locally.
- `source/modules.rst`: Converted to an orphan page (table-of-links, no toctree).
  It previously repeated all 44 module entries from the `index.rst` toctree, which
  emitted 44 "document is referenced in multiple toctrees" consistency warnings on
  every `make docs` run; the canonical navigation stays in `index.rst`.
- `source/index.rst`: Landing-page redesign in the numpy/scikit-learn style: badge
  row extended with the Read the Docs and Zenodo DOI badges, tabbed quick-start (install / first five minutes / jump to
  API), six `sphinx-design` capability cards
  with per-domain deep links, a five-minute runnable example, and a card-based
  "where to go next" grid; the navigation reorganized into Getting Started /
  Reference / API Reference toctree captions.
- `docs/index.html` (GitHub Pages landing page): Added valid JSON-LD structured data (`SoftwareApplication` + `Person`
  with the author's verified ORCID, Google Scholar,
  and ResearchGate profiles), `og:site_name` / `og:logo`, and an `author` link to the
  portfolio; `README.md` gained the Buy Me A Coffee sponsor badge aligning with
  `.github/FUNDING.yml` and the site's support section.

- CI test collection on framework-free runners: the core-subset pytest command
  no longer imports torch/tensorflow at collection time. The framework-dependent
  test classes (`TestFactoryHelpers`, `TestExplainabilityAdditions`, the
  `testPyTorchAdditions`/`testExplainabilityAdditions`/`testReadDicomSeries`/
  `test_save_attention_maps` methods, and the `DatasetsHelper` classes of
  `Test_Migration_Additions`) moved to two new heavy-lane files
  `HeavyTests/Test_Framework_Improvements.py` and `HeavyTests/Test_Migration_Heavy.py`.
  `ci.yml` installs the light-optional dependencies the core subset exercises (reportlab, pymupdf, openpyxl, soundfile,
  librosa, seaborn); `setup.py` gained
  `reportlab` in the `pdf` extra, `soundfile` in `audio`, and
  `reportlab`/`openpyxl`/`soundfile` in `all`.
- `make.bat` (lint target): the file list is now built with a `for` loop over
  `HMB\*.py` (cmd.exe does not glob and pyflakes does not either — the raw
  `HMB\*.py` argument produced "Invalid argument" noise); `SETLOCAL` enables
  delayed expansion for the appended list.
- `.github/workflows/gh-pages.yml`: `actions/configure-pages@v5` now runs with
  `enablement: true`, creating the Pages site when the repository has never
  had Pages enabled (the "Get Pages site failed … Not Found" failure).
- `.github/workflows/docs.yml`: the docs build installs the CPU builds of
  torch/torchvision and tensorflow-cpu plus the module-level framework
  dependencies (clip, timm, pennylane, openslide, tqdm) so the 19
  framework-module pages autodoc real APIs instead of failing to import —
  the build reaches 0 warnings (verified in an equivalent local environment).
- Test-lane targets aligned: `make fast-test` and `make.bat fast-test` now run
  the exact CI core subset; a new `heavy-test` target runs the extracted heavy
  lane. `HeavyTests/README.md` documents the two-lane contract (no
  `tests/Test_*.py` file may import frameworks at module level), and the
  README/CONTRIBUTING/site test figures now state the measured counts: 815
  main-suite tests plus the 30-test heavy lane (845 combined).

- Security (CodeQL py/tarslip, high): `ExtractFileUsingTarfile` now applies the
  PEP 706 `data` filter unconditionally (previously only on Python 3.12+), with a
  fail-closed per-member destination containment check for interpreters where the
  `filter` parameter is unavailable — no branch extracts an unfiltered archive.
  Four malicious-tar regression tests now cover path traversal, absolute paths,
  symlink escapes, and benign extraction.
- CI coverage gate: the core-subset lane now passes `--cov-fail-under=9`
  (measured 9.71% on the torch-less runner, where the 19 framework modules count
  as 0% in the denominator) instead of inheriting the full-suite 16% ratchet,
  which stays authoritative via `make coverage`.
- Docs linkcheck: all links now resolve (0 broken; 124 working). Fixes: the 22
  librosa docstring URLs moved to the new `/api/generated/` path; the intersphinx
  torch inventory pinned to the 2.15 docs (the `stable` URL is a JS redirect stub,
  so all anchor links failed); the index cards' `:class-title:` option realigned (it was parsed as part of the `:link:`
  value) and links `.html`-suffixed; the
  CHANGELOG release links now use the real tag names (`v.0.2.0`/`v.0.3.0`/`v.0.4.0`)
  and point unpublished ranges at the releases/compare pages; the FAQ Zenodo
  placeholder and the `DownloadFile` `example.com` example replaced with real,
  verified URLs. `linkcheck_ignore` covers bot-hostile hosts only (ResearchGate
  403, old CiteSeerX, web.archive.org rate limits). The linkcheck CI job installs
  the package dependency stack it needs to import the modules it checks.
- GitHub Pages site: the "What's new in 0.6.0" section now presents the release
  highlights as four themed cards (statistics & metrics, deep learning scaffolding,
  write paths & I/O, optimization & quality) instead of dense prose, and "Docs by
  module group" is a six-card grid consistent with the site's card design
  language — replacing nine unstyled default-blue links. Both sections follow the
  site's tokens (cards, hover states, dark theme) and stay responsive (375px/768px/1280px verified, no horizontal
  overflow).

- Security (CodeQL py/tarslip, high, follow-up): the pre-filter fallback branch
  no longer calls `tar.extractall` at all — it extracts member-by-member through a
  validated destination path and now also refuses symlink and hardlink members (a link can point outside the destination
  even after path validation). The
  four malicious-tar regression tests cover both branches, plus four dedicated
  fallback-branch tests (simulated `filter`-less interpreter).
- Dependencies (Dependabot #8-#14, all applied): `actions/setup-python` v5 -> v7 (7 sites), `actions/stale` v9 -> v11,
  `softprops/action-gh-release` v2 -> v3;
  pip: `tensorflow>=2.22.0`, `tensorboard>=2.22.0`, `trimesh==5.2.2`,
  `jpype1==1.8.1`, `ultralytics==8.4.228`, `tf-keras==2.22.0`, `onnx==1.23.2`,
  `onnxscript==0.7.2`, `keras>=2.22.0` (cuda reqs).
- Documentation (top-tier overhaul): new Tutorials page — five runnable tutorials (image preprocessing & similarity,
  segmentation scoring, statistical testing,
  end-to-end PyTorch training, text/PDF utilities), every snippet verified against
  the real APIs; new How-Tos page — nine focused recipes (reproducibility, SSIM/
  PSNR, IoU/Dice, confusion-matrix metrics, test selection, safe archive
  extraction, Arabic normalization, PDF text, scheduler factories); both wired
  into the grouped sidebar; `custom.css` polished (rounded code blocks,
  theme-aware tables, admonitions, sidebar, search box).
- GitHub Pages (top-tier polish): the module filter now actually works — chips
  and group cards filter live with an aria-live count badge (the old filter had
  zero filterable targets); a GitHub star button with live count fetch and
  graceful fallback; anchored sections clear the sticky header (`scroll-margin-top`); filter input is theme-aware
  instead of hardcoded inline
  colors; all verified at 375/768/1280px, in dark mode, and through the Pages
  workflow's own link/asset validation.

### Security

- `LoadYaml` now uses `yaml.safe_load` (see Fixed). The change removes the only unsafe
  deserialization path in the package's public API.

### Maintenance

- Established the lint warning budget (`.lint-warning-budget`) at the 2026-12-08 baseline of 331
  non-undefined-name pyflakes findings; the CI ratchet only allows the number to decrease.

### Housekeeping

- The two leftover per-round test files (`tests/Test_Improvements_Round1.py`,
  `tests/Test_Improvements_Round2.py`) were deleted: every one of their 63 tests was
  already merged into `tests/Test_Improvements.py`, so the suite ran them twice. The
  "one consolidated improvements suite" claim now matches the tree.
- `check_repo.py` gained a README-BibTeX <-> CITATION.cff version/DOI guard (`CheckReadmeBibtexMatchesCitation`) so the
  DOI drift class of bug fails CI loudly.
- The CI pinned test list in `ci.yml` now carries the sync note pointing at `make
  fast-test` and the suite inventory, so a new `Test_*.py` file cannot silently not run.
- `MANIFEST.in`, `check_repo.py`, `source/Deployment.rst`, and the Makefile no longer
  reference the external `DEPLOYMENT.md` (the file never shipped in the archive; the
  Sphinx `Deployment` page is now the authoritative guide).

## [0.5.0] - 2026-11-30

### Added

- `HMB/ImagesHelper.py` (`ExploreImageMetadata`): Added a new comprehensive function to extract detailed image metadata
  and properties. It gathers file statistics, PIL attributes (format, mode, dimensions), pixel data analysis (data type,
  shape, min/max/mean values), and EXIF data. It also includes optional deep metadata extraction via `pyvips` (if
  installed) to capture bands, band format, color interpretation, resolution (pixels/mm), ICC profiles, and
  multi-page/pyramidal image properties.
- `HMB/WSIHelper.py`: Added standard type hinting imports (`List`, `Dict`, `Any`) from the `typing` module to enhance
  code clarity, improve IDE support, and facilitate static type checking.
- `HMB/YOLOHelper.py` (`ExportToOpenVino`): Added a new function to export trained YOLO models to the OpenVINO
  Intermediate Representation format. The helper supports configurable input size, half precision, and task type,
  validates the exported candidate path, and copies the generated model to the requested output location.
- `HMB/YOLOHelper.py` (`ExportToTensorRt`): Added a new function to export trained YOLO models to the TensorRT engine
  format. The helper supports configurable input size, half precision, workspace size, and task type, validates the
  exported candidate path, and copies the generated engine to the requested output location.
- `HMB/YOLOHelper.py`: Added `Optional` and `Tuple` type-hinting imports from the `typing` module, along with the `os`
  import, to support the new model export helper functions.
- `HMB/CompressionsHelper.py` (`CompressionsHelper.CompressFileUsingZipfile`): Added a new method to compress a
  directory or a single file into a `.zip` archive using the standard library `zipfile` module with `ZIP_DEFLATED`
  compression. Directory sources are walked recursively, and relative arc names are preserved so that the original
  folder structure is retained inside the archive.
- `HMB/CompressionsHelper.py` (`CompressionsHelper.CompressFileUsing7zfile`): Added a new method to compress a directory
  or a single file into a `.7z` archive using the optional `py7zr` package. The method writes directories via `writeall`
  and single files via `write`, and raises a descriptive `ImportError` when `py7zr` is unavailable.
- `HMB/CompressionsHelper.py` (`CompressionsHelper.CompressFileUsingTarfile`): Added a new method to compress a
  directory or a single file into a tar archive using the standard library `tarfile` module. A configurable `mode`
  argument supports `w:gz` (gzip, default), `w:bz2` (bzip2), and `w:xz` (xz) compression, with the source added under
  its base name as the archive root.
- `HMB/CompressionsHelper.py` (`CompressionsHelper.CompressFileUsingRarfile`): Added a new method to compress a
  directory or a single file into a `.rar` archive using the optional `rarfile` package. Directory sources are walked
  recursively with relative arc names preserved, and a descriptive `ImportError` is raised when `rarfile` is
  unavailable.
- `HMB/CompressionsHelper.py` (`CompressionsHelper`): Introduced a unified compression interface exposing parallel
  `zip`, `7z`, `tar`, and `rar` compression methods with a consistent `source`/`destination` signature, alongside a
  configurable compression mode for tar archives, to allow format selection without altering calling code.
- `HMB/PerformanceMetrics.py` (`PlotTrainingLossLog`): Added a new function to plot training and validation loss on a
  logarithmic scale for better visualization of loss trends. The function supports configurable figure size, font size,
  and optional saving, displaying, and returning of the matplotlib figure object.
- `HMB/PerformanceMetrics.py` (`PlotMetricRadar`): Added a new function to plot a radar chart to visualize multiple
  normalized metric values on a polar axis. It provides options for custom line and fill colors, figure sizing, and
  optional saving, displaying, and returning of the matplotlib figure object.
- `HMB/PyTorchTabularModelsZoo.py` (`HierarchicalMultiTaskHead`): Added a new multi-task classification head over a
  hierarchy of label levels. Each level has its own linear classifier applied to the same shared representation, with
  per-level loss weights stored as buffers for device mobility.
- `HMB/PyTorchTabularModelsZoo.py` (`AttentionFusionGate`): Added an attention-gated fusion module for K branch
  embeddings. The gate is computed by an MLP over concatenated branch embeddings, producing per-dimension sigmoid gates
  that multiplicatively modulate the features.
- `HMB/PyTorchClassificationLosses.py` (`ClassBalancedSupervisedContrastiveLoss`): Added a new loss function
  implementing supervised contrastive learning augmented with effective-number reweighting for long-tailed
  representation learning.
- `HMB/PyTorchClassificationLosses.py` (`OrthogonalityRegularizer`): Added a Frobenius-norm orthogonality penalty
  function across multiple weight matrices to prevent representation collapse in multi-head architectures.
- `HMB/PyTorchHelper.py` (`GradientReversalFunction`, `GradientReversalLayer`): Added a static autograd function and
  its corresponding `nn.Module` wrapper for DANN-style gradient reversal. The layer supports a callable lambda schedule
  to anneal the reversal coefficient over training steps.
- `HMB/MachineLearningHelper.py` (`ThreeStageFeatureEliminationCascade`): Added a new composite feature selection
  function that combines filter (Mutual Information), wrapper (SHAP-based recursive elimination), and embedded (L1
  Elastic-Net) methods into a robust three-stage cascade for advanced tabular data pipelines.
- `HMB/PyTorchHelper.py` (`LoadPretrainedViTWeights`): Added a new function to load pretrained ImageNet weights into
  custom Vision Transformer models. It features robust key mapping for patch embeddings, class tokens, and normalization
  layers, automatic positional embedding interpolation for varying spatial sequence lengths, and optional classification
  head weight transfer.
- `HMB/ResourceMonitorHelper.py` (`ResourceMonitor`): Added a new background sampler class to record wall-clock time,
  power draw, energy consumption, and CO2 estimates. It integrates instantaneous power readings over time and supports
  graceful degradation when `psutil` or `pynvml` are unavailable.
- `HMB/ResourceMonitorHelper.py` (`PhaseTimer`): Added a context manager that records named execution phases
  (e.g., "Training", "Evaluation") within a `ResourceMonitor` instance for granular pipeline stage attribution.
- `HeavyTests/`: Added a local-only heavy test suite directory holding the sixteen framework-dependent test files that
  load PyTorch, TensorFlow, Ultralytics, or timm. The directory is excluded from version control and from default test
  discovery so the main suite stays fast, and it is documented in its own `HeavyTests/README.md` guide.
- `HeavyTests/README.md`: Added a dedicated guide explaining the purpose of the heavy suite, its framework
  prerequisites,
  its sixteen test files, and how to execute it explicitly with `pytest -q HeavyTests/`.
- `.github/dependabot.yml`: Added the first Dependabot configuration for the repository, enabling weekly `pip`
  dependency
  checks over the root manifests, grouping patch and minor updates into consolidated pull requests, assigning the
  repository owner as reviewer, and deliberately ignoring the CUDA-pinned `torch`, `torchvision`, and `torchaudio` pins
  that are managed by hand.
- `pyproject.toml`: Added a PEP 517/518 build-system declaration so the package builds through
  `setuptools.build_meta` with modern tooling, while the package metadata intentionally remains declared in `setup.py`.
- `HMB/version.py`: Added a dedicated single-source version module declaring `__version__ = "0.5.0"`. The string is now
  consumed by `setup.py`, `HMB/__init__.py`, `HMB/Examples/__init__.py`, and the Sphinx configuration in
  `source/conf.py`, eliminating the previously duplicated version literals across the repository.
- `tests/conftest.py`: Added a pytest configuration fixture that forces the non-interactive `Agg` Matplotlib backend so
  test runs never attempt to open GUI windows in headless or continuous-integration environments.

### Changed

- `HMB/WSIHelper.py` (`ExtractRandomTilesFromImages`): Replaced the underlying image I/O engine from `pyvips` to
  `Pillow` (`PIL`) to simplify memory management and streamline the tile extraction process. Added explicit RGB to BGR
  color space conversion to stay compatible with OpenCV background filtering. Enhanced error handling by
  incorporating `traceback` for detailed debugging and replaced standard `print` statements with `fprint` for
  consistent, formatted logging.
- `HMB/WSIHelper.py`: Replaced standard `print` statements with the custom `fprint` function imported from `HMB.Utils`
  to ensure consistent, formatted, and centrally controlled console output across the module.
- `Examples/Machine_Learning_Classification_Pipeline.py`: Refactored the script to import and utilize the `fprint`
  function from `HMB.Utils`, thereby eliminating the redundant local print function wrapper that previously forced
  `flush=True` on all outputs.
- `Examples/Machine_Learning_Classification_Pipeline.py`: Enhanced exception handling by importing `traceback` and
  utilizing `fprint` to log both the error message and the full stack trace (`traceback.format_exc()`), replacing the
  previous basic error catch for improved debugging.
- `HMB/PyTorchClassificationModelsZoo.py` (`BuildViTModel`): Updated the Hugging Face Hub model identifier for the
  `SwinTransformerV2` architecture from `"hf-hub:timm/swinv2_base_window12to16_192to256_22kft1k"` to the standardized
  `"hf-hub:timm/swinv2_base_window12to16_192to256.ms_in22k_ft_in1k"` to ensure correct and reliable model loading.
- `HMB/MachineLearningHelper.py`: Forced the non-interactive `Agg` Matplotlib backend by setting `MPLBACKEND` and
  calling `matplotlib.use("Agg", force=True)` before importing `pyplot`, preventing Tkinter backend initialization
  during tuning and testing workflows.
- `HMB/MachineLearningHelper.py` (`OptunaTuningClassification.ObjectiveFunction`): Added `plt.close("all")` after saving
  and closing the confusion-matrix figure to release remaining Matplotlib figures and reduce GUI-related resource leaks.
- `HMB/MachineLearningHelper.py` (`PerformOutlierDetection`): Converted outlier masks to boolean arrays and added a
  safeguard that retains all samples when outlier detection marks every sample as an outlier.
- `HMB/MachineLearningHelper.py` (`OptunaTuningClassificationTrialsStatistics`): Added a new `includeFigures` parameter
  to allow selective generation of performance plots (e.g., "ROCurve", "PRCurve", "AllMetrics", "AllSystemsMetrics",
  or "All"), providing finer control over the output figures.
- `HMB/MachineLearningHelper.py` (`OptunaTuningClassificationTesting`): Added a new `includeFigures` parameter to allow
  selective generation of performance plots (e.g., "ConfusionMatrix", "ROCurve", "PRCurve", etc.), providing finer
  control over the output figures.
- `HMB/MachineLearningHelper.py` (`OptunaTuningClassificationTrials`): Added a new `includeFigures` parameter to allow
  selective generation of performance plots during multiple trials of inference, providing finer control over the output
  figures.
- `HMB/Utils.py` (`Logger`): Updated the class documentation and added a new first `name` argument to `Logger.__init__`,
  defaulting to the module `__name__`, to allow explicit logger naming and clearer logger initialization.
- `HMB/PlotsHelper.py` (`SaveMatplotlibFigure`): Improved output path extension handling by explicitly supporting
  extensionless paths, `.pdf` paths, `.png` paths, and other extensions. The function now consistently derives companion
  PDF and PNG save paths based on the requested output path.
- `HMB/YOLOHelper.py` (`ExportYOLO2ONNX`): Extended the ONNX export configuration by adding `task`, `dynamic`, and
  `simplify` parameters. The export arguments are now passed through a dictionary, enabling configurable YOLO task
  selection, dynamic axes, and ONNX simplification.
- `HMB/PerformanceMetrics.py` (`HistoryPlotter`): Refactored the curve smoothing logic to correctly apply exponential
  moving average to the plotted data and prevent `IndexError` when training and validation arrays have mismatched
  lengths. Fixed a resource management bug where a closed figure was returned by explicitly tracking and returning the
  active figure object. Additionally, corrected the docstring example to use the valid `save` parameter instead of the
  non-existent `doSave`.
- `HMB/ExplainabilityHelper.py` (`CAMExplainerPyTorch.CreateAnnotatedVisualization`,
  `CAMExplainerTensorFlow.CreateAnnotatedVisualization`): Added an `addFooter` parameter to optionally append a
  descriptive footer text to the generated annotated CAM visualizations, explaining the color mapping and visualization
  scope.
- `HMB/ExplainabilityHelper.py` (`CAMExplainerPyTorch.ProcessImage`, `CAMExplainerTensorFlow.ProcessImage`): Updated to
  pass the instance-level `addFooter` configuration to the `CreateAnnotatedVisualization` method, ensuring consistent
  footer rendering based on class initialization.
- `tests/` and `HeavyTests/`: Moved the sixteen framework-dependent test files (`SmokeTest_PyTorchHelper`,
  `SmokeTestDatasetBalancing`, `Test_AttentionMapsHelper`, `Test_DatasetsHelper`, `Test_EmbeddingsToTextHelper`,
  `Test_ExplainabilityHelper`, `Test_ImagesToEmbeddings`, `Test_Initializations`, `Test_PyTorchClassificationLosses`,
  `Test_PyTorchHelper`, `Test_PyTorchSegmentationLosses`, `Test_TFAttentionBlocks`, `Test_TFHelper`,
  `Test_TextGenerationMetrics`, `Test_WSIHelper`, and `Test_YOLOHelper`) out of the main suite so a default run no
  longer pays the PyTorch/TensorFlow import cost; the files remain available locally under `HeavyTests/`.
- `pytest.ini`: Restricted test discovery to the `tests` directory, declared the `Test_*.py`, `test_*.py`, and
  `SmokeTest*.py` file patterns so a bare pytest run actually collects the suite, and registered the `slow` marker for
  opt-in heavy-resource test selection.
- `setup.py`: Replaced the hard-coded `version="0.4.0"` literal with a single-sourced read from `HMB/version.py`
  using a regular expression, so future releases change exactly one file.
- `HMB/__init__.py` and `HMB/Examples/__init__.py`: Replaced the duplicated `__version__` literals with imports of the
  centralized `HMB/version.py` module.
- `source/conf.py`: Updated the fallback `version`/`release` strings from `0.4`/`0.4.0` to `0.5`/`0.5.0` used when
  the external `HMB/version.py` source file is unavailable.
- `README.md`: Updated the release badge and both citation entries to `v0.5.0`, and rewrote the Testing section to
  document the two-tier suite (main and heavy), the exact commands, and the measured passing counts.
- `.gitignore`: Added the `HeavyTests/` directory, the `tests/TestResults.txt` runner output artifact, and `.vscode/`
  workspace files to the ignored set.

### Fixed

- `HMB/WSIHelper.py` (`ExtractRandomTilesFromImages`): Resolved the "buffer is too small for requested array" error that
  occurred when attempting to reshape compressed `pyvips` byte buffers into raw numpy arrays. This was fixed by
  transitioning to direct `PIL` image cropping and native numpy array conversion, eliminating intermediate buffer size
  mismatches entirely.
- `HMB/MachineLearningHelper.py` (`OptunaTuningClassificationTesting`): Fixed a `TypeError` (
  `object of type 'int' has no len()`) during metric reporting by explicitly converting `classLabels` to strings before
  passing them to `classification_report`. Additionally, corrected a misleading log message to reference
  `finalHistoryFile` instead of `testingResultsPath` when a history file is not found.
- `HMB/MachineLearningHelper.py` (`PerformOutlierDetection`): Fixed the zero-sample training failure that raised
  `ValueError: Found array with 0 sample(s) (shape=(0, 15)) while a minimum of 1 is required by Normalizer` by
  preventing outlier detection from returning an empty training set.
- `HMB/MachineLearningHelper.py` (`PerformOutlierDetection`): Fixed `ZScore` outlier detection for zero-variance
  features by replacing zero standard deviations with `1.0`, avoiding `NaN` scores and accidental removal of all
  samples.
- `HMB/MachineLearningHelper.py`: Fixed Tkinter threading errors, including
  `RuntimeError: main thread is not in main loop` and `Tcl_AsyncDelete: async handler deleted by the wrong thread`, by
  using a non-interactive Matplotlib backend and closing all figures after trial execution.
- `pytest.ini` (test discovery): Fixed the silent zero-collection defect where a bare `pytest -q` command collected no
  tests at all because the CamelCase suite file names (`Test_*.py`, `SmokeTest*.py`) were never declared as
  `python_files` patterns; the command reported "no tests ran" while being advertised in the README as the
  recommended way to run the suite. A bare `pytest -q` now collects and runs all 476 main-suite tests.
- `HMB/CompressionsHelper.py` (`ExtractFileUsingTarfile`): Added the `filter="data"` argument to `tarfile.extractall()`
  for Python 3.12+ to suppress the `DeprecationWarning` regarding default tar extraction behavior and ensure forward
  compatibility with Python 3.14 security defaults. Included a version check to maintain backward compatibility with
  older Python versions.

## [0.4.0] - 2026-09-25

### Added

- `requirements.txt`: Added `imagecodecs==2026.1.14` to the dependency list.
- `Examples/Apply_Multi_Channel_Feature_Extractor_On_Dataset.py`: Added a new example script for applying the
  multi-channel feature extractor to a dataset.
- `HMB/DatasetsHelper.py` (`FindCsvFile`): Added a new utility function to recursively search for and return the path of
  the first CSV file found within a given input directory.
- `HMB/DatasetsHelper.py` (`SafeReadCsv`): Added a robust function to read a CSV file into a pandas DataFrame. The
  function gracefully handles potential `low_memory` warnings by automatically retrying the read operation without the
  flag if an exception occurs.
- `HMB/PlotsHelper.py` (`EfficiencyPlotter`): Added a new comprehensive class for generating model efficiency profiling
  visualizations. It includes methods to plot multi-metric Pareto fronts, parameter counts, latency comparisons, stacked
  memory breakdowns, GFLOPs, throughput, and memory efficiency, all featuring automatic value labeling above bars for
  enhanced readability.
- `HMB/Utils.py` (`Logger`): Added a comprehensive `Logger` class for configurable logging. It supports console output
  with distinct status icons for info, warning, error, critical, success, and question, and it supports optional file
  logging with automatic directory creation.
- `HMB/PyTorchHelper.py` (`CheckpointSaver.GetBestCheckpointPath`): Added a new method to retrieve the file path of the
  best checkpoint saved so far.
- `HMB/StatisticalAnalysisHelper.py` (`PlotMetrics`): Added `xLabelAlignment` (`str`, optional): Alignment of x-axis
  labels (e.g., `"center"`, `"right"`, `"left"`). Updated all `plt.xticks` calls in this function to include
  `rotation=xTicksRotation, ha=xLabelAlignment`.
- `Examples/PhikonV2_Embeddings_Extraction.py`: Added a new example script for extracting Phikon V2 embeddings from a
  dataset using `TransformersEmbeddingModel` and saving the results as Pickle and CSV files.
- `HMB/Utils.py` (`ConvertToCamelCase`): Added a new utility function to convert a string to CamelCase format,
  automatically handling spaces or underscores as word delimiters.
- `HMB/ExplainabilityHelper.py` (`CAMExplainerPyTorch`): Added `ComputeAttentionRolloutSaliency`,
  `ComputeHiResCamSaliency`, `ComputeViTGradCamSaliency`, `ComputeRISE`, `ComputeFeatureAblation`,
  `ComputeViTXGradCamSaliency`, and `ComputeViTEigenCamSaliency` methods for generating Vision Transformer attention
  rollouts, HiRes-CAM, ViT Grad-CAM, RISE, Feature Ablation, ViT XGrad-CAM, and ViT Eigen-CAM heatmaps. Added
  `"hirescam"`, `"attentionrollout"`, `"rise"`, `"featureablation"`, `"vitgradcam"`, `"vitxgradcam"`, and
  `"viteigencam"` to the supported techniques list.
- `HMB/ExplainabilityHelper.py` (`CAMExplainerTensorFlow`): Added `ComputeAttentionRolloutSaliency`,
  `ComputeHiResCamSaliency`, `ComputeViTGradCamSaliency`, `ComputeRISE`, `ComputeFeatureAblation`,
  `ComputeViTXGradCamSaliency`, and `ComputeViTEigenCamSaliency` methods for generating attention rollouts, HiRes-CAM,
  ViT Grad-CAM, RISE, Feature Ablation, ViT XGrad-CAM, and ViT Eigen-CAM heatmaps in TensorFlow models. Added
  `"hirescam"`, `"attentionrollout"`, `"rise"`, `"featureablation"`, `"vitgradcam"`, `"vitxgradcam"`, and
  `"viteigencam"` to the supported techniques list.
- `HMB/ImagesToEmbeddings.py` (`ExtractEmbeddingsTransformers`): Added a new function to extract embeddings from a
  dataset folder using the `TransformersEmbeddingModel`, featuring batch processing with progress bars, fallback
  mechanisms, and automatic memory cleanup.
- `HMB/ImagesToEmbeddings.py` (`TransformersEmbeddingModel.GetEmbedding`): Added `normalizeEmbedding` (bool) and
  `usePatchTokens` (bool) parameters to support L2 normalization and concatenation of the CLS token with the mean of
  patch tokens, respectively.
- `HMB/ImagesToEmbeddings.py` (`ExtractEmbeddingsTimm`): Added `normalizeEmbedding`, `patchTokenStartIndex`,
  `modelKwargs`, `customTransform`, `isPooledOutput`, and `autocastDtype` parameters to support diverse architectures
  (e.g., `H-optimus-0`, `Virchow2`) and custom preprocessing pipelines.
- `HMB/ImagesToEmbeddings.py`: Integrated `torch.autocast` for automatic mixed precision during inference in both
  `TransformersEmbeddingModel` and `ExtractEmbeddingsTimm` to optimize memory and computation.
- `HMB/ImagesToEmbeddings.py`: Added explicit memory management (`del` and `gc.collect()`) at the end of batch
  extraction functions to prevent CUDA memory leaks.
- `HMB/ImagesToEmbeddings.py`: Integrated `IMAGE_SUFFIXES` from `HMB.Initializations` for robust and centralized image
  file extension validation.
- `Examples/PyTorch_Tabular_CSV_Pipeline.py` (`GetArgs`): Added `--crossExperimentStats` and `--groupBy` command-line
  arguments to enable and configure statistical analysis across different models or experiments.
- `Examples/PyTorch_Tabular_CSV_Pipeline.py` (`RunCrossExperimentStatisticalAnalysis`): Added a new comprehensive
  function to perform cross-experiment statistical analysis. It aggregates metrics across trials for different
  models/datasets, generates comparative visualizations (e.g., Boxplots, Violin plots, Raincloud plots) using the
  `PlotMetrics` helper, and performs pairwise statistical comparisons (e.g., t-tests with Cohen's d effect sizes)
  between groups.
- `HMB.WSIHelper`: Added `ColorDeconvolution` function to perform color deconvolution on RGB images, separating
  Hematoxylin and Eosin stains into normalized intensity channels.
- `HMB.WSIHelper`: Added `StainJitter` class (`torch.nn.Module`) to apply random jittering (brightness, contrast,
  saturation, hue) to H&E stain channels, simulating laboratory variations for data augmentation.
- `HMB.PyTorchClassificationLosses`: Added `FocalLossRobust` class, a Focal Loss implementation that supports automatic
  class-balanced alpha calculation based on class counts, suitable for imbalanced histopathology datasets.
- `HMB.PyTorchClassificationLosses`: Added `WassersteinTopologicalLoss` class, a composite loss module combining
  Wasserstein contrastive loss against class prototypes and topological regularization using spatial priors.
- `HMB.PyTorchHelper`: Added `SophiaG` optimizer class, a native PyTorch implementation of the Sophia-G optimizer to
  avoid external package dependencies, featuring gradient clipping and adaptive moment updates.
- `HMB.PyTorchClassificationModelsZoo`: Created new module containing a comprehensive zoo of advanced Vision Transformer
  architectures, including:
    - **KAN-based**: `VisionKANModel`, `KANLayer`.
    - **Neural ODE**: `NeuralODEViTModel`.
    - **Spiking Neural Networks**: `SpikingViTModel`, `LIFNeuron`.
    - **Hypernetworks**: `HypernetworkViTModel`.
    - **State Space Models**: `LiquidSSMViTModel`.
    - **Test-Time Adaptation**: `TestTimeEvolvingViTModel`.
    - **Tensor Networks**: `TensorNetworkEntangledViTModel`.
    - **Energy-Based**: `DiffusionPriorEnergyViTModel`.
    - **Fractal/Quantum/Holographic**: `FractalResonanceViTModel`, `TopologicalQuantumViTModel`,
      `HolographicInterferenceViTModel`, `NeuromorphicLiquidStateViTModel`.
    - **Standard/Hierarchical/T2T**: `StandardViT`, `HierarchicalViT`, `T2TViT`.
    - **CLIP Integration**: `BuildCLIPModel`, `CLIPClassifier`.
    - **Quantum-Classical Hybrid**: `BuildQuantumResNetModel`, `DressedQuantumNet`.
- `HMB.PyTorchClassificationModelsZoo`: Added `BuildViTModel` factory function to instantiate any of the above models by
  name, handling specific image size requirements and optional pretrained weight loading for custom architectures.
- `docs/PyTorchClassificationModelsZoo.rst`: Added documentation file for the new classification models zoo.
- `Examples/ModelsInferenceEfficiencyProfiling.py`: Added a comprehensive example script for profiling PyTorch model
  inference efficiency. It demonstrates memory, latency, GFLOPs, and throughput profiling using
  `PyTorchModelMemoryProfiler`, generates multi-metric visualizations (e.g., Pareto fronts, memory breakdowns) via
  `EfficiencyPlotter`, and saves detailed model profiles to JSON.
- `setup.py`: Added `"lion_pytorch>=0.2.4"`, `"prodigyopt>=1.1.2"`, and `"schedulefree>=1.4.1"` to the `"pytorch"` and
  `"all"` dependency groups in the `extras_require` dictionary to support advanced optimizers.
- `HMB/PyTorchTrainingPipeline.py`: Standardized the final model checkpoint dictionary keys to use `CamelCase` (e.g.,
  `ModelStateDict`, `EmaStateDict`, `OptimizerStateDict`, `Epoch`, `ScalerStateDict`, `BestValLoss`, `BestValAccuracy`)
  for consistency with the project's naming conventions.

### Changed

- `Examples/PyTorch_Tabular_CSV_Pipeline.py`, `Examples/PyTorch_UNet_Segmentation.py`,
  `Examples/Timm_Statistics_Analysis_Ablations.py`, `Examples/Timm_FineTune_Classification.py`,
  `Examples/Train_TF_Pretrained_Attention_Model_from_DataFrame.py`,
  `Examples/Explain_TF_Pretrained_Attention_Model_from_DataFrame.py`: Refactored these example scripts to import and
  utilize the `fprint` function from `HMB.Utils`, thereby eliminating redundant local print function declarations.
- `Examples/README.md`: Enhanced the documentation to provide clearer guidance, better structure, and improved usability
  for users running the example pipelines.
- `HMB/PyTorchTrainingPipeline.py`: Optimized module imports for better performance and cleaner code structure.
- `HMB/PyTorchTrainingPipeline.py` (`PyTorchClassificationTrainingPipeline.Inference`): Enhanced the inference function
  for improved robustness and execution clarity.
- `HMB/PyTorchTrainingPipeline.py` (`GenericTabularEvaluatePredictPlotSubset`): Added a new `dataLabelIsEncoded` boolean
  parameter to specify whether the target labels in the CSV are already encoded as integers.
- `HMB/ExplainabilityHelper.py` (`ExtractAttentionWeights`): Removed the `layerType` parameter and enhanced the
  documentation and inline comments of the function for better clarity.
- `HMB/PyTorchHelper.py` (`EvaluateModelOnPerturbations`): Updated the functions: `McePerPerturbation`, `EceHeatmap`,
  `PlotBarChart`, and Reliability Diagram outputs to save both `.png` and `.pdf` files.
- `Examples/Explain_TF_Pretrained_Attention_Model_from_DataFrame.py`: Updated the `camTypes` list to include
  `"hirescam"`, `"attentionrollout"`, `"rise"`, `"featureablation"`, `"vitgradcam"`, `"vitxgradcam"`, and
  `"viteigencam"`.
- `HMB/ImagesToEmbeddings.py` (`TransformersEmbeddingModel.__init__`): Renamed the `device` parameter to `targetDevice`
  for consistency with project coding style guidelines.
- `HMB/ImagesToEmbeddings.py` (`ExtractEmbeddingsTimm`): Refactored the inference loop to conditionally handle pooled
  outputs versus patch token concatenation based on the `isPooledOutput` flag.
- `HMB/ImagesToEmbeddings.py` (`__main__`): Expanded the execution block with comprehensive, ready-to-use examples for
  `Virchow2`, `Maira2`, `Phikon-v2`, `Nomic`, and `H-optimus-0`.
- `HMB/ImagesToEmbeddings.py`: Updated all inline comments to strictly adhere to the project's formatting rules (e.g.,
  ending with a period, describing every statement).
- `Examples/PyTorch_Tabular_CSV_Pipeline.py`: Updated the main execution block and the `statistical` phase to optionally
  invoke the cross-experiment statistical analysis when the `--crossExperimentStats` flag is active.
- `HMB.PyTorchHelper`: Refactored imports and structure to support the new `SophiaG` optimizer and ensure compatibility
  with the expanded model zoo.
- `HMB/PyTorchHelper.py` (`GetOptimizer`): Extended the optimizer creation function to support additional optimizer
  types, including `"radam"`, `"lion"`, `"prodigy"`, `"schedulefreeadamw"`, and `"sophia"`, incorporating dynamic
  imports and specific default learning rates where applicable.

### Fixed

- `HMB/PyTorchTrainingPipeline.py` (`PyTorchUNetSegmentationTrainingPipeline._VisualizeImage`): Fixed an issue within
  the image visualization function.
- `HMB/PyTorchTrainingPipeline.py`: Fixed the imports for `LoadCheckpoint` and `SaveCheckpoint` to resolve reference
  errors.
- `HMB/ExplainabilityHelper.py` (`ShapSummaryPlot`): Fixed multi-class output handling by introducing a
  `_NormalizeForPlot` helper function. This function extracts the first class to create a standard two-dimensional
  Explanation object and ensures `base_values` is a scalar. This resolves ambiguous truth value errors in
  `decision_plot` and warnings in other plotting functions, including beeswarm, bar, scatter, and decision, that expect
  a single two-dimensional Explanation object. The documentation and inline comments were also enhanced.
- `HMB/ImagesToEmbeddings.py` (`ExtractEmbeddingsTimm`): Fixed a critical indentation bug where the lookup table was
  being serialized to the pickle file inside the inner image loop, causing redundant and inefficient file overwrites. It
  is now correctly placed in the outer class loop.
- `HMB/ImagesToEmbeddings.py` (`ExtractEmbeddingsTimm`): Fixed the placement of the `del` and `gc.collect()` statements
  to ensure they execute only after all dataset iterations are complete, guaranteeing proper memory release.
- `HMB/PyTorchHelper.py` (`LoadModel`): Fixed state dictionary loading errors caused by nested keys (e.g.,
  `ModelStateDict`, `model_state_dict`) and unexpected `model.` prefixes in the saved state dictionary keys by
  implementing an automatic key cleaning and extraction mechanism.
- `HMB/PyTorchTrainingPipeline.py`: Fixed a critical bug where the final model checkpoint was not saved to disk if the
  `CheckpointSaver` callback did not trigger an improvement on the final epoch. This previously caused a subsequent
  `AttributeError: 'NoneType' object has no attribute 'eval'` during the evaluation phase. The final model is now saved
  directly via `SavePyTorchDict` to guarantee file creation.

## [0.3.0] - 2026-07-15

### Added

- `HMB/ImageNormalization.py` (`MacenkoColorNormalization`): Added a new `MacenkoColorNormalization` class to make
  Macenko stain normalization fully functional, complete with `Fit` and `Normalize` methods for robust stain vector and
  concentration handling.
- `HMB/ImageNormalization.py` (`VahadaneColorNormalization` & `FindStainMatrixVahadane`): Added a new
  `VahadaneColorNormalization` class and its corresponding `FindStainMatrixVahadane` helper function. This utilizes
  Sparse Non-negative Matrix Factorization (SNMF) for robust stain matrix estimation.
- `HMB/ImageNormalization.py` (`HistogramColorNormalization`): Added a new `HistogramColorNormalization` class for
  performing histogram matching (specification) color normalization, mapping source image channel distributions to a
  target template.
- `HMB/WSIHelper.py` (`BatchNormalizeHistopathologyImages`): Added a comprehensive batch-processing helper
  function. It automates the normalization of entire folders of histopathology images, supporting the loading of
  pre-fitted models (via pickle) or fitting a new model on the fly, and applying the chosen method (Reinhard, Macenko,
  Vahadane, or Histogram) across all supported image suffixes.
- `HMB/YOLOHelper.py` (`TrainMultipleYoloDetectors`): Added a high-level function to train multiple YOLO26 object
  detection models, handling environment setup, training, validation, and optional ONNX export.
- `HMB/YOLOHelper.py` (`EvaluateAndSaveYoloDetections`): Added a robust evaluation pipeline for YOLO26 detection models
  to compute and save suitable metrics (mAP50, mAP50-95, Precision, Recall) across dataset splits.
- `HMB/YOLOHelper.py` (`GenerateYoloDetectionExplainability`): Added a utility function to perform inference on a subset
  of images and generate visual explainability artifacts (bounding boxes, class labels, and confidence scores).
- `HMB/DatasetsHelper.py` (`TFFolderBasedDataPipeline`): Added a unified data pipeline class for TensorFlow-based
  image classification. It handles automatic folder scanning, dynamic dataset splitting (via `splitfolders` if
  explicit train/val/test folders are missing), and the creation of highly optimized `tf.data.Dataset` pipelines
  with built-in support for caching, batching, and prefetching.
- `HMB/WSIHelper.py` (`ExtractRegionTilesFromBoundingBox`): Added a new function to extract tiles from a specified
  bounding box of a whole-slide image (WSI) across all pyramid levels, applying background filtering and optionally
  saving tiles, masks, and ROIs to disk.
- `HMB/WSIHelper.py` (`ExtractWSITissueContour`): Added a new function to extract the combined contour of all tissue
  content from a WSI by analyzing a thumbnail or a specific pyramid level, combining all valid contiguous tissue regions
  into a single unified contour representation.
- `HMB/WSIHelper.py` (`ExtractPyramidalWSITiles`): Added comprehensive documentation and usage examples to the function
  docstring.
- `HMB/WSIHelper.py` (`ExtractRegionTiles`): Improved documentation and added concrete usage examples.
- `HMB/TextGenerationMetrics.py` (`CalculateNeuralPerplexity`): Added a new function to calculate the perplexity score
  of the provided text, conditioned on an optional context, using a deep learning approach.
- `HMB/TextGenerationMetrics.py` (`CalculateFluencyScore`): Added a new function to calculate a normalized fluency score
  for the provided text using model-based perplexity.
- `HMB/TextHelper.py` (`IsSyntacticallyValid`): Added a new function to perform a robust heuristic check to determine
  the syntactic validity of a given text.
- `HMB/TextHelper.py` (`CalculateDynamicTemperature`): Added a new function to analyze sentence content and return the
  optimal dynamic temperature for generation.
- `HMB/TextHelper.py` (`CalculateSemanticSimilarity`): Added a new function to calculate the cosine similarity between
  two text embeddings using a sentence transformer model.
- `HMB/TextHelper.py` (`GetContextualSynonym`): Added a new function to retrieve a contextual synonym for a specified
  word based on the provided surrounding text.
- `HMB/TextHelper.py` (`BackTranslateDeepRestructure`): Added a new function to perform deep restructuring via
  back-translation through an intermediate pivot language.
- `HMB/TextHelper.py` (`CalculateMaskedLikelihoodDelta`): Added a new function to calculate the probability delta
  between an original word and a replacement word at a specific masked position in the context using a Masked Language
  Model.
- `HMB/TextHelper.py` (`CorrectGrammar`): Added a new function to apply comprehensive grammar correction using
  LanguageTool with advanced contextual correctness scoring and dynamic temporal consistency enforcement.
- `HMB/TextHelper.py` (`GetInflectedForm`): Added a new function to retrieve a dynamically inflected morphological form
  of a given spaCy token.
- `HMB/TextHelper.py` (`GetPastParticipleForm`): Added a new function to retrieve the past participle form (VBN) of a
  given spaCy token.
- `HMB/TextHelper.py` (`GetPastTenseForm`): Added a new function to retrieve the simple past tense form (VBD) of a given
  spaCy token.
- `HMB/TextHelper.py` (`CalculateEnglishCorrectnessScore`): Added a new function to calculate a robust correctness score
  for a specific grammar match.
- `HMB/TextHelper.py` (`ApplyLanguageToolCorrections`): Added a new function to iteratively apply the highest-scoring
  grammar corrections to the input text.
- `HMB/TextHelper.py` (`EnforceTemporalConsistency`): Added a new function to dynamically enforce past tense for verbs
  when past time markers are detected.
- `HMB/TextHelper.py` (`TextSemanticShield`): Added a new class to extract named entities, domain-specific terms, and
  noun chunks via spaCy, and replace them with high-entropy cryptographic tokens to prevent downstream transformations
  from corrupting technical terminology. It includes `ApplyCryptographicMask` to apply the masking and `RestoreEntities`
  to restore the original entities.
- `requirements.txt`: Added `language_tool_python==3.4.0` to support advanced grammar correction features.
- `HMB/Utils.py` (`NumpyEncoder`): Added a custom JSON encoder for NumPy data types. This encoder extends the default
  JSONEncoder to handle NumPy arrays and scalars. It converts NumPy arrays to lists and NumPy scalars to native Python
  types (int or float) for JSON serialization.
- `HMB/PlotsHelper.py` (`GenerateDistributionCountFigure`): Added a function to generate a bar chart figure showing the
  distribution of class counts across different dataset splits.
- `HMB/WSIHelper.py` (`HistopathologyNormalizeImageFolder`): Added a function to normalize histopathology images in a
  folder structure using the specified normalization method. The function processes images in the specified splits and
  saves the normalized images to the output directory.
- `HMB/ImagesHelper.py` (`MultiChannelFeatureExtractor`): Added a new class for extracting various image features such
  as HOG, K-Means clustering, Sobel edges, and Local Binary Patterns (LBP). The class allows configuration of feature
  extraction parameters and provides methods to compute each feature layer from an input RGB image.

### Changed

- `HMB/ImageNormalization.py`: Refined and expanded docstrings across the module to improve clarity, parameter
  descriptions, and overall consistency.
- `HMB/ImageNormalization.py` (`ApplyReinhard`): Enhanced the standalone function by introducing an `eps` parameter (a
  small epsilon value) to guard against division by zero when calculating normalization ratios.
- `HMB/ImageNormalization.py` (`ReinhardColorNormalization`): Enhanced the class implementation, documentation, and
  internal stability checks.
- `HMB/ImageNormalization.py` (`GetFitNormalizer`): Enhanced the utility function to support and initialize
  the newly added normalization methods (Macenko, Vahadane, and Histogram) in addition to the existing Reinhard method.
- `HMB/TFHelper.py` (`CreateFitPretrainedAttentionModel`): Added conditional logic to safely skip the initial frozen
  training phase when `initialEpochs <= 0`. Additionally, updated the fine-tuning phase's `initial_epoch` parameter to
  dynamically default to `0` when the initial phase is skipped, preventing `AttributeError` exceptions that would occur
  when trying to access the `history` object if it is `None`.
- `HMB/TFHelper.py` (`BuildPretrainedAttentionModel`):
    - Refactored the backbone model initialization to dynamically load models using
      `tf.keras.applications`. This replaces the previous hardcoded `if/elif` chain, resulting in
      cleaner, more maintainable code and automatic support for any valid Keras application model string.
    - Added `pretrained`, `freezeBackbone`, and `isSparse` boolean flags to the function signature. This enhances
      flexibility by allowing users to dynamically toggle ImageNet weight initialization, backbone trainability, and the
      choice between sparse categorical and binary crossentropy loss.
    - Enhanced model initialization logging to dynamically calculate and print total vs. trainable parameter counts,
      alongside a comprehensive summary of the model's configuration (backbone, attention block, input shape, and number
      of classes).
- `HMB/WSIHelper.py` (`ExtractPyramidalWSITiles`):
    - Updated subplot titles to display the actual magnification level (`magLevel`) instead of the downsample ratio (
      `dRatio`).
    - Adjusted the Matplotlib figure creation to dynamically set the figure size based on the number of pyramid levels (
      `figsize=(4 * slideLevels, 8)`).
    - Updated the return signature to include `magLevels`, a list of magnification levels corresponding to each pyramid
      level.
- `HMB/WSIHelper.py`: Updated all internal calls to `ExtractPyramidalWSITiles` to correctly unpack the newly returned
  `magLevels` variable.
- `HMB/WSIHelper.py` (`ExtractRegionTiles`): Added a `dpi` parameter to allow configuring the resolution in dots per
  inch for saved plot images.
- `HMB/WSIHelper.py` (`ReadWSIViaOpenSlide`): The input `slidePath` is now resolved to an absolute path using
  `pathlib.Path.resolve()` before opening the slide. This prevents issues that can arise when passing relative paths
  to the underlying OpenSlide library.
- `HMB/TextGenerationMetrics.py` (`TextGenerationMetrics`): Enhanced the docstring of the class and its functions. Added
  a usage example to the docstring of the `CalculatePerplexity` function.
- `HMB/TextHelper.py` (`Summarizer`): Renamed to `HuggingFaceTextSummarizer` for better clarity and enhanced its
  docstring.
- `HMB/TextHelper.py` (`CalculateSemanticSimilarity`): Renamed to `CalculateJaccardSimilarity` to better reflect its
  functionality (calculating Jaccard similarity based on word overlap). Enhanced its docstring and added a usage
  example.
- `HMB/TFHelper.py` (`CompileTrainTFUNetModel`): Fixed an import issue and added a `metrics` parameter (default
  `["accuracy"]`) to specify the list of metrics to evaluate during training and validation.
- `Examples/TF_UNet_Training.py`: Updated to use the new `metrics` parameter in the `CompileTrainTFUNetModel` call,
  added `traceback.print_exc()` to the `except Exception as e` block, and replaced the locally declared print function
  with `fprint` from `HMB.Utils`.
- `Examples/TF_UNet_EvalPredict.py`: Replaced the locally declared print function with `fprint` from `HMB.Utils`.
  Enhanced the hyperparameters loading process to robustly check for a user-provided JSON path, validate its existence,
  and gracefully fall back to a default `Hyperparameters.json` located in the model weights directory if no explicit
  path is provided.
- `HMB/TFSegmentationLosses.py`: Enhanced all loss classes (`DiceLoss`, `DiceBCELoss`, `JaccardLoss`, `TverskyLoss`,
  `FocalLoss`, and `GeneralizedDiceLoss`) to properly handle `tf.keras.losses.Reduction` and `tf.keras.losses.Loss`,
  preventing potential errors.

### Fixed

- `Examples/TF_UNet_EvalPredict.bat`: Replaced incorrect `\"` with `"` for proper syntax. Removed the undefined
  `--BatchSize %BatchSize%` argument, as it is not defined in the corresponding `TF_UNet_EvalPredict.py` script.

## [0.2.0] - 2026-06-07

### Added

- `Examples/README.md`: added a friendly, beginner-oriented README for the `HMB/Examples` folder that
  documents prerequisites, setup, per-script CLI tables, run examples, and troubleshooting guidance.
- `HMB/Utils.py` (`SimpleSerializeForJson`): Added a detailed docstring describing behavior, parameters and return
  value for the JSON-serialization helper. Added a cross-reference note recommending `ConvertToJsonSerializable`
  when callers need a more robust serializer that preserves dtype/shape metadata and includes type tags for
  reconstruction of tensors/arrays (NumPy, PyTorch, TensorFlow).
- `HMB/Utils.py` (`SafeParseProbabilities`): Added a robust probabilities parsing helper that accepts `None`,
  numeric scalars, lists/tuples, NumPy arrays, and string representations (JSON or Python literals). The helper
  gracefully handles NaN variants and returns an empty list on unrecoverable parse errors. A backward-compatible
  lowercase alias `safe_parse_probabilities` was provided for callers relying on the previous name.
- `HMB/Utils.py` (`fprint`): Added a `fprint` utility function that wraps the built-in `print` with `flush=True`
  to ensure messages appear immediately in the console. The function accepts additional positional and keyword
  arguments to be forwarded to the underlying `print` call.
- `HMB/PlotsHelper.py` (`PlotClassDistribution`): Added a utility to plot per-class sample counts (bar chart),
  annotate counts, and optionally save/display the figure. This complements dataset inspection utilities such as
  `GenericImagesDatasetHandler.PrintSummary` and `GenericImagesDatasetHandler.CreateYAML`.
- `HMB/PlotsHelper.py` (`SaveMatplotlibFigure`): Added a small helper to standardize saving Matplotlib figures with
  publication-friendly defaults (dpi, bbox/tight layout handling, optional vector output with embedded fonts, file
  format selection, and safe fallbacks). This centralizes figure-export behavior across helpers and examples.
- `HMB/ExplainabilityHelper.py` & `HMB/Examples/PyTorch_Tabular_CSV_Pipeline.py`: Added an explainability runner
  and improved SHAP visualization exports. The example pipeline exposes a new `--phase explain` CLI option and
  helper functions now export SHAP summary/beeswarm/bar/scatter/decision/dependence figures. Figures are saved as
  both PDF (vector) and PNG (raster) by default to simplify inclusion in reports and publications.
- `HMB/Initializations.py` (`VIDEO_SUFFIXES`): Added a centralized `VIDEO_SUFFIXES` constant listing
  recognized video file extensions (for example, `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`). This constant
  standardizes video file discovery across dataset loaders and examples and reduces duplication of extension
  lists in video-related helpers and examples.
- `HMB/PyTorchHelper.py` (`PyTorchVideoTransforms`): Added `PyTorchVideoTransforms`, a small helper/class to
  construct common video preprocessing pipelines. The helper supports per-frame resizing, normalization using
  model `data_config` when available, temporal sampling strategies (uniform, fixed-rate, center sampling), and
  avoids double-resizing when a transform already includes a `Resize` op. This centralizes video transform logic
  for training, evaluation and explainability flows.
- `HMB/DatasetsHelper.py` (`PyTorchVideoClassificationDataset`): Added `PyTorchVideoClassificationDataset`, a
  dataset class that decodes video files using PyAV (`av`), supports configurable frame sampling (num frames,
  stride, sample strategy), optional per-frame transforms, lazy decoding for large datasets, and safe behavior
  with PyTorch `DataLoader` workers. This class provides a simple, drop-in dataset for video classification
  experiments and examples.
- `requirements.txt`: Added `av` (PyAV) to support efficient video decoding in `PyTorchVideoClassificationDataset`
  and other video helpers. Users running video examples should ensure system-level dependencies for PyAV are
  available for their platform (see PyAV installation notes).
- Packaging: Added `PyYAML` to default install requirements to ensure YAML parsing support is available for
  configuration loading and dataset utilities (e.g., `ReadProjectConfig`, `GenericImagesDatasetHandler.CreateYAML`).
- `HMB/Utils.py`: Added a lightweight energy/CO2 estimation helper that wraps `codecarbon` (pinned as
  `codecarbon` in `requirements.txt`). The helper can be invoked from examples and pipelines to
  produce per-run energy and CO2 estimates (useful for reproducibility notes and sustainability reporting).
- Packaging: Promoted commonly-used packages to the core `install_requires` to simplify the default install (pandas,
  matplotlib, tqdm, scikit-learn) and removed duplicates from related extras (`scientific`, `plotting`,
  `utils`). This reduces redundancy and makes typical helper scripts usable without selecting extras.
- `StatisticalAnalysisHelper.py` (`CohensDPaired`, `BenjaminiHochberg`): Verified implementations and improved
  documentation. `CohensDPaired` computes Cohen's d for paired samples as the mean of differences divided by the
  standard deviation of differences (sample ddof=1 by default); it returns NaN when inputs are empty or the
  difference standard deviation is zero. `BenjaminiHochberg` performs BH FDR adjustment (returns adjusted p-values
  in the original input order) and enforces monotonicity (non-decreasing adjusted p-values). Both functions have
  clearer docstrings and example usages added to `HMB/StatisticalAnalysisHelper.py`.

### Changed

- `PerformanceMetrics.py`: Improved docstrings, fixed typos, and enhanced the comments for better clarity and
  maintainability.
- `PerformanceMetrics.py` (`PlotClasswisePRFBar`): Added `xAxisRotation` parameter (default 45) to control x-axis label
  rotation.
- `PyTorchTrainingPipeline.py` (`GenericTabularEvaluatePredictPlotSubset`): Updated the flow to include additional
  performance plots and to utilize the `TabularPreprocessor` for preprocessing of tabular inputs.
- `Examples/`: Updated the existing examples and added more examples to reflect the API and the new changes.
- `Examples/`: Renamed example script `HMB/Examples/Machine_Learning_Pipeline.py` to
  `HMB/Examples/Machine_Learning_Classification_Pipeline.py` and updated related example wrappers and
  documentation to match the new filename and updated example content.
- `HMB/Examples/Timm_FineTune_Classification.py`: Improved checkpoint discovery and selection used by the
  inference/test flow. The script now scans the `--outputDir` for both `.pt` and `.pth` checkpoints, extracts a
  numeric metric value from filenames using the `_Metric_<value>` convention, converts metrics to floats and
  selects the best checkpoint automatically (printing the chosen file). This makes the example more robust when
  multiple checkpoints exist and simplifies selecting the best model for evaluation.
- `HMB/Examples/Timm_Statistics_Analysis_Ablations.py`: Hardened checkpoint discovery/selection during system
  processing. The script now scans each trial directory for `.pt` and `.pth` files, validates the presence of
  checkpoints (raises a clear error when none are found), prints an informational message when only a single
  checkpoint is available (and uses it), and otherwise extracts numeric `_Metric_<value>` suffixes to automatically
  select the best checkpoint. `judgeBy` is read from saved training args for reporting. This reduces noisy failures
  and improves clarity when evaluating multiple trials.
- `HMB/Examples/Timm_Statistics_Analysis_Ablations.py`: Use `imageSize` from saved `TrainingArgs.json` when
  available instead of unconditionally overriding from the parent-directory LUT. The script now calls
  `imgSize = trainingArgs.get("imageSize", imgSize)` so that explicit training configurations take precedence
  while retaining a sensible fallback inferred from directory names when the training args are missing. This
  improves behavior for experiments where the image size was specified at training time.
- `HMB/Examples/Timm_Statistics_Analysis_Ablations.py` & `HMB/Examples/Timm_FineTune_Classification.py`: When a
  user- or training-specified `imageSize` disagrees with the model's expected input size (for example, user set
  448 but the model expects 224), the evaluation and explainability flows now detect this mismatch and prefer
  the model's expected input shape for preprocessing. The scripts warn when they adjust the size and avoid
  feeding incompatible shapes to the model (prevents runtime errors and incorrect resizing semantics).
- `Examples/README.md` (`PyTorch_Tabular_CSV_Pipeline`): Documented example JSON config and explained commonly used and
  advanced configuration fields such as `BatchSize`, `NumEpochs`, `Models`, `UseAmp`, `Explain`, `PlotDPI`,
  `SaveArtifacts`, and recommended evaluation/sample limits (for example, `MaxRows`/`MaxSamplesToEval`).
- `HMB/Examples/BAT Files/Timm_FineTune_Classification.bat`: Synchronized Windows batch example comments and
  variable documentation with the SLURM shell example (`HMB/Examples/SH Files/Timm_FineTune_Classification.sh`). The
  `.bat` now includes detailed inline descriptions for common configuration variables (data paths, model name,
  optimizer, split settings, training hyperparameters, and device flags) to improve usability for Windows users.
- `PerformanceMetrics.py` (`PlotMultiTrialROCAUC`, `PlotMultiTrialPRCurve`): Improved input validation and handling
  for `allYTrue`. If a single numpy array or a single-item list is supplied, it is now reliably repeated to match
  the number of prediction trials in `allYPred`. Additionally, both `PlotMultiTrialPRCurve` and `PlotMultiTrialROCAUC`
  now perform robust validation of prediction scores: non-finite values (NaN / Inf) are filtered out prior to calling
  scikit-learn metric functions, and trials that become degenerate after filtering (for example, only a single label
  present) are skipped with an informative warning instead of raising an uncaught exception. These changes make the
  multi-trial plotting functions more resilient to upstream data/model issues and provide clearer diagnostics when
  inputs are invalid.
- `PerformanceMetrics.py`: Standardized figure saving across the module to use `HMB.PlotsHelper.SaveMatplotlibFigure`.
  Plotting helpers such as `PlotConfusionMatrix`, `PlotROCAUCCurve`, `PlotPRCCurve`, `PlotMultiTrialROCAUC`,
  `PlotMultiTrialPRCurve`, and `PlotInteractionEffect` now delegate file export to the centralized helper which
  ensures consistent PDF/PNG sibling outputs, tight layout handling, directory creation and robust error handling.
- `PerformanceMetrics.py` (`PlotMultiTrialROCAUC`, `PlotMultiTrialPRCurve`): Improved the zoomed-in inset behavior
  by computing the inset bounds dynamically from the plotted data (instead of using fixed hard-coded axis ranges).
  The inset position is also chosen dynamically to avoid occluding the zoomed region. A safe fallback to the
  original fixed inset is used when no appropriate zoom region can be detected or on error. This makes ROC and
  PR multi-trial insets more robust across a wider set of curve shapes and score distributions.
- `HMB/DatasetsHelper.py` (`TabularPreprocessor`): Added a selectable `numericScaler` constructor parameter (accepts
  "Standard" (default), "MinMax", "Robust", a scaler instance, or `None` to disable scaling).
  The preprocessor now configures and fits the requested scaler during `Fit` and applies it during `Transform`
  only when enabled. This preserves previous default behavior while allowing explicit disabling of feature
  scaling or selecting alternative scalers.
- `PyTorchTrainingPipeline.py` (`GenericTabularEvaluatePredictPlotSubset`): Added a `numericScaler` argument that is
  forwarded to `TabularPreprocessor` when constructing or loading preprocessing artifacts. Accepts the same values
  as `TabularPreprocessor` ("Standard" (default), "MinMax", "Robust", a sklearn-like scaler instance, or `None`).
- `HMB/DatasetsHelper.py` (`GenericImagesDatasetHandler.PlotClassDistribution`): Now delegates to
  `HMB.PlotsHelper.PlotClassDistribution` for plotting when available (falls back to legacy bar-chart utility
  if the centralized plot helper fails). This ensures a single, consistent plotting implementation and
  improved annotation and pareto-style cumulative curves.
- Packaging: Added missing extras mapping for previously-listed requirements:
    - `tensorboard` added to the `tensorflow` extra (useful for TensorFlow runs and logging).
    - `opencv-python-headless` added to the `cv` extra (headless CI/server installs).
    - `openslide-bin` added to the `medical` extra (system-level OpenSlide helper package).
- Packaging: Updated packaging metadata to improve consistency and ease of installation:
    - Added the missing extras mapping shown above.
    - Brought `setup.py` minima into alignment with the development `requirements.txt` for core runtime
      dependencies (numpy, pillow, PyYAML, pandas, matplotlib, tqdm, scikit-learn) and refreshed the `pytorch`
      extra minima. The `setup.py` entries remain intentionally looser than the full pinned `requirements.txt`
      so downstream users can select platform-appropriate wheels (for example, CUDA-enabled `torch` builds).
    - The `all` extra was adjusted to avoid installing large, platform-specific frameworks (PyTorch, TensorFlow,
      Keras, tensorboard, etc.) by default. Users who need those frameworks should install them explicitly via the
      `pytorch` or `tensorflow` extras or follow the framework vendor installer instructions (this reduces accidental
      long-running installations on systems without the appropriate device/platform support).
- `Initializations.py` (`UpdateMatplotlibSettings`): Enhanced plotting defaults for publication-quality figures.
  The function now applies a colorblind-friendly Seaborn palette and sets the axes color cycle (using `cycler` when
  available), embeds TrueType fonts in PDF/PS outputs (`pdf.fonttype=42`, `ps.fonttype=42`), adjusts default line
  width to 1.5 for a lighter publication look, and enables automatic figure layout (`figure.autolayout=True`) while
  disabling `constrained_layout` by default to avoid conflicts with calls to `tight_layout()` (reduces repeated
  "The figure layout has changed to tight" warnings). Safe fallbacks were added so these enhancements do not fail in
  environments missing optional packages. Added `snsStyle` parameter (default "whitegrid") to allow users to select
  their preferred Seaborn style when Seaborn is available.
- Added runtime font detection: `UpdateMatplotlibSettings` now inspects installed fonts and only sets
  `mpl.rcParams['font.serif']` to families that exist on the host system (includes common Linux-friendly fallbacks
  such as `DejaVu Serif`, `Liberation Serif`, and `Noto Serif`). If no suitable serif is found, the function falls
  back to a safe `sans-serif` default. This prevents the Matplotlib warning "Generic family 'serif' not found ..."
  on Linux and headless/container environments.
- `StatisticalAnalysisHelper.py`: Refined docstrings and added concrete usage examples.
  The `HMB/StatisticalAnalysisHelper.py` module received clearer, more detailed docstrings for several
  public functions (parameter descriptions, return values, and behavior notes). In addition, compact example
  snippets demonstrating common workflows (residual plots, Bland–Altman, QQ/residual diagnostics, and
  correlation heatmaps) were added to improve discoverability and make the helper functions easier to adopt.
- `StatisticalAnalysisHelper.py` (`kstest` usage): Updated internal calls to SciPy's `stats.kstest` to
  explicitly provide a `method` parameter (defaulting to `'interpolate'` when a p-value is required) and to
  consume the returned `pvalue` attribute when available. This change silences the SciPy 1.17+ FutureWarning,
  ensures correct p-value extraction across SciPy versions, and improves forward-compatibility with future
  SciPy releases where legacy attributes will be removed.
- `PlotsHelper.py` (`SaveMatplotlibFigure` and global save behavior): Reupdated and hardened the figure-saving helper
  and standardized export across the package. Highlights:
    - `SaveMatplotlibFigure` now normalizes input paths (accepts paths with or without extensions), exposes
      `exportPdf`/`exportPng` flags, and performs robust tight-layout handling that avoids calling `tight_layout()`
      for `constrained_layout=True` figures (reduces repeated "The figure layout has changed to tight" warnings).
    - Safer save fallbacks: vector (PDF) export is attempted first and failures no longer abort raster export.
    - A non-invasive wrapper was added to `matplotlib.pyplot.savefig` so existing `plt.savefig(...)` calls across
      modules will route through the centralized helper by default (the wrapper falls back to the original
      `savefig` if it encounters errors).
    - The helper was applied in core modules to centralize export behavior: `HMB/ExplainabilityHelper.py`,
      `HMB/AttentionMapsHelper.py`, `HMB/PerformanceMetrics.py` (and other plotting modules benefit from the new
      wrapper).
- `HMB/WSIHelper.py` (`IsSimilarityAccepted`, `GetEmptyPercentage`, `TileExtractionAlignmentHandler`):
    - Added PIL to NumPy conversion support to `IsSimilarityAccepted` and `GetEmptyPercentage`.
    - Enhanced `IsSimilarityAccepted` by introducing configurable threshold arguments (`miThreshold=0.35`,
      `cosSimThreshold=0.75`, `pHashThreshold=20`) and a `strict` boolean flag. The hardcoded condition check
      was replaced with a dynamic evaluation that counts the number of met conditions and appends this count to
      the status string. The function now returns `True` if all conditions are met (when `strict=True`) or if
      at least one condition is met (when `strict=False`).
    - Added `miThreshold`, `cosSimThreshold`, `pHashThreshold`, and `strict` arguments to
      `TileExtractionAlignmentHandler` to propagate these configurable thresholds to the similarity check.

### Fixed

- `PerformanceMetrics.py` (`CalculatePerformanceMetrics`): Fixed incorrect calculations for MCC and Yule macro values.
- `PerformanceMetrics.py`: Ensure that `probs` is always treated as a 2D numpy array (prevents incorrect shapes/inputs).
- `PerformanceMetrics.py` (`ComputeBrierScore`): Ensure inputs are converted/validated as numpy arrays for vectorized
  operations and added input validation.
- `HMB/Examples/Timm_Statistics_Analysis_Ablations.py`: Fixed a crash when no per-trial prediction CSVs are present.
  The script now detects when no predictions are found across trials, skips the affected system gracefully, and
  returns empty results instead of raising a TypeError when attempting to compute `len()` on a `None` object.
- `HMB/Utils.py` (`SafeTrapz`) and callers: Added `SafeTrapz`, a robust trapezoidal-integration helper that
  prefers `numpy.trapz` when available and falls back to a pure-Python implementation when necessary. Core
  modules that computed area-under-curve values now use `SafeTrapz` to avoid crashes in environments where
  `numpy.trapz` is missing or unavailable. Affected modules include `HMB/PyTorchHelper.py` (e.g.
  `EvaluateModelOnPerturbations`), `HMB/ExplainabilityHelper.py`, and `HMB/PerformanceMetrics.py`.
- Packaging: Ensure `HMB/Examples` is included in published distributions (wheel and sdist). Added `MANIFEST.in`,
  updated `setup.py` package data globs, and added `HMB/Examples/__init__.py` so example scripts are shipped and
  the folder is importable. These packaging fixes were applied as part of the 0.2.0 release.
- `HMB/WSIHelper.py`: Fixed the import of `IsSimilarityAccepted`.

### Notes

- `requirements.txt` remains the canonical, fully-pinned development environment (including CUDA-specific
  wheel pins). The `setup.py` minima are intentionally looser so end users on different platforms can pick
  appropriate platform-specific wheels (for example, CUDA-enabled `torch` builds).

- Note: `requirements.txt` now includes `av` (PyAV) to enable video decoding support used by the new
  `PyTorchVideoClassificationDataset` and related video helpers. On some platforms PyAV requires additional
  system libraries (FFmpeg development headers); consult PyAV installation instructions if `pip install av`
  fails on your platform.

## [0.1.0] - 2026-04-28

### Added

- Initial stable release of the HMB Helpers Package.
- Core utility modules for image processing, segmentation, deep learning workflows, and text/PDF handling.
- Cross-platform development support for Windows and POSIX environments.
- Comprehensive test suite, documentation, and PyPI distribution.
- Zenodo archival record for long-term citation.

[0.6.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/releases
[0.5.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/releases/tag/v0.5.0
[0.4.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/releases/tag/v.0.4.0
[0.3.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/releases/tag/v.0.3.0
[0.2.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/releases/tag/v.0.2.0
[0.1.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/releases/tag/v0.1.0
[0.6.0...0.5.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/compare
[0.5.0...0.4.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/compare
[0.4.0...0.3.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/compare
[0.3.0...0.2.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/compare
[0.2.0...0.1.0]: https://github.com/HossamBalaha/HMB-Helpers-Package/compare
