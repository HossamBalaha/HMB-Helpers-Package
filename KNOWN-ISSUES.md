# Known Issues and Design Limits

This page documents the deliberate design decisions, platform limits, and known sharp edges of the HMB Helpers Package. Each entry names the reason and, where one exists, the workaround, so a behavior you might file as a defect is documented before you discover it.

## Deliberate design decisions

| # | Behavior | Reason | Workaround |
|---|----------|--------|------------|
| 1 | Importing framework modules (`PyTorchHelper`, `TFHelper`, ...) raises `ModuleNotFoundError` when the framework is not installed | Heavy frameworks are opt-in extras so a bare `pip install hmb-helpers` stays lightweight | Install the extra you need: `pip install "hmb-helpers[pytorch]"` or `[tensorflow]` |
| 2 | The `[all]` extra intentionally excludes PyTorch, TensorFlow, and Keras | Framework vendors ship platform-specific (CPU/CUDA) wheels; bundling them would force multi-gigabyte installs and incompatible wheel mixes | Pick the platform wheels from the vendor index, e.g. the CUDA 12.8 wheels documented in the README |
| 3 | The general-purpose utilities live only in their topical homes (`HMB.LoggingHelper`, `HMB.FileSystemHelper`, `HMB.NumericHelper`, `HMB.CollectionsHelper`, `HMB.TimingHelper`); there is no umbrella `Utils` module | One canonical home per concern keeps imports explicit and the import graph cycle-free | Import from the topical module you need, e.g. `from HMB.LoggingHelper import fprint` |
| 4 | The main test suite never imports torch or TensorFlow at collection time; the heavy lane (`HeavyTests/`) is not collected by `pytest -q` | The framework-free main suite must always collect on a minimal runner | Run the heavy lane explicitly: `pytest -q HeavyTests/Test_PyTorchHeavy.py ...` |
| 5 | `IgnoreWarnings()` suppresses warnings globally, including in the calling application | Long training logs drown in third-party deprecation noise; the helper is explicitly opt-in | Call it only inside experiment scripts, or scope your own `warnings.filterwarnings` instead |
| 6 | Same class names appear across framework zoos (`UNet` in `PyTorchUNetModelsZoo` and `TFUNetHelper`; `DiceLoss` in both segmentation-losses modules) | One implementation per framework; the module name carries the namespace and each page documents its own framework | Import with the module qualifier; every docs page shows the canonical import line |
| 7 | `Logger` configures only its own named logger (a private `StreamHandler`, propagation disabled); the application's root logging is never touched | Library code must not mutate the host application's logging setup | Nothing to work around; pass an explicit `format` to customize the instance's output |
| 8 | The documentation build imports the real frameworks (autodoc needs true API surfaces) | Mocking frameworks would ship stub signatures for 19 of the module pages | Docs builds install the CPU frameworks in CI and Read the Docs (`docs-requirements.txt` + CPU wheels) |
| 9 | Input-validation failures in several helpers raise `AssertionError` (for example `ReadProjectConfig` on a missing file) | The `AssertionError` contract is pinned by the test suite and documented per helper; changing it to `FileNotFoundError` would be a breaking API change | Catch `AssertionError` when validation failures are expected; do not run production workloads with `python -O` (it disables `assert` statements, including these validations) |

## Platform limits

| # | Limit | Reason | Workaround |
|---|-------|--------|------------|
| 1 | The development lock pins `numpy==1.26.4`; the published install range accepts the NumPy 1.x and 2.x lines (`numpy>=1.26.4,<3`) | The dev lock guarantees reproducible CI runs; the wide publish range keeps the package installable beside modern scientific stacks | Both lines are exercised by the test suite; pin `numpy==1.26.4` yourself when you need the exact dev stack |
| 2 | `WSIHelper` requires the OpenSlide runtime library (`openslide-bin` wheel or a system package) | Whole-slide reading delegates to the OpenSlide C library | `pip install "hmb-helpers[medical]"` pulls the binary wheel; on exotic Linux, install `libopenslide` via the package manager |
| 3 | `AudioHelper`'s feature extractors need `librosa`/`spafe` (the `[audio]` extra) | The audio feature stack is optional | Install the `[audio]` extra when processing audio |
| 4 | Arabic NLP (`ArabicTextHelper`, qalsadi) requires an active internet connection on first use for remote stemming | The qalsadi stemmer checks its license with the author's server | Keep an internet connection on first use, or pre-cache the local resources |
| 5 | The cross-process GPU lease (`GPUHelper.AcquireGpuLease`) uses file-system lock files | No extra infrastructure; leases work on shared machines without a server | Point the lease directory at a shared mount visible to every process |
| 6 | `DownloadFile` retries transport faults and transient server responses (HTTP 5xx, 429); permanent client errors (404, 403, ...) raise immediately without burning retries | Pointless retries on a missing resource waste time and rate-limit budget | Fix the URL when you see the `HTTP ... (not retried)` runtime error |
| 7 | `GetGitInfo` returns `None` fields outside a git repository | The helper reports state, it does not require it | Guard on the `branch` field being `None` to detect a non-repo working directory |

## Documentation and site notes

| # | Note | Reason |
|---|------|--------|
| 1 | The GitHub Pages site and the Read the Docs pages load the Google tag (GTM-WLS2GCJ8) | Aggregated, cookie-less page-view analytics disclosed in the site footer and `DISCLAIMER.md`; the tag is broadcast to every page at deploy/build time |
| 2 | The site's version badge and test/module figures are injected at deploy time from `HMB/version.py` and recomputed by the repository checks | The site can never carry stale figures; `check_repo.py` fails the build when a claim drifts from the code |
| 3 | `docs/assets/data/search-index.js` is committed and must be regenerated after code changes | The Pages workflow verifies freshness with a diff gate and fails the deploy when the committed index is stale | Run `python3 tools/build_search_index.py` after changing public symbols |

## Reporting an issue not listed here

Open an issue at <https://github.com/HossamBalaha/HMB-Helpers-Package/issues> with the package version (`HMB.__version__`), your platform, and a minimal reproduction. Security issues follow the coordinated-disclosure process in [SECURITY.md](SECURITY.md).
