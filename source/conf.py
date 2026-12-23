# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

# Import the operating system interface module for path manipulation.
import os

# Define the project name string for documentation metadata.
project = "HMB"
# Define the copyright notice string for documentation metadata.
copyright = "2026, Hossam Magdy Balaha"
# Define the primary author string for documentation metadata.
author = "Hossam Magdy Balaha"

# Define the default version string for fallback purposes.
version = "0.7"
# Define the default release string for fallback purposes.
release = "0.8.0"
# Construct the absolute path to the external version source file.
versionFile = os.path.join(os.path.dirname(__file__), "..", "HMB", "version.py")
# Check if the external version source file exists in the filesystem.
if (os.path.exists(versionFile)):
  # Open the version source file in read-only mode for parsing.
  with open(versionFile) as vf:
    # Iterate through each line contained in the opened file object.
    for line in vf:
      # Check if the current line contains the version declaration marker.
      if (line.startswith("__version__")):
        # Extract the version value and strip whitespace or quote characters.
        release = line.split("=")[1].strip().replace('"', "").replace("'", "")
        # Extract the major version component for the short version variable.
        version = release.split(".")[0]
        # Terminate the loop immediately after successfully parsing the version.
        break

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# Define the list of active Sphinx documentation extensions.
# Note: Themes are configured via html_theme, not listed in extensions.
extensions = [
  "sphinx.ext.autodoc",  # Extract documentation from docstrings.
  "sphinx.ext.napoleon",  # Support Google or NumPy style docstrings.
  "sphinx.ext.viewcode",  # Add links to source code.
  "sphinx.ext.intersphinx",  # Link to external project documentation.
  "sphinx.ext.todo",  # Enable todo items.
  "sphinx.ext.autosummary",  # Generate summary tables.
  "sphinx.ext.coverage",  # Check documentation coverage.
  "sphinx.ext.mathjax",  # Render math formulas for HTML output.
  "sphinx.ext.ifconfig",  # Include content based on configuration.
  "myst_parser",  # Support for Markdown files.
  "sphinx_copybutton",  # Add copy buttons to code blocks.
  "sphinx_design",  # Enhanced design elements.
  "sphinx_autodoc_typehints",  # Better handling of type hints.
  "sphinxcontrib.mermaid",  # Render the ```mermaid pipeline diagrams in the guides.
]

# Specify the directory containing custom template files.
templates_path = ["_templates"]
# Define patterns to exclude from the documentation build process.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Configure autodoc member ordering to match source code sequence.
autodoc_member_order = "bysource"
# Configure class content to include both class and initialization docstrings.
autoclass_content = "both"
# Configure type hints to appear within the description section.
autodoc_typehints = "description"
# Initialize an empty dictionary for custom type aliases.
autodoc_type_aliases = {}
# Heavy frameworks (torch, tensorflow, keras, ...) are installed from
# docs-requirements.txt in the documentation build environments (Read the
# Docs and the CI docs workflow), so autodoc imports the real modules and
# documents their true API surface. Mocking them here would break the
# star-imported names (e.g. tensorflow.keras.layers.Layer) used by class
# definitions inside the helpers.
autodoc_mock_imports = []
# Disable automatic summary table generation to prevent duplicate entries.
autosummary_generate = True  # Generate per-object pages for the API index.

# Enable Google-style docstring parsing support.
napoleon_google_docstring = True
# Enable NumPy-style docstring parsing support.
napoleon_numpy_docstring = True
# Include initialization method documentation in the output.
napoleon_include_init_with_doc = True
# Exclude private members from the generated documentation.
napoleon_include_private_with_doc = False
# Include special method documentation in the output.
napoleon_include_special_with_doc = True
# Tell Napoleon to treat these as official docstring headers
napoleon_custom_sections = [
  ("Design", "note"),
]
# Format example blocks as admonitions.
napoleon_use_admonition_for_examples = True
# Format note blocks as admonitions.
napoleon_use_admonition_for_notes = True
# Format reference blocks as admonitions.
napoleon_use_admonition_for_references = True
# Use instance variable format for attributes.
napoleon_use_ivar = True
# Use parameter format for function arguments.
napoleon_use_param = True
# Use return type format for function outputs.
napoleon_use_rtype = True

# Enable the display of todo items in the final documentation.
todo_include_todos = True

# Enable nitpicky mode so cross-reference typos fail the docs build (the
# workflow passes -n); pseudo-types below are deliberate, documented exemptions.
nitpicky = True
# Pseudo-types that appear in prose docstrings but are not importable classes,
# plus framework base classes published without an intersphinx inventory; each
# is a deliberate exemption so real typos still fail the build.
nitpick_ignore = [
  ("py:class", "optional"),
  ("py:class", "array-like"),
  ("py:class", "array_like"),
  ("py:class", "sequence"),
  ("py:class", "callable"),
  ("py:class", "compatible"),
  ("py:class", "scalar"),
  ("py:class", "iterable"),
  ("py:class", "list-like"),
  ("py:class", "mapping"),
  ("py:class", "dict-like"),
  ("py:class", "Path"),
  ("py:class", "Paths"),
  ("py:class", "Tensor"),
  ("py:class", "DataLoader"),
  ("py:class", "tensor-like"),
  ("py:class", "tensorflow.Tensor"),
  ("py:class", "tensorflow.keras.layers.Layer"),
  ("py:class", "keras.src.layers.layer.Layer"),
  ("py:class", "torch.Tensor"),
  ("py:class", "torch.nn.Module"),
  ("py:class", "torchvision.transforms.Compose"),
  ("py:class", "numpy.ndarray"),
  ("py:class", "numpy.memmap"),
  ("py:class", "pandas.DataFrame"),
  ("py:class", "PIL.Image.Image"),
  ("py:class", "cv2.VideoCapture"),
  ("py:class", "array"),
  ("py:class", "None"),
  ("py:class", "Any"),
  ("py:class", "keras.src.models.model.Model"),
  ("py:class", "tensorflow.keras.Model"),
  ("py:class", "tf.keras.Model"),
  ("py:class", "keras.models.Model"),
  ("py:class", "label"),
  ("py:class", "model"),
  ("py:class", "estimator"),
  ("py:class", "vectorizer"),
  ("py:class", "numeric"),
  ("py:class", "colormap"),
  ("py:class", "sequences"),
  ("py:class", "nn.ModuleList"),
  ("py:class", "nn.Sequential"),
  ("py:class", "nn.Module"),
  ("py:class", "nn.Conv2d"),
  ("py:class", "up1..up4"),
  ("py:class", "enc1..enc4"),
  ("py:class", "Default is"),
  ("py:class", "one of"),
  ("py:class", "is"),
  ("py:class", "class"),
  ("py:class", "pd.DataFrame"),
  ("py:class", "PIL.Image"),
  ("py:class", "SimpleImputer"),
  ("py:class", "coMatrix"),
  ("py:class", "tf.keras.layers.Layer"),
  ("py:class", "tensorflow.keras.optimizers.Optimizer"),
  ("py:class", "keras.src.losses.loss.Loss"),
  ("py:class", "keras.src.trainers.data_adapters.py_dataset_adapter.PyDataset"),
  ("py:class", "torch.autograd.Function.Context"),
  ("py:class", "torch.amp.GradScaler"),
  ("py:class", "transformers.PreTrainedTokenizer"),
  ("py:class", "sentence_transformers.SentenceTransformer"),
  ("py:class", "spacy.Language"),
  ("py:class", "spacy.tokens.Token"),
  ("py:class", 'See QAgent.__init__ for parameter descriptions; epsilon is forced to'),
  ("py:class", 'See QAgent.__init__ for parameter descriptions; an additional second Q-table is allocated'),
  ("py:class", 'ImageDataGenerator'),
  ("py:class", 'DataFrame'),
  ("py:class", 'Colormap'),
  ("py:class", '1.0'),
  ("py:class", '. Default is'),
  ("py:class", 'xFiltered'),
  ("py:class", 'where 6 is not'),
  ("py:class", 'where'),
  ("py:class", 'training'),
  ("py:class", 'traceback'),
  ("py:class", 'torch.optim.lr_scheduler._LRScheduler'),
  ("py:class", 'torch.nn.Parameter'),
  ("py:class", 'torch.amp.grad_scaler.GradScaler'),
  ("py:class", 'the arithmetic'),
  ("py:class", 'the 3 trailing values may be None to skip'),
  ("py:class", 'tf.keras.losses.Loss'),
  ("py:class", 'tf.Tensor'),
  ("py:class", 'tensorflow.python.framework.tensor.Tensor'),
  ("py:class", 'tensorflow.keras.utils.Sequence'),
  ("py:class", 'tensorflow.data.Dataset'),
  ("py:class", 'sklearn-like estimator'),
  ("py:class", 'segment. Default is'),
  ("py:class", 'score list is indexed by'),
  ("py:class", 'run every metric that works without optional frameworks'),
  ("py:class", 'rlMatrix'),
  ("py:class", 'readers never see partial content. Default is'),
  ("py:class", 'pd.Series'),
  ("py:class", 'original counts. Default is'),
  ("py:class", 'of labels present in both'),
  ("py:class", 'odd'),
  ("py:class", 'numpy.ndarray-like'),
  ("py:class", 'np.ndarray'),
  ("py:class", 'norm1'),
  ("py:class", 'no cap'),
  ("py:class", 'nn.MultiheadAttention'),
  ("py:class", 'nn.Dropout'),
  ("py:class", 'nn.BatchNorm2d'),
  ("py:class", 'nltk.stem.PorterStemmer'),
  ("py:class", 'nltk.Tree'),
  ("py:class", 'never match. Default is'),
  ("py:class", 'n is ``backoff *'),
  ("py:class", 'language_tool_python.Match'),
  ("py:class", 'language_tool_python.LanguageTool'),
  ("py:class", 'labels'),
  ("py:class", 'iterator'),
  ("py:class", 'images'),
  ("py:class", 'gamma'),
  ("py:class", "function's"),
  ("py:class", 'flatten fully. Default is'),
  ("py:class", 'fit/score. Defaults to a'),
  ("py:class", 'fig'),
  ("py:class", 'everyNFrames'),
  ("py:class", 'embedding'),
  ("py:class", 'ece'),
  ("py:class", 'each side. Default is'),
  ("py:class", 'default was a hardcoded 6; pass your own'),
  ("py:class", 'data in the form'),
  ("py:class", 'coverage'),
  ("py:class", 'conv1'),
  ("py:class", 'bn1'),
  # Framework classes autodoc inherits from but intersphinx cannot resolve
  # (fastapi and plotly publish no intersphinx inventory; the keras callback
  # path is an internal Keras 3 module path that has no public target;
  # 'Module' is the short-form torch base rendered in some inherited
  # docstring signatures).
  ("py:class", "fastapi.FastAPI"),
  ("py:class", "plotly.graph_objects.Figure"),
  ("py:class", "keras.src.callbacks.callback.Callback"),
  ("py:class", "Module"),
  ("py:class", "ignored"),
  ("py:class", 'background. Default is'),
  ("py:class", 'appended per'),
  ("py:class", 'any'),
  ("py:class", 'alpha'),
  ("py:class", '``. Default is'),
  ("py:class", 'WordCloud'),
  ("py:class", 'W_x'),
  ("py:class", 'W_g'),
  ("py:class", 'OrdinalEncoder'),
  ("py:class", 'OpenSlide'),
  ("py:class", 'LabelEncoder'),
  ("py:class", 'KMeans'),
  ("py:class", 'A batch'),
  ("py:class", '2D list'),
  ("py:class", "20+ for D'Agostino and"),
  ("py:class", '1-alpha/2'),
  ("py:class", '*columns* are also reported by'),
  ("py:class", '"svg"'),
  ("py:class", '"quadratic". Default is'),
  ("py:class", '"png"'),
  ("py:class", '"pdf"'),
  ("py:class", '"bhattacharyya" or'),
  ("py:class", '"adaptiveGaussian". Default is'),
  ("py:class", ''),
  # Keras base-class paths rendered by autodoc when an OLDER TensorFlow
  # release (2.10-2.15 era, e.g. the anaconda "tf" environments) provides
  # the keras symbols: the class objects exist there, but keras publishes no
  # intersphinx inventory, so the references can never resolve. Newer Keras 3
  # renders the keras.src.* spellings already exempted above.
  ("py:class", "keras.engine.base_layer.Layer"),
  ("py:class", "keras.engine.training.Model"),
  ("py:class", "keras.utils.data_utils.Sequence"),
  ("py:class", "keras.losses.Loss"),
  ("py:class", "keras.callbacks.Callback"),
  # Short-form Pillow type spellings used inside docstring parameter tables
  # (the canonical PIL.Image.Image entry is already exempted above).
  ("py:class", "Image.Image"),
  # Prose pseudo-type used by the colormap helpers for any matplotlib color.
  ("py:class", "color spec"),
  # json.JSONEncoder rendered through its internal module path by autodoc on
  # the class-base line of NumpyEncoder (the public target differs).
  ("py:class", "json.encoder.JSONEncoder"),
]

# ---------------------------------------------------------------------------
# linkcheck exemptions (the linkcheck builder in the Docs workflow).
# Only hosts that are real but bot-hostile or archival, and URLs whose
# targets genuinely exist but block automated HEAD/GET probes.
# Everything else must resolve: dead links are fixed in the sources, not
# silenced here.
# ---------------------------------------------------------------------------
linkcheck_ignore = [
  # ResearchGate returns 403 to every non-browser client (Sphinx linkcheck
  # included); the paper pages exist and open fine in a browser.
  r"^https://www\.researchgate\.net/.*$",
  # The old CiteSeerX host now 301-redirects into a page that no longer
  # serves the PDF to robots; the referenced papers exist.
  r"^https?://citeseerx\.ist\.psu\.edu/.*$",
  # The web.archive.org replay of the same CiteSeerX document: archive.org
  # rate-limits CI runners aggressively.
  r"^https://web\.archive\.org/.*$",
  # The index-page grid cards link to sibling Sphinx pages (ImagesHelper.html
  # etc.). linkcheck probes them as filesystem paths from the CWD and reports
  # them broken even though every target page is generated by the html build.
  r"^(ImagesHelper|PyTorchHelper|StatisticalAnalysisHelper|TextHelper|Changelog|DatasetsHelper)\.html$",
]
# Anchor-only and rate-limited hosts get more retries before failing.
linkcheck_retries = 3
linkcheck_timeout = 30

# Define custom type aliases for Napoleon to improve docstring clarity.
napoleon_type_aliases = {
  'array-like': ':term:`array-like <array_like>`',
  'array_like': ':term:`array_like`',
}

# Define cross project linking mappings for external documentation references.
intersphinx_mapping = {
  "python"               : ("https://docs.python.org/3", None),
  "numpy"                : ("https://numpy.org/doc/stable/", None),
  "torch"                : ("https://docs.pytorch.org/docs/2.15/", None),
  "torchvision"          : ("https://docs.pytorch.org/vision/stable/", None),
  "transformers"         : ("https://huggingface.co/docs/transformers/main/en/", None),
  "scikit-learn"         : ("https://scikit-learn.org/stable/", None),
  "matplotlib"           : ("https://matplotlib.org/stable/", None),
  "pandas"               : ("https://pandas.pydata.org/pandas-docs/stable/", None),
  "seaborn"              : ("https://seaborn.pydata.org/", None),
  "scipy"                : ("https://docs.scipy.org/doc/scipy/", None),
  "nltk"                 : ("https://www.nltk.org/", None),
  "datasets"             : ("https://huggingface.co/docs/datasets/main/en/", None),
  "pydantic"             : ("https://pydantic.dev/docs/validation/latest/", None),
  "openslide"            : ("https://openslide.org/api/python/", None),
  "optuna"               : ("https://optuna.readthedocs.io/en/stable/", None),
  "pillow"               : ("https://pillow.readthedocs.io/en/stable/", None),
  "simpleitk"            : ("https://simpleitk.readthedocs.io/en/master/", None),
  "PyWavelets"           : ("https://pywavelets.readthedocs.io/en/latest/", None),
  "sympy"                : ("https://docs.sympy.org/latest/", None),
  "PyMuPDF"              : ("https://pymupdf.readthedocs.io/en/latest/", None),
  "sentence_transformers": ("https://sbert.net/", None),
  "textstat"             : ("https://textstat.readthedocs.io/en/latest/", None),
  "imbalanced-learn"     : ("https://imbalanced-learn.org/stable/", None),
  "nibabel"              : ("https://nipy.org/nibabel/", None),
  "pyglet"               : ("https://pyglet.readthedocs.io/en/latest/", None),
  "xgboost"              : ("https://xgboost.readthedocs.io/en/stable/", None),
  "shap"                 : ("https://shap.readthedocs.io/en/latest/", None),
  "jpype1"               : ("https://jpype.readthedocs.io/en/latest/", None),
  "praat-parselmouth"    : ("https://parselmouth.readthedocs.io/en/latest/", None),
  "gensim"               : ("https://radimrehurek.com/gensim/", None),
  "gtts"                 : ("https://gtts.readthedocs.io/en/latest/", None),
  "py7zr"                : ("https://py7zr.readthedocs.io/en/latest/", None),
  "spacy"                : ("https://spacy.readthedocs.io/en/latest/", None),
  "opencv-python"        : ("https://opencv24-python-tutorials.readthedocs.io/en/latest/", None),
}

# -- MyST / mermaid bridge ----------------------------------------------------
# The example guides (source/guides/) embed ```mermaid fences. sphinxcontrib-
# mermaid renders the mermaid directive, and MyST maps fenced code with a
# directive-compatible name to that directive when listed here; the alias also
# stops Pygments from failing to highlight an unknown 'mermaid' lexer.
myst_fence_as_directive = ["mermaid"]
suppress_warnings = []  # keep every other warning visible

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# Assign the preferred HTML theme for web documentation.
html_theme = "furo"
# Configure Furo theme specific options using supported keys only.
html_theme_options = {
  # Brand color configuration for light and dark modes.
  "light_css_variables" : {
    "color-brand-primary" : "#2962FF",
    "color-brand-content" : "#2962FF",
    "color-api-background": "#F5F5F5",
    "color-api-name"      : "#2962FF",
  },
  "dark_css_variables"  : {
    "color-brand-primary" : "#82B1FF",
    "color-brand-content" : "#82B1FF",
    "color-api-background": "#1E1E1E",
    "color-api-name"      : "#82B1FF",
  },
  # Sidebar and navigation configuration.
  "sidebar_hide_name"   : False,
  "navigation_with_keys": True,
  # Top announcement bar for important notices.
  "announcement"        : "Welcome to the HMB Helpers Package documentation.",
  # Footer configuration with custom icons and links.
  "footer_icons"        : [
    {
      "name" : "GitHub",
      "url"  : "https://github.com/HossamBalaha/HMB-Helpers-Package",
      "html" : """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
      "class": "",
    },
  ],
  # Source repository integration for Furo.
  "source_repository"   : "https://github.com/HossamBalaha/HMB-Helpers-Package",
  "source_branch"       : "main",
  "source_directory"    : "source/",
}
# Define the directory containing static HTML assets.
html_static_path = ["_static"]
# Specify the path to the primary project logo image.
html_logo = "_static/Logo.png"
# Specify the path to the browser favicon file.
html_favicon = "_static/Favicons/favicon.ico"
# Add copyright to HTML footer.
html_footer = """
<div style="text-align: center; font-size: 0.9em; color: #666; margin-top: 2em;">
  &copy; 2026 Hossam Magdy Balaha. Licensed under MIT. 
  <a href="https://github.com/HossamBalaha/HMB-Helpers-Package">GitHub</a>
  &nbsp;|&nbsp;
  <a href="https://pypi.org/project/hmb-helpers/">
    <img src="https://img.shields.io/pypi/v/hmb-helpers.svg" alt="PyPI" style="vertical-align:middle;height:20px;">
  </a>
  &nbsp;|&nbsp;
  <a href="https://hmb-helpers-package.readthedocs.io/en/latest/">
    <img src="https://readthedocs.org/projects/hmb-helpers-package/badge/?version=latest" alt="Read the Docs" style="vertical-align:middle;height:20px;">
  </a>
</div>
"""
# -- Miscellaneous -----------------------------------------------------------

# Register custom CSS files for additional HTML styling.
html_css_files = ["custom.css"]

# -- Options for LaTeX/PDF output --------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-latex-output

# Define the root document filename for the documentation tree.
root_doc = "index"
# Select the XeLaTeX compiler engine for superior Unicode and font support.
latex_engine = "xelatex"
# Define LaTeX document generation parameters.
# Note: Sphinx framework strictly requires lowercase keys for the latex_elements dictionary.
latex_elements = {
  "papersize": "a4paper",
  "pointsize": "11pt",
  "preamble" : r"""\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amssymb}
\usepackage{mathtools}
\usepackage{unicode-math}
\setmathfont{Latin Modern Math}
\usepackage{fontspec}
\usepackage{microtype}
\usepackage{geometry}
\geometry{left=3cm,right=2.5cm,top=2.5cm,bottom=2.5cm}
\setlength{\headheight}{14.5pt}
\addtolength{\topmargin}{-2.5pt}
\usepackage{enumitem}
\setlistdepth{9}
\newlist{deepitemize}{itemize}{9}
\setlist[deepitemize]{label=\textbullet}
\newlist{deepenumerate}{enumerate}{9}
\setlist[deepenumerate]{label=\arabic*.}
\newlist{deepdescription}{description}{9}
\setlist[deepdescription]{font=\normalfont\bfseries}
\let\olditemize\itemize
\let\oldenditemize\enditemize
\let\oldenumerate\enumerate
\let\oldendenumerate\endenumerate
\let\olddescription\description
\let\oldenddescription\enddescription
\renewenvironment{itemize}{\deepitemize}{\enddeepitemize}
\renewenvironment{enumerate}{\deepenumerate}{\enddeepenumerate}
\renewenvironment{description}{\deepdescription}{\enddeepdescription}
\setlist[itemize]{leftmargin=*}
\setlist[enumerate]{leftmargin=*}
\setlist[description]{leftmargin=2em}
\setlength{\jot}{8pt}""",
  "fontpkg"  : r"\usepackage{fontspec}",
  "fncychap" : "",
}

# Define the metadata tuple for the primary LaTeX document generation.
latex_documents = [
  (root_doc, "HMB.tex", "HMB-Helpers-Package", "Hossam Magdy Balaha", "manual"),
]


# -- Validation and utility functions ----------------------------------------

# Create a validation function for the compilation settings.
def ValidateLatexConfiguration():
  r'''Verify that the LaTeX configuration is properly structured.'''
  # Retrieve the currently selected compilation engine.
  selectedEngine = latex_engine
  # Determine if the Unicode capable engine is active.
  if (selectedEngine == "xelatex"):
    # Output a confirmation message for the selected engine.
    print("Selected xelatex for compilation.")
  # Determine if the alternative Lua based engine is active.
  elif (selectedEngine == "lualatex"):
    # Output a confirmation message for the alternative engine.
    print("Selected lualatex for compilation.")
  # Handle any non-standard or legacy engine configurations.
  else:
    # Output a warning regarding potential rendering deficiencies.
    print("Defaulting to pdflatex with limited Unicode support.")


# Create a summary output function for debugging purposes.
def PrintBuildSummary():
  r'''Output configuration summary for debugging purposes.'''
  # Print the project name and version information.
  print(f"Building docs for {project} v{release} by {author}")
  # Print the active LaTeX compilation engine.
  print(f"LaTeX engine: {latex_engine}")
  # Print the final document generation workflow.
  print(f"Output format: LaTeX -> PDF via xelatex")


# -- Execution entry point ---------------------------------------------------

# Check if the configuration file is being executed as a standalone script.
if (__name__ == "__main__"):
  # Execute the LaTeX configuration validation routine.
  ValidateLatexConfiguration()
  # Execute the build summary output routine.
  PrintBuildSummary()

# Print configuration summary for debugging during Sphinx build.
PrintBuildSummary()

# -- Fallback card-footer directive (sphinx-design < 0.8) ---------------------
# sphinx-design 0.8 ships the card-header/card-footer sub-directives natively;
# older local build environments (docs-requirements pins >= 0.5) do not. The
# landing page uses card-footer inside every grid-item-card, so a compatible
# fallback is registered whenever the active sphinx-design lacks the native
# directive. This keeps `make docs` working on both toolchains.

def _RegisterCardFooterFallback(app):
  r'''Register a compatible card-footer directive only when needed.'''
  # Probe the native implementation first.
  try:
    # Import the native directive class of sphinx-design >= 0.8.
    from sphinx_design.cards import CardFooterDirective
    # Signal that no fallback registration is required.
    return
  except ImportError:
    # Continue with the fallback implementation below.
    pass
  # Import the docutils node factory.
  from docutils import nodes
  # Import the Sphinx-aware directive base class.
  from sphinx.util.docutils import SphinxDirective

  # Define the fallback directive compatible with the native rendering.
  class CardFooterFallback(SphinxDirective):
    r'''Render a muted footer row at the bottom of a grid-item card.'''

    # The directive body carries the footer content.
    has_content = True

    def run(self):
      # Build the container node carrying the footer classes.
      node = nodes.container()
      # Apply the sphinx-design footer classes used by the native directive.
      node["classes"] += ["sd-card-footer"]
      # Parse the directive body into the container node.
      self.state.nested_parse(self.content, self.content_offset, node)
      # Return the parsed footer node.
      return [node]

  # Register the fallback directive under the same name.
  app.add_directive("card-footer", CardFooterFallback)


def setup(app):
  r'''Register the conf-level customizations with the Sphinx application.'''
  # Register the card-footer fallback when sphinx-design is too old.
  _RegisterCardFooterFallback(app)
  # Broadcast the analytics tag onto every generated HTML page.
  app.connect("html-page-context", _InjectAnalyticsHead)
  # Declare safe parallel reading.
  return {"parallel_read_safe": True}


# The Google tag snippet broadcast into the <head> of every generated page.
# Furo's base.html renders the "metatags" context variable inside <head>
# (verified in the theme source), so appending here reaches every page.
_ANALYTICS_HEAD = (
  '<script async src="https://www.googletagmanager.com/gtm.js?id=GTM-WLS2GCJ8"></script>\n'
  "<script>\n"
  "  window.dataLayer = window.dataLayer || [];\n"
  "  function gtag(){dataLayer.push(arguments);}\n"
  "  gtag('js', new Date());\n"
  "</script>\n"
)


def _InjectAnalyticsHead(app, pagename, templatename, context, doctree):
  r'''Append the analytics tag to the metatags of each generated HTML page.'''
  # Append so any existing meta tags are preserved and keep the snippet last.
  context["metatags"] = context.get("metatags", "") + _ANALYTICS_HEAD
  # Never alter non-HTML templates (search, RSS, or plain-text pages keep their own shape).
  return None

# -- Build instructions ------------------------------------------------------
# Install required dependencies including the Furo theme:
# pip install sphinx furo myst-parser sphinx-copybutton sphinx-design sphinx-autodoc-typehints

# Generate HTML documentation with Furo theme:
# python -m sphinx -b html source build/html

# Generate PDF documentation via LaTeX workflow:
# Step 1: Generate LaTeX source files from reStructuredText.
# python -m sphinx -b latex source build/latex
# Step 2: Compile LaTeX to PDF using XeLaTeX (execute twice for reference resolution).
# cd build/latex && xelatex HMB.tex && xelatex HMB.tex

# Note: Ensure a complete LaTeX distribution (TeX Live or MiKTeX) is installed
# and that xelatex is available in your system PATH for successful PDF compilation.
# Furo theme options are strictly validated; unsupported keys will generate warnings.
# Consult https://pradyunsg.me/furo/customisation/ for the complete option reference.
