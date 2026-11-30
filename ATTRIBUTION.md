<!--
ATTRIBUTION.md for HMB-Helpers-Package
This file consolidates author attribution, citation formats, attribution requirements, and third-party notice
pointers for the package.
-->

# Attribution — HMB Helpers Package

## About the Author

HMB Helpers Package is developed and maintained by **Hossam Magdy Balaha**:

- **Ph.D. Candidate and Graduate Teaching Assistant (GTA)** — Bioengineering Department, J.B. Speed School of
  Engineering, University of Louisville, USA.
- **Assistant Lecturer** — Computer Engineering and Control Systems Department, Faculty of Engineering, Mansoura
  University, Egypt.
- **Research focus:** computer vision, deep learning, medical image analysis, and explainable AI (XAI) for oncology
  and neurology, with 50+ peer-reviewed publications and an H-Index of 30.

- Portfolio (latest details): https://hossambalaha.github.io/
- Email: h3ossam@gmail.com
- GitHub: https://github.com/HossamBalaha

*Author details above were fetched from the author's portfolio (November 2026).*

## How to Cite

If the package supports your research, cite it using one of the following:

1. The machine-readable `CITATION.cff` manifest in the repository root (GitHub renders a native
   "Cite this repository" button from it).
2. The BibTeX records in `README.md` (GitHub record and Zenodo record).
3. The Zenodo record: https://doi.org/10.5281/zenodo.22961799

## Attribution Requirements

If you redistribute or build upon this package, the MIT License requires that you:

1. Include a copy of the `LICENSE` file with any distribution or substantial portion of the Software.
2. Retain the copyright notice (`Hossam Magdy Balaha, 2026`) where the license text is shown.
3. When the package supports published research, credit the author in the publication and its citations as described
   above.
4. For distributions that ship third-party dependencies, preserve their respective license notices — see the `NOTICE`
   file for the prominent components and where to find authoritative license texts.

## Third-Party Attribution

This package builds on many open-source libraries (NumPy, SciPy, PyTorch, TensorFlow/Keras, OpenCV, scikit-learn,
pandas, Pillow, timm, transformers, ultralytics, and more). The `NOTICE` file summarizes the prominent components
and their licenses; it is illustrative rather than exhaustive.

To enumerate the licenses of everything installed in your environment:

```bash
pip install pip-licenses
pip-licenses --format=markdown --with-urls > THIRD_PARTY_LICENSES.md
```

Special note: `ultralytics` (YOLO) is distributed under **AGPL-3.0** for open-source use, with commercial licensing
available from the vendor. Redistributors that link YOLO functionality must verify their compliance with that license
independently. See `DISCLAIMER.md` for the full domain-specific disclaimer.

## Project License

The HMB Helpers Package source code is provided under the MIT License — see the `LICENSE` file for the full text and
the `COPYRIGHT` file for the copyright and SPDX identifier.
