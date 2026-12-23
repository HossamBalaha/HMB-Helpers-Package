<!--
DISCLAIMER.md for HMB-Helpers-Package
This file states the legal disclaimer and usage terms for the package: liability limitations, usage terms, data
privacy, AI-generated code risks, and domain-specific disclaimers (medical, research, and third-party dependencies).
-->

# Legal Disclaimer — HMB Helpers Package

**Package:** HMB Helpers Package (`hmb-helpers`) — version 0.8.0 and all prior versions **Author and Maintainer:**
Hossam Magdy Balaha (h3ossam@gmail.com)
**License:** MIT (see the `LICENSE` file)
**Last updated:** 2026-12-08

This disclaimer is prominently referenced from `README.md`. It applies to the software, its source code, example
scripts, documentation, and any distributed materials (collectively, the "Software").

---

## 1. Limitation of Liability

- The Software is provided "as is" and "as available", without warranty of any kind, express or implied, including
  but not limited to the warranties of merchantability, fitness for a particular purpose, and non-infringement.
- The author assumes no liability for any damages arising directly or indirectly from the use, misuse, or inability
  to use the Software, including data loss, hardware damage, lost profits, business interruption, or any
  consequential, incidental, special, or punitive damages.
- Statistical metrics, plots, model evaluations, and any analytical outputs produced by the Software are estimates
  and reference implementations. They must be independently validated before being relied upon in any report,
  publication, or decision.
- In no event shall the author's total liability for claims relating to the Software exceed zero dollars (i.e., the
  author is not liable for any damages), to the maximum extent permitted by applicable law.

## 2. Usage Terms

- Use, modification, and distribution of the Software are governed by the MIT License in the `LICENSE` file.
- Commercial use, modification, distribution, and private use are permitted under the MIT License terms; attribution
  requirements are summarized in `ATTRIBUTION.md`.
- Redistribution must retain the copyright notice and the license text as required by the MIT License.
- The `COPYRIGHT` and `NOTICE` files provide additional provenance and third-party attribution information and
  should be distributed alongside the license where practical.

## 3. Data Privacy and Website Analytics

- The Software itself does not collect, transmit, or store personal data. It runs locally in the user's environment.
- **Website analytics disclosure:** the project's public web surfaces — the GitHub Pages site and the Read the Docs documentation pages — load the Google tag (Google Tag Manager container GTM-WLS2GCJ8, powering Google Analytics) to measure aggregated, cookie-less page views. The tag is broadcast to every page at deploy/build time, is disclosed in the site footer, and is used only to understand documentation traffic. It does not run inside the installed Python package: importing or using `hmb-helpers` performs no network calls to any analytics service. Google's own privacy policy applies to the data it processes (see https://policies.google.com/privacy); visitors who block third-party scripts in their browsers are unaffected.
- Some modules and example scripts read, process, and write user-provided files (images, text, PDFs, audio, CSV
  datasets, and model outputs). Users are solely responsible for handling such data in compliance with the applicable
  privacy regulations (e.g., GDPR, HIPAA) and institutional policies.
- Optional integrations may download third-party assets (pretrained model weights, tokenizers, datasets) from
  external services. Refer to those providers' own terms and privacy policies. Verify the provenance of any
  downloaded weights before use in sensitive applications.
- Environment and resource monitoring helpers (e.g., `ResourceMonitorHelper`) sample local hardware statistics only;
  no telemetry is transmitted to the author or any third party.

## 4. AI-Generated Code Risks

- Parts of the Software, its documentation, and its examples may have been authored or assisted by AI tools. Such
  content is provided without guarantee of correctness, safety, or fitness for any purpose.
- AI-generated or AI-assisted code can contain subtle errors, outdated assumptions, or non-optimal patterns even
  when it appears to work. Users must review, test, and validate all code before using it in production, research
  publications, or safety-relevant settings.
- Do not treat the Software as verified or certified. The test suite improves confidence but does not constitute
  formal verification.

## 5. Domain-Specific Disclaimers

### 5.1 Medical and Clinical Use

- The Software includes modules for medical imaging (whole slide images, DICOM, histopathology workflows). These are
  intended strictly for **research and educational use**.
- The Software is **not** a certified medical device. It has not been evaluated by the FDA, EMA, or any other
  regulatory authority, and it must **not** be used for diagnosis, treatment planning, patient triage, or any
  clinical decision-making.
- Outputs (segmentation masks, classification predictions, attention maps, and similar) must never be interpreted as
  medical advice. A qualified professional must supervise any application involving patient data or human health.

### 5.2 Research and Scientific Use

- Metrics, statistical tests, and plots computed by the Software can be approximate, configurable, or opinionated by
  design. Authors of scientific work remain responsible for the correctness of their methodology, statistical
  reporting, and reproducibility practices.
- Model training utilities (e.g., deep learning pipelines, hyperparameter tuning) can consume substantial
  computational resources. Users are responsible for the cost and environmental impact of their workloads.

### 5.3 Third-Party Dependencies

- The package integrates many third-party libraries (see `NOTICE` and `requirements.txt`). Each dependency carries
  its own license and terms. Notably, `ultralytics` (YOLO) is distributed under **AGPL-3.0** for open-source use, with
  commercial licensing available from the vendor. Distributors of systems that link YOLO functionality must verify
  their compliance with that license independently.
- Pretrained model weights obtained via optional integrations (e.g., timm, transformers, torchvision) remain subject
  to their original licenses and usage policies.
- No warranty is provided regarding the availability, security, or behavior of any third-party dependency.
- Any security breach, vulnerability, or supply-chain compromise originating inside a third-party dependency is a
  matter for that dependency's own maintainers; the author of this package does not carry responsibility for such
  incidents or for their consequences.

## 6. Attribution and Citation

- If the Software supports academic work, please cite it as described in `README.md`, `ATTRIBUTION.md`, and the
  machine-readable `CITATION.cff` manifest.
- Include a copy of the `LICENSE` with any distribution of the Software.

## 7. Contact

Questions about this disclaimer can be directed to the maintainer:

- Hossam Magdy Balaha — h3ossam@gmail.com
- Repository issues: https://github.com/HossamBalaha/HMB-Helpers-Package/issues
