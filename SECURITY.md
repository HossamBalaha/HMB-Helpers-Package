<!--
SECURITY.md for HMB-Helpers-Package
This file defines the security policy for the package: supported versions, how to report vulnerabilities, what is in
scope, the expectations for coordinated disclosure, the "as is" no-warranty and non-responsibility notice, and the
third-party dependency non-responsibility boundaries.
-->

# Security Policy — HMB Helpers Package

## Supported Versions

| Version  | Supported | Notes                                                                   |
|----------|-----------|-------------------------------------------------------------------------|
| 0.5.x    | Yes       | Current release line; receives security-related fixes.                  |
| <= 0.4.x | No        | Prior releases are no longer maintained; upgrade to the latest release. |

## Reporting a Vulnerability

If you discover a security vulnerability in this package, **do not open a public GitHub issue**.

1. Email the maintainer directly at **h3ossam@gmail.com** with the subject "Security Report: HMB-Helpers-Package".
2. Include sufficient detail to reproduce the issue: the module and function involved, a minimal code snippet, the
   package version, and the affected environment.
3. Allow a reasonable window for acknowledgement (target: within 72 hours) before any public disclosure.
4. Coordinated disclosure is preferred: the maintainer will fix the issue, release a patched version, and credit the
   reporter (unless anonymity is requested).

## Scope

**In scope:**

- Code shipped inside the `HMB` package (all 44 modules) and the bundled example scripts in `HMB/Examples`.
- Packaging metadata (`setup.py`, `MANIFEST.in`) that could affect installations.
- Repository workflow files that could lead to code execution or credential leakage.

**Out of scope:**

- Vulnerabilities in third-party dependencies themselves — report those to the upstream project. (The `NOTICE` file
  summarizes the major dependencies.)
- Issues that require already-malicious local code execution or unrestricted physical access to the user's machine.
- Denial-of-service through deliberately resource-heavy workloads (many helpers process large media by design and
  document their resource requirements).

## No Warranty and Non-Responsibility

- The package is provided strictly "as is" and "as available", for research, educational, and development
  purposes, without warranty of any kind. Nothing in the code, examples, or documentation is guaranteed to be
  correct, safe, or fit for any particular purpose.
- The author does not carry any responsibility or liability for anything that happens directly or indirectly
  from using (or misusing) this code, including but not limited to data loss, software or hardware damage,
  incorrect results, security incidents, or any consequential damages.
- Users are solely responsible for reviewing, testing, validating, and securing any workflow they build on top
  of this package before relying on it.

## Third-Party Dependencies

- Most of the code depends on external third-party packages (see `NOTICE` and `requirements.txt`). If a
  security breach, vulnerability, or supply-chain compromise happens in one of those dependencies, that is a
  matter for the affected dependency's own maintainers — it is not the responsibility of this package's
  author.
- Vulnerabilities in dependencies should be reported to the upstream project's security channels and tracked
  in their public advisories (for example, the Python Packaging Advisory Database), not to this repository.
- No guarantee is provided regarding the availability, security, or timely patching of any third-party
  dependency. Audit your own environment (for example with `pip-audit`) and pin exact versions for production
  use.

## Security Considerations When Using This Package

- Install the package from PyPI (`pip install hmb-helpers`) and pin exact versions in production environments.
- Install only the extras you actually need; every optional dependency widens your attack surface.
- Be cautious when processing untrusted inputs (PDFs, images, archives, videos). Several helpers exist to process
  such files; treat suspicious input files as untrusted data.
- Saved model/object files loaded with `pickle` (for example `.pkl` files written by helpers) must only be opened
  from trusted sources; deserializing a crafted pickle file can execute code on load. Treat unknown `.pkl` files
  as untrusted data.
- Never hardcode credentials in scripts or configuration files. Use environment variables and keep `.env` files
  out of version control (`.gitignore` already excludes `.env`).

## Preferred Languages

English is preferred for security reports.
