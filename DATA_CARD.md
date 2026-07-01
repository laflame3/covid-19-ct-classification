# Data Card

## Status: BLOCKED

The images currently present in `data/` are legacy repository contents. Their original dataset name, authoritative URL/paper, license and redistribution terms, consent/ethics/de-identification basis, and image-to-patient/study mapping have not been verified.

Consequently, this repository does **not** claim that these images may be redistributed or used for model development. No real-data training or performance claim is supported by the new pipeline. Removing data from Git history would be destructive and requires separate authorization.

Before real-data work resumes, record provenance and license, confirm permitted use/redistribution, obtain a patient/study mapping or official patient-level split, create SHA-256 checksums, and pass `covid-ct <manifest.csv>`.

CI uses only the explicitly synthetic manifest in `tests/fixtures/`; it downloads no medical images or weights.
