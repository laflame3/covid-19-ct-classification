# Model Card

## Status: no validated model

This revision provides validation infrastructure, not a clinically evaluated model. Its logistic-regression smoke model consumes generated tabular features, never CT images. The resulting checkpoint and metrics only verify deterministic CPU software plumbing and must not be presented as model quality. The positive-class convention is `COVID = 1`.

The historical EfficientNet experiment and its reported 94.07% validation accuracy / 0.9925 AUC are **legacy, unverified observations**: patient-level independence, dataset provenance, label semantics, and an untouched test evaluation cannot be established from repository evidence.

Intended use is software testing and educational research only. Prohibited uses include diagnosis, triage, treatment decisions, patient communication, or any clinical deployment. A future model card must identify the frozen patient-level test set, COVID-positive threshold, sensitivity, specificity, ROC-AUC, PR-AUC, calibration/Brier score, uncertainty intervals, subgroup limits, and external validation.
