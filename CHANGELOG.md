# Changelog

## v1.0.0 — 2026-08-27

First public release, accompanying the submission of *Time-Series Foundation Model for Bearing
Fault Diagnosis under Confounded, Data-Scarce Conditions* to Mechanical Systems and Signal
Processing and the Master's thesis of D.-E. Tamine (Université 20 Août 1955 – Skikda, 2026).

* Training / evaluation code for the four PEFT modes on MOMENT-1-small (five-fold
  recording-grouped CV, 46-fold LORO on the four bearing classes).
* Split-conformal and MC-dropout uncertainty layer; schema-constrained local LLM report layer.
* Raw result files of every reported run and the recording-level split manifests.
* Scripts that regenerate every figure of the article from the result files and the raw data.
