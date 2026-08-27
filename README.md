# Parameter-efficient fine-tuning of a time-series foundation model for bearing fault diagnosis (Fraunhofer LBF wind-turbine corpus)

**Author:** Dhiya-Eddine Tamine — Department of Petrochemical Engineering, University of 20 August 1955, Skikda, Algeria (dhiyaeddine@univ-skikda.dz)
**Co-authors / supervisors:** Enrico Zio (Mines Paris–PSL; Politecnico di Milano) and Adlen Kerboua (LGMM, University of 20 August 1955, Skikda)

This repository contains the code, the recording-level split manifests, and the raw result
files behind two documents:

* **Journal article (submitted):** D.-E. Tamine, E. Zio, A. Kerboua, *Time-Series Foundation
  Model for Bearing Fault Diagnosis under Confounded, Data-Scarce Conditions*, submitted to
  *Mechanical Systems and Signal Processing*, 2026.
* **Master's thesis:** D.-E. Tamine, *Extreme Parameter-Efficient Fine-Tuning of a Time-Series
  Foundation Model for Rolling-Element Bearing Fault Diagnosis under Confounded, Data-Scarce
  Conditions*, Master's thesis (Automation and Control in Petrochemical Industries),
  Université 20 Août 1955 – Skikda, 2026. Supervisor: Dr. Adlen Kerboua; co-supervisor:
  Prof. Enrico Zio.

Every number in both documents is computed from the files in `results/moment/`; nothing is
transcribed by hand. See `CITATION.cff` for machine-readable citations.

## What is here

A frozen MOMENT-1-small time-series foundation model (37.9 M parameters) is adapted to a
five-class machine-condition task (Healthy, InnerRace, OuterRace, RollerElement, Mass
imbalance) on the public Fraunhofer LBF small wind-turbine dataset (82 recordings,
74 kHz front-bearing accelerometer, 49 079 one-second windows) with four
parameter-efficient fine-tuning (PEFT) modes, evaluated under recording-grouped
cross-validation so that no recording contributes windows to both training and test sets.
A split-conformal uncertainty layer and a schema-constrained local LLM report generator sit
on top of the classifier.

### Headline results (all from `results/moment/`)

Five-fold recording-grouped cross-validation, five classes, 10 epochs per fold
(`metrics_kfold_20260519_145810.jsonl`):

| PEFT mode | Trainable params | Accuracy (%) mean ± SD | Macro-F1 mean ± SD |
|---|---:|---:|---:|
| Linear head | 2 565 | 79.6 ± 7.5 | 0.676 ± 0.088 |
| **RMSNorm gains** | **11 269** | **81.7 ± 7.4** | **0.697 ± 0.087** |
| LoRA rank-8 (Q, V; α = 16) | 117 253 | 75.3 ± 7.3 | 0.640 ± 0.086 |
| Last-2 blocks | 4 723 205 | 71.9 ± 6.8 | 0.617 ± 0.073 |

SDs are population SDs over the five folds (ddof = 0); the sample SDs (ddof = 1) are
8.3 / 8.2 / 8.1 / 7.6. The ordering holds on every fold. Pooled five-fold accuracy of the
RMSNorm model is 81.9 % (40 175 / 49 079 windows).

Leave-one-recording-out on the four bearing classes, 46 folds, RMSNorm
(`summary_loro4_rmsnorm_20260705_145215.json`): pooled accuracy **82.83 %**, pooled
macro-F1 **0.779**; per-class recall Healthy 0.934, InnerRace 0.870, OuterRace 0.558,
RollerElement 0.719.

Split conformal prediction at target coverage 0.90, five recording-disjoint
train/calibration/test partitions (`conformal_summary.json`): LAC coverage 0.879 ± 0.096 with
average set size 1.40 ± 0.34; Mondrian LAC marginal coverage 0.865, per-class 0.817–0.881.
MC-dropout (T = 30) top-class variance 4.31e-3 on correct vs 9.12e-3 on misclassified windows.

Offline report layer, Qwen2.5-3B-Instruct via Ollama, 60 real diagnosis vectors
(`llm_faithfulness_summary.json`): 60/60 schema-valid, 60/60 diagnosis-faithful, 55/60 with
every numeral input-bound (the 8 ungrounded numerals are 24/48/168-hour advisory
timeframes), 23/30 multi-class sets acknowledged.

## Layout

```
notebooks/wtcm_io.py            dataset loader (.mat recordings, channel rates, timestamps, weather join)
notebooks/0[1-4]_*.ipynb        exploratory analysis / confounder audit
notebooks/eda_figures.py        script version of the audit figures (thesis layout)
notebooks/moment_finetune/
    data.py                     1 s windows, 50 % overlap, resample_poly -> 512, per-window z-score;
                                StratifiedGroupKFold (seed 42), LORO splitter
    model.py                    MOMENT-1-small + the four PEFT modes (linear / rmsnorm / lora8 / last2)
    train.py                    10-epoch AdamW + cosine recipe, inverse-frequency class weights
    run.py                      5-fold sweep (per-mode learning rates 1e-3 / 1e-3 / 3e-4 / 1e-4)
    run_loro4.py                46-fold leave-one-recording-out on the four bearing classes
    uncertainty.py              train/calibration/test partitions (seeds 0-4), MC-dropout dumps
    conformal_eval.py           LAC / APS / RAPS / Mondrian coverage, MC-dropout summary
    diagnosis_vector.py         builds the diagnosis vectors passed to the report layer
    aggregate.py, figures_results.py   summaries and result figures
llm/                            schema-constrained Qwen2.5-3B-Instruct work-order generator (Ollama),
                                value-binding validator, faithfulness evaluation, Streamlit demo
results/moment/
    metrics_kfold_20260519_145810.jsonl      20 rows = 4 modes x 5 folds (paper Tables 3-5, Figs. 9-10)
    metrics_loro4_rmsnorm_*.jsonl, summary_loro4_*.json   46 LORO folds (paper Table 6, Fig. 11)
    conformal_summary.json                   paper Tables 7-8, Figs. 12-13
    unc_run_summary.json                     per-partition test accuracy and timing
    llm_faithfulness_summary.json            paper Table 9 (60 real diagnosis vectors) + stored examples
    diagnosis_vector_real.json               one real diagnosis vector (RollerElement window)
manifests/
    recordings.csv               the 82 recordings: file, class, date, windows per recording
    kfold5_seed42.csv            fold membership of every recording (5-fold, seed 42)
    uq_partitions_seeds0-4.csv   train / calibration / test recordings for each UQ seed
figures/make_summary_figures.py  regenerates the result figures from the numbers above
figures/make_audit_figures.py    regenerates the dataset-audit figures from the raw data
```

## Reproducing

1. Download the Fraunhofer LBF dataset (A. Mostafavi, A. Friedmann, *Sci. Data* 11 (2024)
   1108, https://doi.org/10.1038/s41597-024-03934-5) and place its condition folders
   (`Healthy/`, `Bearing/…`, `Low/`, `Mid/`, `High/`, `5_Degrees/`, `12_Degrees/`,
   `15_Degrees/`) and `Weather.xlsx` at the root of this repository; `wtcm_io.DATA_ROOT`
   resolves to that root.
2. `pip install -r requirements.txt`. Reported runs: Python 3.10, PyTorch 2.5.1+cu124,
   momentfm 0.1.4, transformers 4.33.3, scikit-learn 1.7.2, SciPy 1.15.3, NVIDIA GeForce
   RTX 4060 (8 GB), Windows 10. The `AutonLab/MOMENT-1-small` checkpoint is pulled from the
   Hugging Face hub on first use.
3. Windows + five-fold sweep (about 25 min per mode on the RTX 4060):
   `python -m notebooks.moment_finetune.run --splits kfold --device cuda`, then
   `python -m notebooks.moment_finetune.aggregate`.
4. LORO-4 (about 2 h): `python -m notebooks.moment_finetune.run_loro4 --device cuda`.
5. Uncertainty: `python -m notebooks.moment_finetune.uncertainty --seeds 0,1,2,3,4 --device cuda`,
   then `python -m notebooks.moment_finetune.conformal_eval`.
6. Report layer: install [Ollama](https://ollama.com), `ollama pull qwen2.5:3b-instruct`,
   `pip install -r llm/requirements-llm.txt`, then `python -m llm.eval_faithfulness`.
   The report layer was developed on a base MacBook Pro (Apple M3, 8 GB), where one report
   takes 22–34 s; `llm/run.sh` launches the Streamlit demo.

Fold and partition assignments are deterministic (seed 42 and seeds 0–4; see `manifests/`).
Network initialisation and batch order are not seeded, so re-runs reproduce the numbers up
to run-to-run variation.

## Notes and known discrepancies

* **Learning rates.** `run.py` sets the initial learning rate per mode
  (1e-3 linear, 1e-3 rmsnorm, 3e-4 lora8, 1e-4 last2); `train.py`'s default `lr=1e-3` is
  overridden by `run.py`. The journal article states the per-mode rates. Where the thesis text
  describes a single shared rate of 1e-3, the code and the reported runs are authoritative.
* **Standard deviations.** The article reports population SDs (7.5 / 7.4 / 7.3 / 6.8);
  some thesis drafts quote the sample SD (8.3 for RMSNorm). Both derive from the same
  five fold accuracies in `metrics_kfold_20260519_145810.jsonl`.
* **Macro-F1 with an absent class.** Two of the five folds contain no OuterRace test recording;
  scikit-learn's macro-F1 averages over the classes present in either the true or the
  predicted labels, so windows predicted as OuterRace in those folds add a zero-F1 class
  (fold macro-F1 0.699 and 0.681 despite 89.9 % and 85.8 % accuracy).
* **Shaft speed annotation.** `diagnosis_vector.py` and `llm/` annotate the diagnosis vector
  with characteristic-frequency lines computed for f_r = 0.83 Hz (50 rpm). The dataset
  descriptor gives a nominal shaft speed of 600 rpm, which the article uses. These annotations
  are text context for the report generator only and play no role in classification,
  calibration, or the reported metrics.
* **Spelling.** The distributed dataset spells the outer-race folder `OutterRace`; the code
  keeps that spelling, the documents write OuterRace.
* **Recording days.** Every class was recorded on class-specific days
  (`manifests/recordings.csv`), so a leave-one-day-out split degenerates to
  leave-one-class-out; the evaluation is therefore grouped by recording.

## License and citation

Code: MIT (see `LICENSE`). The dataset is distributed by Fraunhofer LBF under its own terms.
Please cite the journal article (and, where relevant, the thesis) — see `CITATION.cff`.
