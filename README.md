# MOMENT-PEFT bearing fault diagnosis on the Fraunhofer LBF wind-turbine corpus

Code, split manifests and result files for

> D.-E. Tamine, E. Zio, A. Kerboua, *Time-Series Foundation Model for Bearing Fault
> Diagnosis under Confounded, Data-Scarce Conditions*, submitted to
> Mechanical Systems and Signal Processing (2026).

Everything reported in the paper (Tables 3–10, Figs. 9–13) is computed from the
files in `results/moment/`; nothing is transcribed by hand.

## Layout

```
notebooks/wtcm_io.py            dataset loader (.mat recordings, channel rates, timestamps)
notebooks/0[1-4]_*.ipynb        exploratory analysis / confounder audit (Figs. 2–8, 14–15)
notebooks/eda_figures.py        script version of the audit figures
notebooks/moment_finetune/
    data.py                     1 s windows, 50 % overlap, resample_poly -> 512, z-score;
                                StratifiedGroupKFold (seed 42), LORO splitter
    model.py                    MOMENT-1-small + 4 PEFT modes (linear / rmsnorm / lora8 / last2)
    train.py                    10-epoch AdamW + cosine recipe, class-weighted CE
    run.py                      5-fold sweep (per-mode LR: 1e-3 / 1e-3 / 3e-4 / 1e-4)
    run_loro4.py                46-fold leave-one-recording-out on the four bearing classes
    uncertainty.py              train/cal/test partitions (seeds 0–4), MC-dropout dumps
    conformal_eval.py           LAC / APS / RAPS / Mondrian coverage, MC-dropout summary
    diagnosis_vector.py         builds the diagnosis vectors passed to the report layer
    aggregate.py, figures_results.py   summaries and result figures
llm/                            schema-constrained Qwen2.5-3B-Instruct work-order generator
                                (Ollama), value-binding validator, faithfulness evaluation
results/moment/
    metrics_kfold_20260519_145810.jsonl      20 rows = 4 modes x 5 folds (Tables 3–5, Figs. 9–10)
    metrics_loro4_rmsnorm_*.jsonl, summary_loro4_*.json   46 LORO folds (Table 6, Fig. 11)
    conformal_summary.json                   Tables 7–8, Figs. 12–13
    unc_run_summary.json                     per-partition test accuracy and timing
    llm_faithfulness_summary.json            Table 9 (60 real diagnosis vectors)
    diagnosis_vector_real.json               the worked example of Section 7.6
manifests/
    recordings.csv               the 82 recordings: file, class, date, windows per recording
    kfold5_seed42.csv            fold membership of every recording (5-fold, seed 42)
    uq_partitions_seeds0-4.csv   train / calibration / test recordings for each UQ seed
figures/make_summary_figures.py  regenerates the paper's result figures from the numbers above
figures/make_audit_figures.py    regenerates the dataset-audit figures (Figs. 3-8, 14-15) from the raw data
```

## Reproducing

1. Download the Fraunhofer LBF dataset (Mostafavi & Friedmann, *Sci. Data* 11 (2024) 1108;
   Zenodo) and place its condition folders (`Healthy/`, `Bearing/…`, `Low/`, `Mid/`, `High/`,
   `5_Degrees/`, …) and `Weather.xlsx` at the root of this repository. `wtcm_io.DATA_ROOT`
   resolves to that root.
2. `pip install -r requirements.txt` (tested with Python 3.10, PyTorch 2.5.1+cu124,
   momentfm 0.1.4, transformers 4.33.3, scikit-learn 1.7.2, SciPy 1.15.3, on an
   RTX 4060 8 GB; the MOMENT-1-small checkpoint `AutonLab/MOMENT-1-small` is pulled from the
   Hugging Face hub on first use).
3. Windows + 5-fold sweep (~25 min per mode on the RTX 4060):
   `python -m notebooks.moment_finetune.run --splits kfold --device cuda`
   then `python -m notebooks.moment_finetune.aggregate`.
4. LORO-4 (~2 h): `python -m notebooks.moment_finetune.run_loro4 --device cuda`
5. Uncertainty: `python -m notebooks.moment_finetune.uncertainty --seeds 0,1,2,3,4 --device cuda`
   then `python -m notebooks.moment_finetune.conformal_eval`
6. Report layer: install [Ollama](https://ollama.com), `ollama pull qwen2.5:3b-instruct`,
   `pip install -r llm/requirements-llm.txt`, then `python -m llm.eval_faithfulness`.

Fold assignment is deterministic (seed 42; see `manifests/`). Network initialisation and
batch order are not seeded, so re-runs reproduce the numbers up to run-to-run variation.

## Notes

* `notebooks/moment_finetune/diagnosis_vector.py` and `llm/` annotate the diagnosis vector
  with illustrative characteristic-frequency lines computed for f_r = 0.83 Hz (50 rpm). The
  dataset descriptor gives a nominal shaft speed of 600 rpm, which the paper uses; these
  annotations are text context for the report generator only and play no role in
  classification, calibration, or the reported metrics.

* The distributed dataset spells the outer-race folder `OutterRace`; the code keeps that
  spelling, the paper writes OuterRace.
* All five classes are recorded on class-specific days (`manifests/recordings.csv`), so a
  leave-one-day-out split degenerates to leave-one-class-out; see Section 3.3 of the paper.

## License

Code: MIT (see `LICENSE`). The dataset is distributed by Fraunhofer LBF under its own terms.
