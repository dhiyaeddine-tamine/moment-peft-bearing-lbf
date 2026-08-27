"""Aggregate a 5-fold k-fold metrics file into mean +/- std summaries.

Reads the latest (or a named) metrics_kfold_*.jsonl from results/moment/,
computes per-mode mean and std for acc and macro_f1 over the 5 folds,
sums the confusion matrices across folds for each mode, and prints a
markdown-friendly summary block ready to paste into presentation.html.

Usage:
    python -m notebooks.moment_finetune.aggregate              # latest kfold file
    python -m notebooks.moment_finetune.aggregate --file <path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as datamod

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
MODE_ORDER = ["linear", "rmsnorm", "lora8", "last2"]


def _latest_kfold_file() -> Path:
    files = sorted(RESULTS_DIR.glob("metrics_kfold_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no metrics_kfold_*.jsonl under {RESULTS_DIR}")
    return files[-1]


def _load(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    grp = df.groupby("mode")
    out = pd.DataFrame({
        "n_folds":     grp.size(),
        "trainable":   grp["trainable"].first(),
        "acc_mean":    grp["acc"].mean(),
        "acc_std":     grp["acc"].std(ddof=1),
        "macro_f1_mean": grp["macro_f1"].mean(),
        "macro_f1_std":  grp["macro_f1"].std(ddof=1),
        "train_s_mean": grp["train_time_s"].mean(),
    })
    out = out.reindex([m for m in MODE_ORDER if m in out.index])
    return out


def sum_confusion(rows: list[dict], mode: str, n_classes: int = 5) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for r in rows:
        if r["mode"] == mode:
            cm += np.asarray(r["confusion"], dtype=np.int64)
    return cm


def per_class_table(rows: list[dict], mode: str) -> pd.DataFrame:
    """Per-class precision/recall/F1 averaged across the folds of one mode."""
    keep = [r for r in rows if r["mode"] == mode]
    if not keep:
        return pd.DataFrame()
    prec = np.array([r["per_class_prec"] for r in keep])
    rec  = np.array([r["per_class_rec"]  for r in keep])
    f1   = np.array([r["per_class_f1"]   for r in keep])
    sup  = np.array([r["per_class_support"] for r in keep]).sum(axis=0)
    cls = datamod.CLASS_NAMES
    return pd.DataFrame({
        "class":      cls,
        "support":    sup,
        "prec_mean":  prec.mean(axis=0),
        "prec_std":   prec.std(axis=0, ddof=1) if len(keep) > 1 else np.zeros(len(cls)),
        "rec_mean":   rec.mean(axis=0),
        "rec_std":    rec.std(axis=0, ddof=1) if len(keep) > 1 else np.zeros(len(cls)),
        "f1_mean":    f1.mean(axis=0),
        "f1_std":     f1.std(axis=0, ddof=1) if len(keep) > 1 else np.zeros(len(cls)),
    })


def _fmt_pct(m: float, s: float) -> str:
    return f"{100*m:.2f} +/- {100*s:.2f} %"


def _fmt_f1(m: float, s: float) -> str:
    return f"{m:.3f} +/- {s:.3f}"


def print_summary(path: Path) -> None:
    rows = _load(path)
    summary = summarize(rows)

    print(f"# 5-fold summary from {path.name}")
    print(f"#   {len(rows)} rows, {summary['n_folds'].iloc[0]} folds per mode\n")

    # main scoreboard
    print("| Mode    | Trainable | n_folds | Val. accuracy        | Macro F1            | Train s (avg) |")
    print("|---------|----------:|:-------:|:--------------------:|:-------------------:|--------------:|")
    for mode, row in summary.iterrows():
        print(f"| {mode:<7} | {int(row['trainable']):>9,} | {int(row['n_folds']):^7} | "
              f"{_fmt_pct(row['acc_mean'], row['acc_std']):^20} | "
              f"{_fmt_f1(row['macro_f1_mean'], row['macro_f1_std']):^19} | "
              f"{row['train_s_mean']:>13.1f} |")

    # per-class for the winning (best mean acc) mode
    winner = summary["acc_mean"].idxmax()
    print(f"\n## Per-class (winning mode = {winner})")
    pc = per_class_table(rows, winner)
    print("| Class         | Support | Precision           | Recall              | F1                  |")
    print("|---------------|--------:|:-------------------:|:-------------------:|:-------------------:|")
    for _, r in pc.iterrows():
        print(f"| {r['class']:<13} | {int(r['support']):>7,} | "
              f"{_fmt_f1(r['prec_mean'], r['prec_std']):^19} | "
              f"{_fmt_f1(r['rec_mean'],  r['rec_std']):^19} | "
              f"{_fmt_f1(r['f1_mean'],   r['f1_std']):^19} |")

    # confusion matrix (summed over folds)
    cm = sum_confusion(rows, winner)
    cls = datamod.CLASS_NAMES
    print(f"\n## Confusion matrix (summed over {summary.loc[winner, 'n_folds']} folds) - {winner}")
    print("|              | " + " | ".join(f"{c:>9}" for c in cls) + " |")
    print("|--------------|" + "|".join(["----------:"] * len(cls)) + "|")
    for i, row_cls in enumerate(cls):
        print(f"| **{row_cls:<10}** | " + " | ".join(f"{cm[i, j]:>9,}" for j in range(len(cls))) + " |")

    # write artifact next to source
    out_md = path.with_suffix(".summary.md")
    with open(out_md, "w") as fh:
        # re-emit the same content into the file
        fh.write(f"# 5-fold summary from {path.name}\n\n")
        fh.write(summary.to_markdown(floatfmt=".4f"))
        fh.write("\n\n## Per-class (winning mode = " + winner + ")\n\n")
        fh.write(pc.to_markdown(index=False, floatfmt=".4f"))
        fh.write(f"\n\n## Confusion matrix (summed) - {winner}\n\n")
        cm_df = pd.DataFrame(cm, index=cls, columns=cls)
        fh.write(cm_df.to_markdown())
        fh.write("\n")
    print(f"\nwrote {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=None, help="metrics_kfold_*.jsonl to read (default: latest)")
    args = ap.parse_args()
    path = Path(args.file) if args.file else _latest_kfold_file()
    print_summary(path)


if __name__ == "__main__":
    main()
