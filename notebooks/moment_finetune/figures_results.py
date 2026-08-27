"""Render the results figures the thesis references, from real result arrays.

Outputs (into thesis figures dir + results/moment):
  05_confusion.png        pooled 5-fold rmsnorm confusion (5-class)
  loro_confusion.png      pooled 46-fold LORO-4 confusion (4-class), if present
  conformal_sets.png      per-class Mondrian coverage + set-size, if present
  mc_dropout_var.png      MC-dropout predictive variance, correct vs wrong

USAGE:
    python -m notebooks.moment_finetune.figures_results
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import data as datamod

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
# thesis figures directory (untitled folder 8 build)
THESIS_FIGS = (datamod.wtcm_io.DATA_ROOT / "untitled folder 8" / "thesis" / "figures")
CN5 = datamod.CLASS_NAMES
CN4 = ["Healthy", "InnerRace", "OutterRace", "RollerElement"]

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def _confusion_fig(cm, names, title, path):
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, np.where(row == 0, 1, row))
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2, 1.3 * len(names) + 1.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right"); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{int(cm[i,j])}\n{norm[i,j]*100:.0f}%",
                    ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised")
    fig.tight_layout()
    for p in path:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", *[str(p) for p in path])


def fig_5fold_confusion():
    recs = [json.loads(l) for l in
            open(RESULTS_DIR / "metrics_kfold_20260519_145810.jsonl")]
    rms = [r for r in recs if r["mode"] == "rmsnorm"]
    cm = np.sum([np.array(r["confusion"]) for r in rms], axis=0)
    _confusion_fig(cm, CN5,
                   "MOMENT-RMSNorm, pooled 5-fold confusion (5-class)",
                   [THESIS_FIGS / "05_confusion.png",
                    RESULTS_DIR / "05_confusion.png"])


def fig_loro_confusion():
    sums = sorted(glob.glob(str(RESULTS_DIR / "summary_loro4_rmsnorm_*.json")))
    if not sums:
        print("(no LORO-4 summary yet, skipping loro_confusion.png)")
        return
    s = json.load(open(sums[-1]))
    cm = np.array(s["pooled_confusion"])
    acc = s["overall_acc"] * 100
    _confusion_fig(cm, CN4,
                   f"MOMENT-RMSNorm, pooled 46-fold LORO-4 confusion (acc {acc:.1f}%)",
                   [THESIS_FIGS / "loro_confusion.png",
                    RESULTS_DIR / "loro_confusion.png"])


def fig_conformal_mc():
    js = RESULTS_DIR / "conformal_summary.json"
    if not js.exists():
        print("(no conformal_summary.json yet, skipping conformal/mc figures)")
        return
    d = json.load(open(js))

    # --- conformal: per-class Mondrian coverage + methods set size ---------
    per = d["mondrian_LAC"]["per_class_coverage_mean"]
    sd = d["mondrian_LAC"]["per_class_coverage_sd"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4))
    names = list(per.keys())
    cov = [per[k] for k in names]; err = [sd[k] for k in names]
    a0.bar(range(len(names)), cov, yerr=err, color="#4C78A8", capsize=3)
    a0.axhline(d["target_coverage"], color="crimson", ls="--", label="target 0.90")
    a0.set_xticks(range(len(names))); a0.set_xticklabels(names, rotation=35, ha="right")
    a0.set_ylim(0, 1.05); a0.set_ylabel("empirical coverage")
    a0.set_title("Mondrian (class-conditional) coverage"); a0.legend()

    methods = ["LAC", "APS", "RAPS"]
    sizes = [d["conformal"][m]["set_size_mean"] for m in methods]
    ssd = [d["conformal"][m]["set_size_sd"] for m in methods]
    covs = [d["conformal"][m]["coverage_mean"] for m in methods]
    a1.bar(range(3), sizes, yerr=ssd, color=["#54A24B", "#E45756", "#F58518"], capsize=3)
    for i, c in enumerate(covs):
        a1.text(i, sizes[i] + 0.05, f"cov {c:.3f}", ha="center", fontsize=8)
    a1.set_xticks(range(3)); a1.set_xticklabels(methods)
    a1.set_ylabel("average set size"); a1.set_title("Set size by nonconformity score")
    fig.tight_layout()
    for p in [THESIS_FIGS / "conformal_sets.png", RESULTS_DIR / "conformal_sets.png"]:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote conformal_sets.png")

    # --- MC-dropout variance correct vs wrong ------------------------------
    mc = d["mc_dropout"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    vals = [mc["var_top_correct"], mc["var_top_wrong"]]
    ax.bar(["correct", "wrong"], vals, color=["#54A24B", "#E45756"])
    ax.set_ylabel("mean predictive variance of top-class prob")
    ax.set_title(f"MC-dropout epistemic variance (T={mc['T']})")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2e}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    for p in [THESIS_FIGS / "mc_dropout_var.png", RESULTS_DIR / "mc_dropout_var.png"]:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote mc_dropout_var.png")


def main():
    THESIS_FIGS.mkdir(parents=True, exist_ok=True)
    fig_5fold_confusion()
    fig_loro_confusion()
    fig_conformal_mc()


if __name__ == "__main__":
    main()
