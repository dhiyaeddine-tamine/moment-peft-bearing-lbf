"""Turn the uncertainty.py dumps into reported conformal / MC-dropout numbers.

Reads results/moment/unc_seed{seed}.npz (produced by uncertainty.py) and
computes, at target coverage 1 - alpha = 0.90:

  * split conformal with three nonconformity scores: LAC, APS, RAPS
    - marginal empirical coverage and average prediction-set size,
  * Mondrian (class-conditional) LAC: per-class coverage and set size,
  * Monte Carlo dropout predictive-variance summary (overall, correct vs
    wrong, per class), and the calibration gap that motivates conformal.

Each seed is conformalized on its OWN calibration set (proper split conformal),
then results are pooled as mean +/- sd across seeds. Writes a JSON summary and
prints a defense-ready table.

USAGE:
    python -m notebooks.moment_finetune.conformal_eval
    python -m notebooks.moment_finetune.conformal_eval --alpha 0.10
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from . import data as datamod

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
CLASS_NAMES = datamod.CLASS_NAMES


# --------------------------------------------------------------------------- #
# conformal quantile
# --------------------------------------------------------------------------- #
def conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1-alpha) quantile of calibration scores."""
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    return float(np.quantile(scores, level, method="higher"))


# --------------------------------------------------------------------------- #
# LAC (least-ambiguous set-valued classifier): score = 1 - p(y)
# --------------------------------------------------------------------------- #
def lac_marginal(cal_probs, cal_y, test_probs, test_y, alpha):
    idx = np.arange(len(cal_y))
    cal_scores = 1.0 - cal_probs[idx, cal_y]
    qhat = conformal_q(cal_scores, alpha)
    sets = test_probs >= (1.0 - qhat)                      # (N,C) bool
    ti = np.arange(len(test_y))
    cover = float(sets[ti, test_y].mean())
    size = float(sets.sum(axis=1).mean())
    return cover, size, qhat, sets


def lac_mondrian(cal_probs, cal_y, test_probs, test_y, alpha):
    """Class-conditional LAC: one threshold per class."""
    C = cal_probs.shape[1]
    qhat = np.zeros(C)
    for c in range(C):
        s = 1.0 - cal_probs[cal_y == c, c]
        qhat[c] = conformal_q(s, alpha)
    sets = test_probs >= (1.0 - qhat)[None, :]             # per-class threshold
    ti = np.arange(len(test_y))
    per_class_cov = []
    for c in range(C):
        m = test_y == c
        per_class_cov.append(float(sets[m, c].mean()) if m.any() else float("nan"))
    marg = float(sets[ti, test_y].mean())
    size = float(sets.sum(axis=1).mean())
    return marg, size, per_class_cov, qhat


# --------------------------------------------------------------------------- #
# APS / RAPS (adaptive prediction sets)
# --------------------------------------------------------------------------- #
def _aps_scores_cal(probs, y, lam=0.0, k_reg=1):
    """Non-randomized APS/RAPS calibration score for the true class."""
    order = np.argsort(-probs, axis=1)                     # desc
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    # rank (0-indexed) of the true class within the sorted order
    ranks = (order == y[:, None]).argmax(axis=1)
    idx = np.arange(len(y))
    score = cum[idx, ranks]
    if lam > 0:
        reg = lam * np.maximum(0, (ranks + 1) - k_reg)     # 1-indexed rank
        score = score + reg
    return score


def _aps_sets(probs, qhat, lam=0.0, k_reg=1):
    """Build APS/RAPS sets for every row; include the class that crosses qhat."""
    N, C = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    if lam > 0:
        reg = lam * np.maximum(0, np.arange(1, C + 1) - k_reg)[None, :]
        cum_reg = cum + reg
    else:
        cum_reg = cum
    # include ranks up to and including the first that reaches qhat
    include = np.zeros((N, C), dtype=bool)
    crossed = cum_reg >= qhat
    first_cross = crossed.argmax(axis=1)
    first_cross = np.where(crossed.any(axis=1), first_cross, C - 1)
    for k in range(C):
        include[:, k] = k <= first_cross
    # scatter back to class-indexed boolean sets
    sets = np.zeros((N, C), dtype=bool)
    np.put_along_axis(sets, order, include, axis=1)
    return sets


def aps_marginal(cal_probs, cal_y, test_probs, test_y, alpha, lam=0.0, k_reg=1):
    cal_scores = _aps_scores_cal(cal_probs, cal_y, lam=lam, k_reg=k_reg)
    qhat = conformal_q(cal_scores, alpha)
    sets = _aps_sets(test_probs, qhat, lam=lam, k_reg=k_reg)
    ti = np.arange(len(test_y))
    cover = float(sets[ti, test_y].mean())
    size = float(sets.sum(axis=1).mean())
    return cover, size, qhat, sets


# --------------------------------------------------------------------------- #
# MC-dropout summary
# --------------------------------------------------------------------------- #
def mc_summary(z):
    y = z["test_y"]
    mc_mean = z["mc_mean"]
    var_top = z["mc_var_top"]
    entropy = z["mc_entropy"]
    pred = mc_mean.argmax(1)
    correct = pred == y
    C = mc_mean.shape[1]
    per_class_var = [float(var_top[y == c].mean()) if (y == c).any() else float("nan")
                     for c in range(C)]
    return {
        "mean_var_top": float(var_top.mean()),
        "var_top_correct": float(var_top[correct].mean()),
        "var_top_wrong": float(var_top[~correct].mean()) if (~correct).any() else float("nan"),
        "mean_entropy": float(entropy.mean()),
        "entropy_correct": float(entropy[correct].mean()),
        "entropy_wrong": float(entropy[~correct].mean()) if (~correct).any() else float("nan"),
        "per_class_var_top": per_class_var,
        "mc_top1_acc": float(correct.mean()),
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--raps_lam", type=float, default=0.01)
    ap.add_argument("--raps_kreg", type=int, default=1)
    args = ap.parse_args()
    alpha = args.alpha
    target = 1 - alpha

    files = sorted(glob.glob(str(RESULTS_DIR / "unc_seed*.npz")))
    if not files:
        raise SystemExit("no unc_seed*.npz files; run uncertainty.py first")
    print(f"pooling {len(files)} seeds, target coverage {target:.2f} (alpha={alpha})\n")

    agg = {k: [] for k in ["lac_cov", "lac_size", "aps_cov", "aps_size",
                           "raps_cov", "raps_size", "mond_marg", "mond_size"]}
    mond_percls = []
    mc_rows = []
    C = len(CLASS_NAMES)

    for f in files:
        z = np.load(f, allow_pickle=True)
        cp, cy, tp, ty = z["cal_probs"], z["cal_y"], z["test_probs"], z["test_y"]

        lac_cov, lac_size, _, _ = lac_marginal(cp, cy, tp, ty, alpha)
        aps_cov, aps_size, _, _ = aps_marginal(cp, cy, tp, ty, alpha)
        raps_cov, raps_size, _, _ = aps_marginal(cp, cy, tp, ty, alpha,
                                                 lam=args.raps_lam, k_reg=args.raps_kreg)
        mond_marg, mond_size, mond_cov, _ = lac_mondrian(cp, cy, tp, ty, alpha)

        agg["lac_cov"].append(lac_cov);   agg["lac_size"].append(lac_size)
        agg["aps_cov"].append(aps_cov);   agg["aps_size"].append(aps_size)
        agg["raps_cov"].append(raps_cov); agg["raps_size"].append(raps_size)
        agg["mond_marg"].append(mond_marg); agg["mond_size"].append(mond_size)
        mond_percls.append(mond_cov)
        mc_rows.append(mc_summary(z))

    def ms(key):
        a = np.array(agg[key], dtype=float)
        return float(a.mean()), float(a.std())

    mond_percls = np.array(mond_percls)          # (seeds, C)
    mc_var_top = float(np.mean([m["mean_var_top"] for m in mc_rows]))
    mc_var_correct = float(np.mean([m["var_top_correct"] for m in mc_rows]))
    mc_var_wrong = float(np.nanmean([m["var_top_wrong"] for m in mc_rows]))
    mc_ent = float(np.mean([m["mean_entropy"] for m in mc_rows]))
    mc_acc = float(np.mean([m["mc_top1_acc"] for m in mc_rows]))
    per_class_var = np.nanmean([m["per_class_var_top"] for m in mc_rows], axis=0)

    out = {
        "target_coverage": target, "alpha": alpha, "n_seeds": len(files),
        "conformal": {
            "LAC":  {"coverage_mean": ms("lac_cov")[0],  "coverage_sd": ms("lac_cov")[1],
                     "set_size_mean": ms("lac_size")[0], "set_size_sd": ms("lac_size")[1]},
            "APS":  {"coverage_mean": ms("aps_cov")[0],  "coverage_sd": ms("aps_cov")[1],
                     "set_size_mean": ms("aps_size")[0], "set_size_sd": ms("aps_size")[1]},
            "RAPS": {"coverage_mean": ms("raps_cov")[0], "coverage_sd": ms("raps_cov")[1],
                     "set_size_mean": ms("raps_size")[0],"set_size_sd": ms("raps_size")[1],
                     "lambda": args.raps_lam, "k_reg": args.raps_kreg},
        },
        "mondrian_LAC": {
            "marginal_coverage_mean": ms("mond_marg")[0],
            "set_size_mean": ms("mond_size")[0],
            "per_class_coverage_mean": {CLASS_NAMES[c]: float(np.nanmean(mond_percls[:, c]))
                                        for c in range(C)},
            "per_class_coverage_sd": {CLASS_NAMES[c]: float(np.nanstd(mond_percls[:, c]))
                                      for c in range(C)},
        },
        "mc_dropout": {
            "T": int(np.load(files[0], allow_pickle=True)["T"]),
            "mean_predictive_var_top": mc_var_top,
            "var_top_correct": mc_var_correct,
            "var_top_wrong": mc_var_wrong,
            "mean_predictive_entropy": mc_ent,
            "mc_top1_accuracy": mc_acc,
            "per_class_var_top": {CLASS_NAMES[c]: float(per_class_var[c]) for c in range(C)},
            "note": ("raw top-1 accuracy (%.3f) is far below the 0.90 conformal target, "
                     "which is why MC-dropout is used inside the conformal layer, not "
                     "instead of it." % mc_acc),
        },
    }
    with open(RESULTS_DIR / "conformal_summary.json", "w") as fh:
        json.dump(out, fh, indent=2)

    # ---- pretty print --------------------------------------------------- #
    print("=== SPLIT CONFORMAL (marginal, mean +/- sd over seeds) ===")
    print(f"  target coverage = {target:.2f}")
    for name in ["LAC", "APS", "RAPS"]:
        c = out["conformal"][name]
        print(f"  {name:5} coverage {c['coverage_mean']:.4f} +/- {c['coverage_sd']:.4f}   "
              f"set size {c['set_size_mean']:.3f} +/- {c['set_size_sd']:.3f}")
    print("\n=== MONDRIAN (class-conditional LAC) per-class coverage ===")
    for c in range(C):
        mc_ = out["mondrian_LAC"]["per_class_coverage_mean"][CLASS_NAMES[c]]
        sd_ = out["mondrian_LAC"]["per_class_coverage_sd"][CLASS_NAMES[c]]
        print(f"  {CLASS_NAMES[c]:<14} {mc_:.4f} +/- {sd_:.4f}")
    print(f"  marginal {out['mondrian_LAC']['marginal_coverage_mean']:.4f}   "
          f"avg set size {out['mondrian_LAC']['set_size_mean']:.3f}")
    print("\n=== MC-DROPOUT (T={}) predictive variance of top-class prob ===".format(
        out["mc_dropout"]["T"]))
    print(f"  overall            {mc_var_top:.2e}")
    print(f"  correct windows    {mc_var_correct:.2e}")
    print(f"  wrong windows      {mc_var_wrong:.2e}   (higher => flags errors)")
    print(f"  mean entropy       {mc_ent:.4f}")
    print(f"  raw MC top-1 acc   {mc_acc:.4f}  (<< 0.90 target => conformal needed)")
    print(f"\nwrote {RESULTS_DIR/'conformal_summary.json'}")


if __name__ == "__main__":
    main()
