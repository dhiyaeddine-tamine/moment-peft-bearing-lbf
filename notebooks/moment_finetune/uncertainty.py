"""Uncertainty-quantification runs for the MOMENT-PEFT bearing classifier.

Produces the raw material for two deferred thesis results:
  * split conformal prediction (LAC / APS / RAPS, marginal + Mondrian)
  * Monte Carlo dropout epistemic variance.

Protocol (matches thesis Chapter 3, sec:conformal / sec:uq):
  Recording-grouped, stratified 3-way split of the 82 source recordings into
  train / calibration / test (approx 50 / 25 / 25). Calibration and test
  recordings are DISJOINT from each other and from train, so exchangeability
  is preserved at the asset level (no window-level leakage). We repeat over
  several seeds and pool per-seed conformal results downstream.

For each seed we train the winning `rmsnorm` PEFT mode (10 epochs, identical
recipe to the 5-fold sweep) and dump, for both the calibration and test
recordings:
  * deterministic softmax probabilities (dropout off),
  * true labels and recording ids,
and for the test recordings additionally the Monte Carlo dropout statistics
(T stochastic passes, dropout left active): per-window mean softmax,
predicted-class variance, mean per-class variance, and predictive entropy.

Everything lands in results/moment/unc_seed{seed}.npz; conformal_eval.py turns
those arrays into the reported coverage / set-size / variance numbers.

USAGE:
    python -m notebooks.moment_finetune.uncertainty                  # 5 seeds
    python -m notebooks.moment_finetune.uncertainty --seeds 0        # smoke
    python -m notebooks.moment_finetune.uncertainty --T 30 --seeds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import data as datamod
from . import model as modelmod
from . import train as trainmod

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = datamod.CLASS_NAMES  # 5-class: Healthy, InnerRace, OutterRace, RollerElement, Mass
N_CLASSES = len(CLASS_NAMES)
LR_RMSNORM = 1e-3


def split_train_cal_test(ds: datamod.WindowedDataset, seed: int,
                         frac_train: float = 0.5, frac_cal: float = 0.25):
    """Recording-grouped, class-stratified 3-way split.

    Returns (train_idx, cal_idx, test_idx) window-level index arrays. Each
    class contributes recordings to all three splits (>=1 to cal and test),
    so Mondrian per-class calibration is always defined.
    """
    rec_df = (pd_df := __import__("pandas").DataFrame(
        {"rid": ds.recording_id, "y": ds.y}).drop_duplicates("rid"))
    rng = np.random.RandomState(seed)
    train_rids, cal_rids, test_rids = [], [], []
    for c in range(N_CLASSES):
        rids = rec_df.loc[rec_df["y"] == c, "rid"].to_numpy()
        rng.shuffle(rids)
        n = len(rids)
        n_tr = max(1, int(round(n * frac_train)))
        n_ca = max(1, int(round(n * frac_cal)))
        # guarantee at least one test recording
        if n_tr + n_ca >= n:
            n_ca = max(1, min(n_ca, n - n_tr - 1))
            n_tr = min(n_tr, n - n_ca - 1)
        train_rids += rids[:n_tr].tolist()
        cal_rids += rids[n_tr:n_tr + n_ca].tolist()
        test_rids += rids[n_tr + n_ca:].tolist()
    tr = np.where(np.isin(ds.recording_id, train_rids))[0]
    ca = np.where(np.isin(ds.recording_id, cal_rids))[0]
    te = np.where(np.isin(ds.recording_id, test_rids))[0]
    return tr, ca, te, (len(train_rids), len(cal_rids), len(test_rids))


@torch.no_grad()
def predict_softmax(model, X, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1).float().to(device)
        mask = torch.ones(xb.shape[0], xb.shape[-1], device=device)
        logits = model(x_enc=xb, input_mask=mask).logits
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def _enable_mc_dropout(model):
    """Put ONLY dropout modules into train mode; everything else stays eval."""
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
            n += 1
    return n


@torch.no_grad()
def mc_dropout(model, X, device, T=30, batch=256):
    """T stochastic forward passes with dropout active.

    Returns mean softmax (N,C), variance of the eventual predicted-class prob
    across passes (N,), mean per-class variance (N,), and predictive entropy of
    the mean distribution (N,).
    """
    n_drop = _enable_mc_dropout(model)
    N = len(X)
    stack = np.zeros((T, N, N_CLASSES), dtype=np.float32)
    for t in range(T):
        out = []
        for i in range(0, N, batch):
            xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1).float().to(device)
            mask = torch.ones(xb.shape[0], xb.shape[-1], device=device)
            logits = model(x_enc=xb, input_mask=mask).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        stack[t] = np.concatenate(out)
    mean = stack.mean(axis=0)                       # (N,C)
    var_per_class = stack.var(axis=0)               # (N,C)
    pred = mean.argmax(axis=1)                       # predicted class from mean
    var_topclass = var_per_class[np.arange(N), pred]  # (N,)
    var_mean = var_per_class.mean(axis=1)           # (N,)
    eps = 1e-12
    entropy = -(mean * np.log(mean + eps)).sum(axis=1)  # (N,)
    model.eval()
    return mean, var_topclass, var_mean, entropy, n_drop


def run_seed(ds, seed, epochs, batch, device, T):
    tr, ca, te, (n_tr_r, n_ca_r, n_te_r) = split_train_cal_test(ds, seed)
    print(f"\n[seed {seed}] recordings train/cal/test = {n_tr_r}/{n_ca_r}/{n_te_r}  "
          f"windows = {len(tr)}/{len(ca)}/{len(te)}", flush=True)

    model, info = modelmod.build_moment("rmsnorm", num_classes=N_CLASSES)
    t0 = time.time()
    # Train on train recordings; use cal windows only as a passive monitor
    # (no early stopping / no selection => cal stays valid for conformal).
    fm = trainmod.train_fold(
        model, ds.X[tr], ds.y[tr], ds.X[ca], ds.y[ca],
        mode="rmsnorm", fold=f"unc-{seed}", trainable=info.trainable,
        num_classes=N_CLASSES, epochs=epochs, batch=batch,
        lr=LR_RMSNORM, device=device, verbose=False,
    )
    train_s = time.time() - t0

    cal_probs = predict_softmax(model, ds.X[ca], device)
    test_probs = predict_softmax(model, ds.X[te], device)
    mc_mean, mc_var_top, mc_var_mean, mc_entropy, n_drop = mc_dropout(
        model, ds.X[te], device, T=T)

    test_acc = float((test_probs.argmax(1) == ds.y[te]).mean())
    print(f"[seed {seed}] trained {train_s:.0f}s  test_acc={test_acc:.4f}  "
          f"dropout_modules={n_drop}  T={T}", flush=True)

    out = RESULTS_DIR / f"unc_seed{seed}.npz"
    np.savez_compressed(
        out,
        cal_probs=cal_probs, cal_y=ds.y[ca], cal_rid=ds.recording_id[ca],
        test_probs=test_probs, test_y=ds.y[te], test_rid=ds.recording_id[te],
        mc_mean=mc_mean, mc_var_top=mc_var_top, mc_var_mean=mc_var_mean,
        mc_entropy=mc_entropy,
        class_names=np.array(CLASS_NAMES), T=T, seed=seed,
        test_acc=test_acc, train_s=train_s,
    )
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"seed": seed, "test_acc": test_acc, "train_s": train_s,
            "n_test": int(len(te)), "n_cal": int(len(ca)), "file": str(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--T", type=int, default=30, help="MC-dropout forward passes")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    ds = datamod.load_windows(verbose=False)
    print(f"data X={ds.X.shape}  classes="
          f"{dict(zip(CLASS_NAMES, np.bincount(ds.y, minlength=N_CLASSES).tolist()))}",
          flush=True)

    summary = []
    t0 = time.time()
    for s in seeds:
        summary.append(run_seed(ds, s, args.epochs, args.batch, args.device, args.T))

    with open(RESULTS_DIR / "unc_run_summary.json", "w") as fh:
        json.dump({"seeds": summary, "wall_s": time.time() - t0,
                   "epochs": args.epochs, "T": args.T}, fh, indent=2)
    print(f"\ndone {len(seeds)} seeds in {time.time()-t0:.0f}s -> "
          f"{RESULTS_DIR/'unc_run_summary.json'}")


if __name__ == "__main__":
    main()
