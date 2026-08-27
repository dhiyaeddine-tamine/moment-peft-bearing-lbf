"""4-class leave-one-recording-out (LORO-4): the Almeida-matched protocol.

WHY THIS, NOT "LOBO":
On the Fraunhofer LBF dataset each bearing fault class is a SINGLE physical
bearing specimen recorded repeatedly on one day (InnerRace: 12 recordings on
2023-12-11; OutterRace: 4 on 2023-12-20; RollerElement: 12 on 2023-12-19).
There is no population of distinct bearing specimens, so a true
leave-one-bearing-out (hold out a specimen, test on another specimen of the
same fault) is NOT definable here. Almeida 2026's "leave-one-bearing-out
across 46 bearings" is in fact leave-one-RECORDING-out over the 46 recordings
of the four classes Healthy / InnerRace / OutterRace / RollerElement (Mass
imbalance excluded): 18 + 12 + 4 + 12 = 46. This script reproduces exactly that
protocol so the headline number is apples-to-apples against Almeida's 83.2%.

AGGREGATION:
Each held-out recording is a single class, so per-fold macro-F1 is degenerate.
The honest figure is the POOLED metric: sum the 46 per-fold confusion matrices
into one 4x4, then compute overall accuracy and macro-F1 from that pooled
matrix. That overall accuracy is the number comparable to Almeida.

USAGE:
    python -m notebooks.moment_finetune.run_loro4                 # full, rmsnorm
    python -m notebooks.moment_finetune.run_loro4 --folds 2       # smoke / timing
    python -m notebooks.moment_finetune.run_loro4 --mode linear   # other PEFT mode
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data as datamod
from . import model as modelmod
from . import train as trainmod

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

KEEP_LABELS = [0, 1, 2, 3]  # drop Mass imbalance (label 4) to match Almeida's 4 classes
CLASS_NAMES_4 = ["Healthy", "InnerRace", "OutterRace", "RollerElement"]

# Same matched-LR table the 5-fold sweep used (run.py:_lr_for).
LR_FOR = {"linear": 1e-3, "rmsnorm": 1e-3, "lora8": 3e-4, "last2": 1e-4}


def subset_4class(ds: datamod.WindowedDataset) -> datamod.WindowedDataset:
    """Keep only the four Almeida classes; labels 0..3 stay contiguous."""
    m = np.isin(ds.y, KEEP_LABELS)
    return datamod.WindowedDataset(
        X=ds.X[m], y=ds.y[m],
        recording_id=ds.recording_id[m],
        date=ds.date[m],
        recordings=ds.recordings,
    )


def pooled_metrics(cm: np.ndarray) -> dict:
    """Overall accuracy and macro-F1 computed from a pooled confusion matrix."""
    cm = cm.astype(np.float64)
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total else float("nan")
    per_class_f1, per_class_prec, per_class_rec = [], [], []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class_prec.append(float(prec))
        per_class_rec.append(float(rec))
        per_class_f1.append(float(f1))
    return {
        "overall_acc": acc,
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_f1": per_class_f1,
        "per_class_prec": per_class_prec,
        "per_class_rec": per_class_rec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="rmsnorm")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--folds", type=int, default=None,
                    help="cap number of folds (for smoke / timing)")
    args = ap.parse_args()

    n_classes = len(CLASS_NAMES_4)
    ds = subset_4class(datamod.load_windows())
    rids = np.unique(ds.recording_id)
    print(f"\nLORO-4 ({args.mode}): X={ds.X.shape}  recordings={len(rids)}  "
          f"classes={dict(zip(CLASS_NAMES_4, np.bincount(ds.y, minlength=n_classes).tolist()))}",
          flush=True)

    folds = list(datamod.split_loro(ds))
    n_folds = len(folds) if args.folds is None else min(args.folds, len(folds))
    print(f"running {n_folds} folds (one per held-out recording)\n", flush=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = f"loro4_{args.mode}"
    out_jsonl = RESULTS_DIR / f"metrics_{tag}_{stamp}.jsonl"
    out_summary = RESULTS_DIR / f"summary_{tag}_{stamp}.json"

    def write_summary(cm, n_done, done):
        pm = pooled_metrics(cm)
        summary = {
            "protocol": "leave-one-recording-out, 4-class (Almeida-matched)",
            "mode": args.mode, "epochs": args.epochs,
            "n_folds_done": n_done, "n_folds_total": n_folds,
            "complete": done,
            "class_names": CLASS_NAMES_4,
            "pooled_confusion": cm.tolist(),
            **pm,
            "almeida_lobo": 0.832,
            "wall_time_s": time.time() - t0,
        }
        with open(out_summary, "w") as fh:
            json.dump(summary, fh, indent=2)
        return pm

    global_cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    results: list[dict] = []
    t0 = time.time()
    # Append-per-fold so a sleep/crash mid-run keeps all completed folds.
    jsonl_fh = open(out_jsonl, "w")

    for i, (rid, tr_idx, te_idx) in enumerate(folds):
        if args.folds is not None and i >= args.folds:
            break
        model, info = modelmod.build_moment(args.mode, num_classes=n_classes)
        fm = trainmod.train_fold(
            model,
            ds.X[tr_idx], ds.y[tr_idx], ds.X[te_idx], ds.y[te_idx],
            mode=args.mode, fold=f"loro4-{rid}", trainable=info.trainable,
            num_classes=n_classes, epochs=args.epochs, batch=args.batch,
            lr=LR_FOR[args.mode], device=args.device, verbose=False,
        )
        cm = np.array(fm.confusion, dtype=np.int64)
        global_cm += cm
        d = asdict(fm)
        d["split"] = "loro4"
        d["held_class"] = CLASS_NAMES_4[int(ds.y[te_idx][0])]
        results.append(d)
        jsonl_fh.write(json.dumps(d, default=str) + "\n")
        jsonl_fh.flush()
        write_summary(global_cm, i + 1, done=False)  # checkpoint each fold

        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (n_folds - i - 1)
        print(f"[{i+1:>2}/{n_folds}] rid={rid:<3} held={d['held_class']:<13} "
              f"n_test={len(te_idx):>4} fold_acc={fm.acc:.3f}  "
              f"running_overall_acc={np.trace(global_cm)/global_cm.sum():.4f}  "
              f"[{elapsed:.0f}s elapsed, ETA {eta:.0f}s]", flush=True)

        del model
        if args.device == "mps":
            torch.mps.empty_cache()

    jsonl_fh.close()
    pm = write_summary(global_cm, len(results), done=True)

    print(f"\n=== LORO-4 pooled result ({args.mode}, {len(results)} folds) ===")
    print(f"overall accuracy : {pm['overall_acc']*100:.2f}%")
    print(f"macro F1         : {pm['macro_f1']:.4f}")
    for c, f1, rec in zip(CLASS_NAMES_4, pm["per_class_f1"], pm["per_class_rec"]):
        print(f"  {c:<14} F1={f1:.3f}  recall={rec:.3f}")
    print(f"Almeida 2026 LOBO: 83.20%   (delta {pm['overall_acc']*100-83.2:+.2f} pp)")
    print("\npooled confusion (rows=true, cols=pred):")
    print("            " + "  ".join(f"{c[:8]:>8}" for c in CLASS_NAMES_4))
    for i, c in enumerate(CLASS_NAMES_4):
        print(f"  {c:<10}" + "  ".join(f"{global_cm[i,j]:>8d}" for j in range(n_classes)))
    print(f"\nwrote {out_jsonl}\n      {out_summary}")


if __name__ == "__main__":
    main()
