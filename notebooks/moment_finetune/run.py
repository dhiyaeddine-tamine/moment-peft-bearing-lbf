"""Orchestrate the 4×{5-fold, LODO} MOMENT PEFT comparison.

Usage:
    # Smoke run: 1 fold of 5-fold, 2 epochs, all modes (sanity check).
    python -m notebooks.moment_finetune.run --smoke

    # Full 5-fold experiment.
    python -m notebooks.moment_finetune.run --splits kfold

    # Full LODO experiment (one fold per recording date).
    python -m notebooks.moment_finetune.run --splits lodo

    # Both.
    python -m notebooks.moment_finetune.run --splits kfold,lodo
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


def _lr_for(mode: str) -> float:
    # Heavier modes (more weights) like LoRA / unfrozen blocks need smaller lr;
    # head-only / norm-only can use the bigger lr.
    return {
        "linear":  1e-3,
        "rmsnorm": 1e-3,
        "lora8":   3e-4,
        "last2":   1e-4,
    }[mode]


def run_one(ds: datamod.WindowedDataset, mode: str, fold_name: str,
            train_idx: np.ndarray, test_idx: np.ndarray,
            epochs: int, batch: int, device: str) -> trainmod.FoldMetrics:
    model, info = modelmod.build_moment(mode, num_classes=len(datamod.CLASS_NAMES))
    print(f"\n[{mode}] fold={fold_name}  trainable={info.trainable:,} "
          f"({100*info.trainable/info.total:.3f}%)  "
          f"n_train={len(train_idx)} n_test={len(test_idx)}", flush=True)
    fm = trainmod.train_fold(
        model,
        ds.X[train_idx], ds.y[train_idx],
        ds.X[test_idx], ds.y[test_idx],
        mode=mode, fold=fold_name, trainable=info.trainable,
        num_classes=len(datamod.CLASS_NAMES),
        epochs=epochs, batch=batch,
        lr=_lr_for(mode), device=device,
    )
    # free MPS memory before next mode
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="kfold", help="comma-list of kfold,lodo")
    ap.add_argument("--modes", default=",".join(modelmod.MODES))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--smoke", action="store_true",
                    help="run 1 fold of kfold with 2 epochs across all modes (sanity)")
    ap.add_argument("--folds", type=int, default=None,
                    help="cap number of kfold/loro folds (e.g. 1 for single-fold sweep)")
    ap.add_argument("--channel", default=datamod.DEFAULT_CHANNEL)
    args = ap.parse_args()

    if args.smoke:
        args.splits = "kfold"
        args.epochs = 2
        args.folds = 1

    ds = datamod.load_windows(channel=args.channel)
    print(f"\ndata: X={ds.X.shape} y={ds.y.shape}  "
          f"classes={dict(zip(datamod.CLASS_NAMES, np.bincount(ds.y, minlength=5).tolist()))}",
          flush=True)

    splits_to_run = [s.strip() for s in args.splits.split(",") if s.strip()]
    modes_to_run  = [m.strip() for m in args.modes.split(",") if m.strip()]

    results: list[dict] = []
    overall_t0 = time.time()

    if "kfold" in splits_to_run:
        for fold_i, (tr_idx, te_idx) in enumerate(datamod.split_5fold(ds)):
            if args.folds is not None and fold_i >= args.folds:
                break
            for mode in modes_to_run:
                fm = run_one(ds, mode, f"kfold-{fold_i}", tr_idx, te_idx,
                             args.epochs, args.batch, args.device)
                d = asdict(fm); d["split"] = "kfold"; d["channel"] = args.channel
                results.append(d)

    if "lodo" in splits_to_run:
        for date, tr_idx, te_idx in datamod.split_lodo(ds):
            for mode in modes_to_run:
                fm = run_one(ds, mode, f"lodo-{date}", tr_idx, te_idx,
                             args.epochs, args.batch, args.device)
                d = asdict(fm); d["split"] = "lodo"; d["channel"] = args.channel
                results.append(d)

    if "loro" in splits_to_run:
        for fold_i, (rid, tr_idx, te_idx) in enumerate(datamod.split_loro(ds)):
            if args.folds is not None and fold_i >= args.folds:
                break
            for mode in modes_to_run:
                fm = run_one(ds, mode, f"loro-{rid}", tr_idx, te_idx,
                             args.epochs, args.batch, args.device)
                d = asdict(fm); d["split"] = "loro"; d["channel"] = args.channel
                results.append(d)

    df = pd.DataFrame(results)
    tag = "smoke" if args.smoke else "_".join(splits_to_run)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_pq = RESULTS_DIR / f"metrics_{tag}_{stamp}.parquet"
    out_jsonl = RESULTS_DIR / f"metrics_{tag}_{stamp}.jsonl"
    df.to_parquet(out_pq, index=False)
    with open(out_jsonl, "w") as fh:
        for r in results:
            fh.write(json.dumps(r, default=str) + "\n")

    # Pretty summary
    print(f"\n=== summary ({tag}) ===  total wall time {time.time()-overall_t0:.1f}s")
    if not df.empty:
        agg = (df.groupby(["split", "mode"], as_index=False)
                 .agg(macro_f1=("macro_f1", "mean"),
                      macro_f1_std=("macro_f1", "std"),
                      acc=("acc", "mean"),
                      trainable=("trainable", "first"),
                      train_s=("train_time_s", "mean")))
        print(agg.to_string(index=False))
    print(f"\nwrote {out_pq}\n     {out_jsonl}")


if __name__ == "__main__":
    main()
