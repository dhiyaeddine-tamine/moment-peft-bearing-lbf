"""Windowed dataset for MOMENT fine-tuning on the Fraunhofer LBF data.

Builds (and caches) length-512 windows from a single bearing channel, with the
5-class label set used in the presentation: Healthy, InnerRace, OutterRace,
RollerElement, Mass. Returns numpy arrays plus per-window metadata
(recording_id, date) so splits can group by recording.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedGroupKFold

# Make notebooks/wtcm_io.py importable.
_NB_DIR = Path(__file__).resolve().parent.parent
if str(_NB_DIR) not in sys.path:
    sys.path.insert(0, str(_NB_DIR))
import wtcm_io  # noqa: E402

# Folder name -> integer class label.
LABEL_MAP = {
    "Healthy": 0,
    "Bearing/InnerRace": 1,
    "Bearing/OutterRace": 2,
    "Bearing/RollerElement": 3,
    "Low": 4,
    "Mid": 4,
    "High": 4,
}
CLASS_NAMES = ["Healthy", "InnerRace", "OutterRace", "RollerElement", "Mass"]

DEFAULT_CHANNEL = "brng_f_x"
WIN_SECONDS = 1.0
OVERLAP = 0.5
TARGET_LEN = 512

CACHE_DIR = wtcm_io.DATA_ROOT / "cache"


@dataclass
class WindowedDataset:
    X: np.ndarray          # (N, 512) float32
    y: np.ndarray          # (N,) int64
    recording_id: np.ndarray  # (N,) int64 — index into recordings dataframe
    date: np.ndarray       # (N,) — date as numpy datetime64[D]
    recordings: pd.DataFrame  # one row per source recording

    def __len__(self) -> int:
        return len(self.y)


def _resample_batch(W: np.ndarray, target_len: int) -> np.ndarray:
    """Polyphase resample a batch of 1-D windows along axis=1.

    W: (n_win, n_in) float. Returns (n_win, target_len) float32.
    """
    from math import gcd
    n_in = W.shape[1]
    g = gcd(target_len, n_in)
    up = target_len // g
    down = n_in // g
    out = resample_poly(W, up=up, down=down, axis=1)
    if out.shape[1] > target_len:
        out = out[:, :target_len]
    elif out.shape[1] < target_len:
        pad = target_len - out.shape[1]
        out = np.pad(out, ((0, 0), (0, pad)))
    return out.astype(np.float32)


def _zscore_batch(W: np.ndarray) -> np.ndarray:
    """Per-row z-score; zero-variance rows are just centered."""
    mu = W.mean(axis=1, keepdims=True)
    sd = W.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return ((W - mu) / sd).astype(np.float32)


def _build_windows(channel: str = DEFAULT_CHANNEL,
                   win_s: float = WIN_SECONDS,
                   overlap: float = OVERLAP,
                   target_len: int = TARGET_LEN,
                   verbose: bool = True) -> WindowedDataset:
    files = wtcm_io.list_all_files()
    files = files[files["condition"].isin(LABEL_MAP)].reset_index(drop=True)

    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    rid_chunks: list[np.ndarray] = []
    date_chunks: list[np.ndarray] = []

    for rid, row in files.iterrows():
        label = LABEL_MAP[row["condition"]]
        rec = wtcm_io.load_recording(row["path"], channels=[channel])
        x = rec.channels[channel]
        fs = rec.fs(channel)
        win_n = int(round(fs * win_s))
        step = int(round(win_n * (1.0 - overlap)))
        n = (len(x) - win_n) // step + 1
        if n <= 0:
            continue
        wins = np.lib.stride_tricks.sliding_window_view(x, win_n)[::step][:n]
        # The view is non-contiguous; materialize before batch ops.
        wins = np.ascontiguousarray(wins, dtype=np.float64)
        out = _zscore_batch(_resample_batch(wins, target_len))

        X_chunks.append(out)
        y_chunks.append(np.full(n, label, dtype=np.int64))
        rid_chunks.append(np.full(n, rid, dtype=np.int64))
        d = np.datetime64(row["timestamp"].date()) if pd.notna(row["timestamp"]) else np.datetime64("NaT")
        date_chunks.append(np.full(n, d, dtype="datetime64[D]"))

        if verbose:
            print(f"  [{rid+1:>3}/{len(files)}] {row['filename'][:60]:<60} "
                  f"cls={label} n_win={n}", flush=True)

    return WindowedDataset(
        X=np.concatenate(X_chunks),
        y=np.concatenate(y_chunks),
        recording_id=np.concatenate(rid_chunks),
        date=np.concatenate(date_chunks),
        recordings=files,
    )


def load_windows(channel: str = DEFAULT_CHANNEL,
                 force_rebuild: bool = False,
                 verbose: bool = True) -> WindowedDataset:
    cache = CACHE_DIR / f"moment_windows_{channel}.npz"
    if cache.exists() and not force_rebuild:
        if verbose:
            print(f"loading cached windows from {cache}")
        with np.load(cache, allow_pickle=True) as z:
            ds = WindowedDataset(
                X=z["X"], y=z["y"],
                recording_id=z["recording_id"],
                date=z["date"].astype("datetime64[D]"),
                recordings=pd.DataFrame(z["recordings"].tolist()),
            )
        return ds

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"building windows from raw .mat recordings (channel={channel})")
    ds = _build_windows(channel=channel, verbose=verbose)
    np.savez_compressed(
        cache,
        X=ds.X, y=ds.y,
        recording_id=ds.recording_id,
        date=ds.date.astype(str),  # round-trip safely
        recordings=ds.recordings.to_dict(orient="records"),
    )
    if verbose:
        print(f"cached -> {cache}  ({cache.stat().st_size/1e6:.1f} MB)")
    return ds


# ---------- splits ---------------------------------------------------------

def split_5fold(ds: WindowedDataset, n_splits: int = 5, seed: int = 42):
    """Stratified 5-fold grouped by recording_id.

    Yields (train_idx, test_idx) pairs of window-level indices.
    """
    # Stratification key is per-recording, not per-window.
    rec_df = (pd.DataFrame({"rid": ds.recording_id, "y": ds.y})
              .drop_duplicates("rid").sort_values("rid"))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_train_rec, fold_test_rec in splitter.split(rec_df["rid"], rec_df["y"], groups=rec_df["rid"]):
        train_rids = set(rec_df["rid"].iloc[fold_train_rec])
        test_rids = set(rec_df["rid"].iloc[fold_test_rec])
        train_idx = np.where(np.isin(ds.recording_id, list(train_rids)))[0]
        test_idx = np.where(np.isin(ds.recording_id, list(test_rids)))[0]
        yield train_idx, test_idx


def split_lodo(ds: WindowedDataset):
    """Leave-one-day-out grouped by date.

    NOTE: On Fraunhofer LBF the 6 dates are perfectly class-segregated
    (one fault class per date), so LODO degenerates to leave-one-class-out.
    Kept for diagnostic / completeness purposes only.

    Yields (date, train_idx, test_idx).
    """
    unique_dates = np.unique(ds.date)
    unique_dates = unique_dates[~np.isnat(unique_dates)]
    for d in unique_dates:
        test_idx = np.where(ds.date == d)[0]
        train_idx = np.where(ds.date != d)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield d, train_idx, test_idx


def split_loro(ds: WindowedDataset):
    """Leave-one-recording-out. One fold per recording.

    Each fold holds out all windows from one recording; the model still sees
    every class during training (provided the held-out recording's class has
    >= 2 source recordings — true for all classes here except OutterRace,
    where holding out 1 of 4 leaves 3 OutterRace recordings to train on).

    Yields (rid, train_idx, test_idx).
    """
    unique_rids = np.unique(ds.recording_id)
    for rid in unique_rids:
        test_idx = np.where(ds.recording_id == rid)[0]
        train_idx = np.where(ds.recording_id != rid)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield int(rid), train_idx, test_idx


if __name__ == "__main__":
    ds = load_windows()
    print(f"\nWindowed dataset: X={ds.X.shape} y={ds.y.shape}")
    print("class counts:")
    for c, n in zip(CLASS_NAMES, np.bincount(ds.y, minlength=len(CLASS_NAMES))):
        print(f"  {c:<14} {n:>6}")
    print(f"recordings: {len(ds.recordings)}")
    print(f"unique dates: {len(np.unique(ds.date[~np.isnat(ds.date)]))}")
