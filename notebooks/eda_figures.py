"""Regenerate the dataset-audit (EDA) figures the thesis references, from the
cached feature matrix, the weather workbook, and a few raw .mat recordings.

Outputs into untitled folder 8/thesis/figures/ with the exact names the thesis
\figplace macros expect:
  01_files_per_condition.png  01_timeline.png  01_weather_overview.png
  02_raw_waveforms.png  03_psd_groups.png
  04_feature_correlation.png  04_pca.png  04_wind_vs_vibration.png
  04_weather_vibration_corr.png

Each figure is independent; a failure in one is reported and skipped.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wtcm_io

ROOT = wtcm_io.DATA_ROOT
FIGS = ROOT / "untitled folder 8" / "thesis" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
FM = pd.read_parquet(ROOT / "cache" / "feature_matrix.parquet")

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

# map raw condition -> 5-class working label
FIVE = {"Healthy": "Healthy", "Bearing/InnerRace": "InnerRace",
        "Bearing/OutterRace": "OutterRace", "Bearing/RollerElement": "RollerElement",
        "Low": "Mass", "Mid": "Mass", "High": "Mass"}
GROUP_COLORS = {"healthy": "#4C78A8", "bearing": "#E45756",
                "mass": "#54A24B", "aero": "#B279A2", "unknown": "#888888"}


def save(fig, name):
    p = FIGS / name
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def fig_files_per_condition():
    work = FM[FM["condition"].isin(FIVE)].copy()
    work["cls"] = work["condition"].map(FIVE)
    order = ["Healthy", "InnerRace", "OutterRace", "RollerElement", "Mass"]
    counts = work["cls"].value_counts().reindex(order).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(order, counts.values,
                  color=["#4C78A8", "#E45756", "#F58518", "#72B7B2", "#54A24B"])
    ax.set_ylabel("number of recordings")
    ax.set_title("Recordings per condition (5-class working set)")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha="center")
    save(fig, "01_files_per_condition.png")


def fig_timeline():
    df = FM.dropna(subset=["timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["grp"] = df["condition"].map(
        lambda c: wtcm_io.CONDITIONS.get(c, {}).get("group", "unknown"))
    groups = ["healthy", "bearing", "mass", "aero"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, g in enumerate(groups):
        sub = df[df["grp"] == g]
        ax.scatter(sub["timestamp"], [i] * len(sub), s=40,
                   color=GROUP_COLORS[g], label=g, alpha=0.8)
    ax.set_yticks(range(len(groups))); ax.set_yticklabels(groups)
    ax.set_xlabel("measurement date")
    ax.set_title("Measurement-campaign timeline by condition group")
    fig.autofmt_xdate()
    save(fig, "01_timeline.png")


def fig_weather_overview():
    w = wtcm_io.load_weather()
    if w.empty:
        raise RuntimeError("weather workbook empty")
    w = w.dropna(subset=["timestamp"]).copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    specs = [("Temperature", "Temperature", "#E45756"),
             ("Wind Speed", "Wind speed", "#4C78A8"),
             ("Humidity", "Humidity", "#54A24B"),
             ("Pressure", "Pressure", "#B279A2")]
    for ax, (col, title, c) in zip(axs.ravel(), specs):
        if col in w.columns:
            ax.plot(w["timestamp"], w[col], ".", ms=3, color=c)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.suptitle("Weather across the measurement campaign")
    fig.autofmt_xdate()
    save(fig, "01_weather_overview.png")


def _feature_cols():
    drop = {"condition", "label", "group", "filename", "timestamp"}
    return [c for c in FM.columns if c not in drop
            and pd.api.types.is_numeric_dtype(FM[c])]


def fig_feature_correlation():
    cols = _feature_cols()
    corr = FM[cols].corr().values
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(f"Pearson correlation of {len(cols)} per-recording features")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "04_feature_correlation.png")


def fig_pca():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    cols = _feature_cols()
    work = FM.dropna(subset=cols).copy()
    X = StandardScaler().fit_transform(work[cols].values)
    p = PCA(n_components=2).fit(X)
    Z = p.transform(X)
    work["grp"] = work["condition"].map(
        lambda c: wtcm_io.CONDITIONS.get(c, {}).get("group", "unknown"))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for g in ["healthy", "bearing", "mass", "aero"]:
        m = work["grp"] == g
        ax.scatter(Z[m.values, 0], Z[m.values, 1], s=45, alpha=0.8,
                   color=GROUP_COLORS[g], label=g)
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}%)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}%)")
    ax.set_title("PCA of per-recording feature vectors")
    ax.legend()
    save(fig, "04_pca.png")


def _fm_with_weather():
    files = wtcm_io.list_all_files()
    merged = wtcm_io.join_weather(files)
    key = merged[["filename", "Temperature", "Wind Speed", "Humidity", "Pressure"]]
    return FM.merge(key, on="filename", how="left")


def fig_wind_vs_vibration():
    d = _fm_with_weather().dropna(subset=["Wind Speed"])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2))
    a0.scatter(d["Wind Speed"], d["brng_f_x__rms"], s=30, alpha=0.7, color="#4C78A8")
    a0.set_xlabel("wind speed"); a0.set_ylabel("brng_f_x RMS")
    a0.set_title("Wind speed vs front-bearing RMS")
    a1.scatter(d["Wind Speed"], d["brng_f_x__kurtosis"], s=30, alpha=0.7, color="#E45756")
    a1.set_xlabel("wind speed"); a1.set_ylabel("brng_f_x kurtosis")
    a1.set_title("Wind speed vs front-bearing kurtosis")
    for a in (a0, a1):
        a.grid(alpha=0.3)
    save(fig, "04_wind_vs_vibration.png")


def fig_weather_vibration_corr():
    d = _fm_with_weather()
    vib = ["brng_f_x__rms", "brng_f_x__kurtosis", "brng_f_x__crest",
           "brng_f_x__impulse", "brng_f_y__rms", "brng_f_z__rms"]
    wx = ["Temperature", "Wind Speed", "Humidity", "Pressure"]
    sub = d[vib + wx].dropna()
    corr = np.corrcoef(sub[vib].values.T, sub[wx].values.T)[:len(vib), len(vib):]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(wx))); ax.set_xticklabels(wx, rotation=30, ha="right")
    ax.set_yticks(range(len(vib))); ax.set_yticklabels([v.replace("__", " ") for v in vib])
    for i in range(len(vib)):
        for j in range(len(wx)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr[i, j]) > 0.5 else "black", fontsize=8)
    ax.set_title("Vibration features vs weather (Pearson r)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "04_weather_vibration_corr.png")


def _one_file(cond):
    fs = wtcm_io.list_files(cond)
    return fs[0] if fs else None


def fig_raw_waveforms():
    specs = [("Healthy", "Healthy"), ("Bearing/InnerRace", "InnerRace"),
             ("Bearing/OutterRace", "OutterRace"),
             ("Bearing/RollerElement", "RollerElement"), ("Low", "Mass imbalance")]
    fig, axs = plt.subplots(len(specs), 1, figsize=(9, 9), sharex=True)
    for ax, (cond, name) in zip(axs, specs):
        f = _one_file(cond)
        if f is None:
            continue
        rec = wtcm_io.load_recording(f, channels=["brng_f_x"])
        x = rec.channels["brng_f_x"]; fs = rec.fs("brng_f_x")
        n = int(fs * 0.05)  # 50 ms snippet
        t = np.arange(n) / fs * 1000.0
        ax.plot(t, x[:n], lw=0.6, color="#333")
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("time (ms)")
    fig.suptitle("Representative raw brng_f_x waveforms (50 ms)")
    save(fig, "02_raw_waveforms.png")


def fig_psd_groups():
    specs = [("Healthy", "Healthy", "#4C78A8"),
             ("Bearing/InnerRace", "InnerRace", "#E45756"),
             ("Bearing/OutterRace", "OutterRace", "#F58518"),
             ("Bearing/RollerElement", "RollerElement", "#72B7B2"),
             ("Low", "Mass imbalance", "#54A24B")]
    fig, ax = plt.subplots(figsize=(9, 5))
    for cond, name, c in specs:
        f = _one_file(cond)
        if f is None:
            continue
        rec = wtcm_io.load_recording(f, channels=["brng_f_x"])
        x = rec.channels["brng_f_x"]; fs = rec.fs("brng_f_x")
        fr, pxx = welch(x - x.mean(), fs=fs, nperseg=8192)
        ax.semilogy(fr / 1000.0, pxx, lw=0.9, color=c, label=name, alpha=0.85)
    ax.set_xlabel("frequency (kHz)"); ax.set_ylabel("PSD")
    ax.set_xlim(0, 37); ax.set_title("Welch PSD of brng_f_x by condition group")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    save(fig, "03_psd_groups.png")


FIGURES = [fig_files_per_condition, fig_timeline, fig_weather_overview,
           fig_feature_correlation, fig_pca, fig_wind_vs_vibration,
           fig_weather_vibration_corr, fig_raw_waveforms, fig_psd_groups]


def main():
    ok, fail = 0, 0
    for fn in FIGURES:
        try:
            fn()
            ok += 1
        except Exception as e:
            fail += 1
            print(f"[SKIP] {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\ndone: {ok} figures written, {fail} skipped")


if __name__ == "__main__":
    main()
