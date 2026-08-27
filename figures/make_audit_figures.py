"""Regenerate the dataset-audit figures of the paper (Figs. 3-8, 14-15) as vector
PDFs from the Fraunhofer LBF recordings, the cached per-recording feature matrix
(cache/feature_matrix.parquet) and the weather workbook.

Usage:  python make_audit_figures.py [--root <dataset/repository root>] [--out <dir>]
The root must contain notebooks/wtcm_io.py, cache/feature_matrix.parquet, Weather.xlsx
and the condition folders (Healthy/, Bearing/..., Low/, Mid/, High/, *_Degrees/).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"W:\Wind turbine condition monitoring dataset of Fraunhofer LBF")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
args = ap.parse_args()
ROOT = Path(args.root)
OUT = Path(args.out)
sys.path.insert(0, str(ROOT / "notebooks"))
import wtcm_io  # noqa: E402

FM = pd.read_parquet(ROOT / "cache" / "feature_matrix.parquet")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
GROUP_COLORS = {"healthy": "#4C78A8", "bearing": "#E45756", "mass": "#54A24B", "aero": "#B279A2"}
GROUP_NAMES = {"healthy": "Healthy", "bearing": "Bearing faults", "mass": "Mass imbalance", "aero": "Aerodynamic imbalance"}
PRETTY = {"Bearing/OutterRace": "OuterRace"}  # the distributed folder is misspelt


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def grp(cond):
    return wtcm_io.CONDITIONS.get(cond, {}).get("group", "unknown")


def fig_timeline():
    df = FM.dropna(subset=["timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["grp"] = df["condition"].map(grp)
    groups = ["healthy", "bearing", "mass", "aero"]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    rng = np.random.RandomState(0)
    for i, g in enumerate(groups):
        sub = df[df["grp"] == g]
        ax.scatter(sub["timestamp"], i + rng.uniform(-0.18, 0.18, len(sub)), s=14,
                   color=GROUP_COLORS[g], alpha=0.7, linewidths=0)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([GROUP_NAMES[g] for g in groups])
    ax.set_xlabel("Measurement date (2023)")
    ax.grid(axis="x", alpha=0.3)
    fig.autofmt_xdate()
    save(fig, "01_timeline.pdf")


def fig_weather_overview():
    w = wtcm_io.load_weather().dropna(subset=["timestamp"]).copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True)
    specs = [("Temperature", "Temperature (\u00b0C)", "#E45756"),
             ("Wind Speed", "Wind speed (km/h)", "#4C78A8"),
             ("Humidity", "Relative humidity (%)", "#54A24B"),
             ("Pressure", "Pressure (hPa)", "#B279A2")]
    for ax, (col, label, c) in zip(axs.ravel(), specs):
        ax.plot(w["timestamp"], w[col], ".", ms=2.5, color=c)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    save(fig, "01_weather_overview.pdf")


def _feature_cols():
    drop = {"condition", "label", "group", "filename", "timestamp"}
    return [c for c in FM.columns if c not in drop and pd.api.types.is_numeric_dtype(FM[c])]


def fig_feature_correlation():
    cols = _feature_cols()
    corr = FM[cols].corr().values
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson $r$")
    print("feature columns:", len(cols))
    save(fig, "04_feature_correlation.pdf")


def fig_pca():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    cols = _feature_cols()
    work = FM.dropna(subset=cols).copy()
    X = StandardScaler().fit_transform(work[cols].values)
    p = PCA(n_components=2).fit(X)
    Z = p.transform(X)
    work["grp"] = work["condition"].map(grp)
    fig, ax = plt.subplots(figsize=(5.0, 3.9))
    for g in ["healthy", "bearing", "mass", "aero"]:
        m = (work["grp"] == g).values
        ax.scatter(Z[m, 0], Z[m, 1], s=22, alpha=0.75, color=GROUP_COLORS[g], label=GROUP_NAMES[g], linewidths=0)
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}% of variance)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    save(fig, "04_pca.pdf")


def _fm_with_weather():
    files = wtcm_io.list_all_files()
    merged = wtcm_io.join_weather(files)
    key = merged[["filename", "Temperature", "Wind Speed", "Humidity", "Pressure"]]
    return FM.merge(key, on="filename", how="left")


def fig_wind_vs_vibration():
    d = _fm_with_weather().dropna(subset=["Wind Speed"])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    a0.scatter(d["Wind Speed"], d["brng_f_x__rms"], s=14, alpha=0.65, color="#4C78A8", linewidths=0)
    a0.set_xlabel("Wind speed (km/h)"); a0.set_ylabel("Front-bearing RMS (signal units)")
    a1.scatter(d["Wind Speed"], d["brng_f_x__kurtosis"], s=14, alpha=0.65, color="#E45756", linewidths=0)
    a1.set_xlabel("Wind speed (km/h)"); a1.set_ylabel("Front-bearing kurtosis")
    for a in (a0, a1):
        a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "04_wind_vs_vibration.pdf")


def fig_weather_vibration_corr():
    d = _fm_with_weather()
    vib = ["brng_f_x__rms", "brng_f_x__kurtosis", "brng_f_x__crest",
           "brng_f_x__impulse", "brng_f_y__rms", "brng_f_z__rms"]
    names = ["brng_f_x RMS", "brng_f_x kurtosis", "brng_f_x crest factor",
             "brng_f_x impulse factor", "brng_f_y RMS", "brng_f_z RMS"]
    wx = ["Temperature", "Wind Speed", "Humidity", "Pressure"]
    sub = d[vib + wx].dropna()
    corr = np.corrcoef(sub[vib].values.T, sub[wx].values.T)[:len(vib), len(vib):]
    print("weather-corr n recordings:", len(sub))
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(wx))); ax.set_xticklabels(["Temperature", "Wind speed", "Humidity", "Pressure"], rotation=30, ha="right")
    ax.set_yticks(range(len(vib))); ax.set_yticklabels(names)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    for i in range(len(vib)):
        for j in range(len(wx)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr[i, j]) > 0.5 else "black", fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson $r$")
    save(fig, "04_weather_vibration_corr.pdf")


def _one_file(cond):
    fs = wtcm_io.list_files(cond)
    return fs[0] if fs else None


SPECS = [("Healthy", "Healthy", "#4C78A8"), ("Bearing/InnerRace", "InnerRace", "#E45756"),
         ("Bearing/OutterRace", "OuterRace", "#F58518"),
         ("Bearing/RollerElement", "RollerElement", "#72B7B2"), ("Low", "Mass (low)", "#54A24B")]


def fig_raw_waveforms():
    fig, axs = plt.subplots(len(SPECS), 1, figsize=(6.4, 5.6), sharex=True)
    for ax, (cond, name, _) in zip(axs, SPECS):
        rec = wtcm_io.load_recording(_one_file(cond), channels=["brng_f_x"])
        x = rec.channels["brng_f_x"]; fs = rec.fs("brng_f_x")
        n = int(fs * 0.05)
        t = np.arange(n) / fs * 1000.0
        ax.plot(t, x[:n], lw=0.5, color="#333")
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.grid(alpha=0.3)
        print(name, Path(_one_file(cond)).name)
    axs[-1].set_xlabel("Time (ms)")
    fig.text(0.0, 0.5, "Acceleration (signal units, per-panel scale)", rotation=90, va="center", ha="left", fontsize=8)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    save(fig, "02_raw_waveforms.pdf")


def fig_psd_groups():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for cond, name, c in SPECS:
        rec = wtcm_io.load_recording(_one_file(cond), channels=["brng_f_x"])
        x = rec.channels["brng_f_x"]; fs = rec.fs("brng_f_x")
        fr, pxx = welch(x - x.mean(), fs=fs, nperseg=8192)
        ax.semilogy(fr / 1000.0, pxx, lw=0.8, color=c, label=name, alpha=0.9)
    ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("PSD (signal units$^2$/Hz)")
    ax.set_xlim(0, 37)
    ax.legend(frameon=False); ax.grid(alpha=0.3, which="both")
    save(fig, "03_psd_groups.pdf")


for fn in [fig_timeline, fig_weather_overview, fig_feature_correlation, fig_pca,
           fig_wind_vs_vibration, fig_weather_vibration_corr, fig_raw_waveforms, fig_psd_groups]:
    fn()
print("done")
