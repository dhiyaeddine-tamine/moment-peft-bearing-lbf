"""
Fraunhofer LBF wind-turbine condition-monitoring dataset — I/O helpers.

Each .mat file is a single ~300 s recording from a 750 W instrumented wind
turbine. Channels are sampled at four different rates that are integer
fractions of the master clock stored in `Sample_rate`.

Channel groups (per-sample rate inferred from the recording length):
    bearing accelerometers : brng_{f,r}_{x,y,z}     ~74 kHz
    nacelle accelerometers : Nacl_{x,y,z}           ~37 kHz
    tower accel + tach     : bot_{f,r}_*, top_{l,r}_*, tach   ~2960 Hz
    slow signals           : anm_mst, anm_roof, van, tmp_*    ~1480 Hz
"""

from __future__ import annotations

import os
import re
import datetime as _dt
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.io as sio


DATA_ROOT = Path(__file__).resolve().parent.parent

# Folder name -> human label / fault group used in plots.
CONDITIONS: dict[str, dict] = {
    "Healthy":                 {"label": "Healthy",                    "group": "healthy"},
    "5_Degrees":               {"label": "Aero. imbalance 5°",    "group": "aero"},
    "12_Degrees":              {"label": "Aero. imbalance 12°",   "group": "aero"},
    "15_Degrees":              {"label": "Aero. imbalance 15°",   "group": "aero"},
    "Low":                     {"label": "Mass imbalance low",         "group": "mass"},
    "Mid":                     {"label": "Mass imbalance mid",         "group": "mass"},
    "High":                    {"label": "Mass imbalance high",        "group": "mass"},
    "Bearing/InnerRace":       {"label": "Bearing inner race",         "group": "bearing"},
    "Bearing/OutterRace":      {"label": "Bearing outer race",         "group": "bearing"},
    "Bearing/RollerElement":   {"label": "Bearing roller element",     "group": "bearing"},
    "Bearing/InnerRace_MassImbalance": {
        "label": "Inner race + mass imbalance", "group": "bearing"
    },
}

# Logical channel groups -> raw variable names in the .mat file.
CHANNEL_GROUPS = {
    "bearing":  ["brng_f_x", "brng_f_y", "brng_f_z",
                 "brng_r_x", "brng_r_y", "brng_r_z"],
    "nacelle":  ["Nacl_x", "Nacl_y", "Nacl_z"],
    "tower":    ["bot_f_x", "bot_f_y", "bot_f_z",
                 "bot_r_x", "bot_r_y", "bot_r_z",
                 "top_l_x", "top_l_y", "top_l_z",
                 "top_r_x", "top_r_y", "top_r_z"],
    "tach":     ["tach"],
    "slow":     ["anm_mst", "anm_roof", "van",
                 "tmp_amb", "tmp_brng_f", "tmp_brng_r"],
}
ALL_VIBRATION = (CHANNEL_GROUPS["bearing"] + CHANNEL_GROUPS["nacelle"]
                 + CHANNEL_GROUPS["tower"])

# Approximate per-channel sample rate, computed from N/duration with a master
# clock of 74005.55 Hz over a 300 s recording.
APPROX_FS = {
    **{c: 74005.55 for c in CHANNEL_GROUPS["bearing"]},
    **{c: 74005.55 / 2 for c in CHANNEL_GROUPS["nacelle"]},
    **{c: 74005.55 / 25 for c in CHANNEL_GROUPS["tower"]},
    "tach": 74005.55 / 25,
    **{c: 74005.55 / 50 for c in CHANNEL_GROUPS["slow"]},
}

RECORD_DURATION_S = 300.0
FILENAME_TS_RE = re.compile(r"(\d{4})_(\d{2})_(\d{2})_(\d{6})")


@dataclass
class Recording:
    """A single .mat recording, parsed and squeezed."""
    path: Path
    condition: str
    label: str
    group: str
    timestamp: _dt.datetime | None
    master_fs: float
    channels: dict[str, np.ndarray]

    def fs(self, name: str) -> float:
        """Sample rate for a given channel, computed from the array length."""
        n = len(self.channels[name])
        return n / RECORD_DURATION_S

    def time(self, name: str) -> np.ndarray:
        return np.arange(len(self.channels[name])) / self.fs(name)


def parse_timestamp(path: Path | str) -> _dt.datetime | None:
    m = FILENAME_TS_RE.search(Path(path).name)
    if not m:
        return None
    y, mo, d, hms = m.groups()
    return _dt.datetime(int(y), int(mo), int(d),
                        int(hms[0:2]), int(hms[2:4]), int(hms[4:6]))


def list_files(condition: str) -> list[Path]:
    folder = DATA_ROOT / condition
    if not folder.exists():
        raise FileNotFoundError(folder)
    return sorted(p for p in folder.glob("*.mat") if not p.name.startswith("."))


def list_all_files() -> pd.DataFrame:
    rows = []
    for cond, meta in CONDITIONS.items():
        for p in list_files(cond):
            rows.append({
                "condition": cond,
                "label": meta["label"],
                "group": meta["group"],
                "path": str(p),
                "filename": p.name,
                "size_mb": p.stat().st_size / 1e6,
                "timestamp": parse_timestamp(p),
            })
    return pd.DataFrame(rows).sort_values(["group", "condition", "timestamp"]).reset_index(drop=True)


def load_recording(path: str | Path,
                   channels: Iterable[str] | None = None) -> Recording:
    """Load a single .mat file. If `channels` is given, only those variables are kept."""
    path = Path(path)
    raw = sio.loadmat(path, squeeze_me=True)
    cond = _condition_from_path(path)
    meta = CONDITIONS.get(cond, {"label": cond, "group": "unknown"})
    keep = set(channels) if channels else set(APPROX_FS.keys())
    channels_out = {k: np.asarray(v).reshape(-1)
                    for k, v in raw.items()
                    if k in keep}
    master_fs = float(np.asarray(raw["Sample_rate"]).reshape(-1)[0]) \
        if "Sample_rate" in raw else float("nan")
    return Recording(
        path=path,
        condition=cond,
        label=meta["label"],
        group=meta["group"],
        timestamp=parse_timestamp(path),
        master_fs=master_fs,
        channels=channels_out,
    )


def _condition_from_path(path: Path) -> str:
    """Recover the condition key from the file path (handles Bearing subfolders)."""
    parts = path.relative_to(DATA_ROOT).parts
    if parts[0] == "Bearing" and len(parts) >= 3:
        return f"Bearing/{parts[1]}"
    return parts[0]


# --- Weather workbook ------------------------------------------------------

WEATHER_PATH = DATA_ROOT / "Weather.xlsx"
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _extract_number(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = _NUM_RE.search(str(value))
    if not m:
        return None
    return float(m.group(0).replace(",", ""))


@lru_cache(maxsize=1)
def load_weather() -> pd.DataFrame:
    """One row per half-hour weather reading across all sheets."""
    if not WEATHER_PATH.exists():
        return pd.DataFrame()
    xl = pd.ExcelFile(WEATHER_PATH, engine="openpyxl")
    frames = []
    for sheet in xl.sheet_names:
        # First row = description; second row = header.
        df = pd.read_excel(xl, sheet_name=sheet, header=1)
        df = df.dropna(how="all")
        date = _dt.datetime.strptime(sheet, "%d%b%Y").date()
        df["sheet"] = sheet
        df["date"] = date
        for col in ("Temperature", "Dew Point", "Humidity",
                    "Wind Speed", "Wind Gust", "Pressure", "Precip."):
            if col in df.columns:
                df[col] = df[col].map(_extract_number)
        if "Time" in df.columns:
            stamps, last_h = [], -1
            day_offset = 0
            for t in df["Time"]:
                if not isinstance(t, _dt.time):
                    stamps.append(pd.NaT)
                    continue
                # rows are ordered 01:20 -> 23:50 -> 00:20 -> 00:50; bump
                # the date when the hour wraps backwards to handle the rollover.
                if t.hour < last_h:
                    day_offset += 1
                last_h = t.hour
                stamps.append(_dt.datetime.combine(date, t)
                              + _dt.timedelta(days=day_offset))
            df["timestamp"] = stamps
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values("timestamp").reset_index(drop=True)


def join_weather(files_df: pd.DataFrame) -> pd.DataFrame:
    """Tag each recording with the closest weather reading on the same day."""
    weather = load_weather()
    if weather.empty:
        return files_df.copy()
    out = files_df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    weather = weather.dropna(subset=["timestamp"]).copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    out = out.sort_values("timestamp")
    weather = weather.sort_values("timestamp")
    merged = pd.merge_asof(
        out, weather,
        on="timestamp", direction="nearest",
        tolerance=pd.Timedelta("2h"),
    )
    return merged.reset_index(drop=True)


# --- Light feature extraction ---------------------------------------------

def time_features(x: np.ndarray) -> dict[str, float]:
    """Standard vibration time-domain features."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(abs_x.max()) if x.size else float("nan")
    p2p = float(x.max() - x.min()) if x.size else float("nan")
    std = float(x.std())
    # central moments
    if std > 0 and x.size > 3:
        m3 = float(np.mean((x / std) ** 3))
        m4 = float(np.mean((x / std) ** 4))
    else:
        m3 = m4 = float("nan")
    return {
        "rms": rms,
        "peak": peak,
        "p2p": p2p,
        "std": std,
        "skew": m3,
        "kurtosis": m4,
        "crest": peak / rms if rms > 0 else float("nan"),
        "shape": rms / np.mean(abs_x) if abs_x.mean() > 0 else float("nan"),
        "impulse": peak / np.mean(abs_x) if abs_x.mean() > 0 else float("nan"),
    }
