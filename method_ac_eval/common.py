"""Shared loaders for baseline A ablations, method C, and the unified evaluation."""
from pathlib import Path
import numpy as np, pandas as pd

# ---- paths: the ONLY place to change them ----
# This folder lives inside the repo:  Taipei-Metro-Anomaly-Detection/method_ac_eval/
HERE = Path(__file__).resolve().parent
REPO = HERE.parent                      # repo root
DATA = REPO / "data" / "processed"
OUT = HERE / "results"                  # all outputs are written here
OUT.mkdir(exist_ok=True)

HOURS = list(range(6, 24))


def _files(data, table):
    """All parquet files of one table; stop with a clear message if the folder is wrong."""
    # Path.glob, not glob.glob: folder names like "[02] Projects" contain [ ], which
    # glob.glob would read as a pattern and then match nothing.
    files = sorted(Path(data, table).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet files in {Path(data) / table}\n"
            f"Check that method_ac_eval/ sits in the repo root next to data/, "
            f"or set REPO at the top of common.py to the repo's real path.")
    return files


def eligible_days(data):
    f = pd.read_csv(f"{data}/metadata/date_flags.csv", parse_dates=["date"])
    return pd.DatetimeIndex(f.loc[f.eligible_primary, "date"])


def station_hourly_matrix(data):
    """date x (direction, station, hour) for 06-23, stable-network days only."""
    sh = pd.concat(pd.read_parquet(f) for f in _files(data, "station_hourly"))
    sh["date"] = pd.to_datetime(sh["date"])
    sh = sh[sh.date.isin(eligible_days(data)) & sh.hour.isin(HOURS)]
    X = sh.pivot_table(index="date", columns=["station_id", "hour"], values=["entries", "exits"], aggfunc="sum")
    return X.dropna(axis=1, how="any").sort_index()


def od_daily_matrix(data):
    """date x (origin, destination) daily passengers, stable-network days only."""
    od = pd.concat(pd.read_parquet(f, columns=["date", "origin_id", "destination_id", "passenger_count"])
                   for f in _files(data, "od_daily"))
    od["date"] = pd.to_datetime(od["date"])
    od = od[od.date.isin(eligible_days(data))]
    X = od.pivot_table(index="date", columns=["origin_id", "destination_id"], values="passenger_count", aggfunc="sum")
    return X.dropna(axis=1, how="any").sort_index().astype("float32")


def robust_score(M, group_key=None, window=8, floor=10.0, z_clip=10.0, fixed=False):
    """Past-only median/MAD robust z per cell; daily score = mean clipped |z|.
    group_key: Series date->group (weekday) or None (all past days).
    fixed=True: baseline frozen on the first `window` days of each group, never updated."""
    vals = M.to_numpy(float); idx = M.index
    keys = group_key.reindex(idx).to_numpy() if group_key is not None else np.zeros(len(idx))
    out = np.full(len(idx), np.nan)
    for k in np.unique(keys):
        rows = np.where(keys == k)[0]
        for j, r in enumerate(rows):
            if j < window:
                continue
            hist = vals[rows[:window]] if fixed else vals[rows[j - window:j]]
            med = np.median(hist, 0)
            mad = 1.4826 * np.median(np.abs(hist - med), 0)
            z = (vals[r] - med) / (mad + floor)
            out[r] = np.abs(np.clip(z, -z_clip, z_clip)).mean()
    return pd.Series(out, index=idx, name="score").dropna()
