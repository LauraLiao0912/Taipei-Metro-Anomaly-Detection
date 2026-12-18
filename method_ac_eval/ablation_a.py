"""Ablations of baseline A (A itself is in baseline_a.py). Same scoring function, past-only.
A-fixed    : same, but baseline frozen on the first 8 same-weekday days (2024-01-02..02-26) and never updated
A-noweekday: past 28 days of any weekday
A-daily    : daily station totals instead of hourly cells
A-system   : system-wide total only
"""
import pandas as pd
from common import DATA, OUT, station_hourly_matrix, HOURS, robust_score


X = station_hourly_matrix(DATA)
dow = pd.Series(X.index.dayofweek, index=X.index)
v = {
    "A-fixed": robust_score(X, dow, 8, fixed=True),
    "A-noweekday": robust_score(X, None, 28),
    "A-daily": robust_score(X.T.groupby(level=[0, 1]).sum().T, dow, 8, floor=10.0 * len(HOURS)),
    "A-system": robust_score(X.sum(axis=1).to_frame("total"), dow, 8, floor=1000.0),
}
for k, s in v.items():
    s.rename_axis("date").to_frame().to_csv(f"{OUT}/scores_{k}.csv")
    print(k, len(s), s.index.min().date())
