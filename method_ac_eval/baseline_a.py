"""Baseline A (method A): station x direction x hour robust z-score.

For each station, direction (entries/exits) and hour 06-23:
  expected = median of the same cell on the past 8 same-weekday days
  scale    = 1.4826 * MAD of those 8 values + 10 (floor for low-volume stations)
Daily score = mean of clipped |z| (clip 10) over all cells. Past data only.
Output: <out>/scores_A.csv
"""
import pandas as pd
from common import DATA, OUT, station_hourly_matrix, robust_score


X = station_hourly_matrix(DATA)
dow = pd.Series(X.index.dayofweek, index=X.index)
s = robust_score(X, dow, window=8)
s.rename_axis("date").to_frame().to_csv(f"{OUT}/scores_A.csv")
print("A", len(s), s.index.min().date(), "..", s.index.max().date())
