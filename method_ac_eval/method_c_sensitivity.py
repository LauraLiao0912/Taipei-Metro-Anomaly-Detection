"""Sensitivity check for method C: change one parameter at a time, keep the others at default.

This is a CHECK, not a tuning step: the defaults in method_c_pca.py were fixed before
looking at these numbers, and they are not changed to the best row here (that would
fit the parameters to the event list). Every row is evaluated on the same 774 common days.
Output: <OUT>/C_sensitivity.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import method_c_pca as C
from common import DATA, OUT, REPO, od_daily_matrix

common = pd.to_datetime(pd.read_csv(f"{REPO}/method_b_handoff/verified_final/common_dates.csv").date)
events = pd.read_csv(f"{REPO}/method_b_handoff/reference/events_investigated.csv", encoding="utf-8-sig", parse_dates=["date"]).date


def evaluate(s):
    s = s.reindex(common).dropna()
    df = pd.DataFrame({"date": s.index, "score": s.values}).sort_values(["score", "date"], ascending=[False, True])
    row = {"days": len(df)}
    y = df.date.isin(events).to_numpy()
    row["AP"] = average_precision_score(y, df.score)
    row["P@20"] = y[:20].mean()
    return row


X = od_daily_matrix(DATA)
D = dict(train_days=C.TRAIN_DAYS, n_comp=C.N_COMP, min_mean=C.MIN_DAILY)
grid = [("default", {})]
grid += [("n_comp", {"n_comp": k}) for k in [3, 5, 20, 40]]
grid += [("train_days", {"train_days": t}) for t in [84, 168, 224]]
grid += [("min_daily", {"min_mean": v}) for v in [5, 100]]

rows = []
for param, change in grid:
    p = {**D, **change}
    s, info = C.pca_scores(X, p["min_mean"], train_days=p["train_days"], n_comp=p["n_comp"],
                           min_train=min(C.MIN_TRAIN, int(p["train_days"] * 0.7)), return_info=True)
    s = s[s.index >= "2024-06-18"]  # compare on the same days even when a longer window starts later
    r = {"changed": param, **p, "explained_var": np.mean([i["explained_var"] for i in info]),
         "features": int(np.mean([i["features"] for i in info])), **evaluate(s)}
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
pd.DataFrame(rows).round(3).to_csv(f"{OUT}/C_sensitivity.csv", index=False)
