"""Unified evaluation for A / B / C (and the A ablations).

Usage: python method_ac_eval/evaluate.py   (paths come from common.py)

Labels  : the team's official event list,
          Taipei-Metro-Anomaly-Detection/method_b_handoff/reference/events_investigated.csv
          (= event_list.csv). Every distinct date is a positive day; the score and
          certain columns are not used.
Types   : each date gets one event type from the keywords of its first (order = 1)
          explanation, see TYPE_RULES. Used only for the per-type median rank.
Dates   : every model is restricted to the dates ALL models share, then re-ranked
          (score descending, ties by date ascending), as agreed in README_Method_B.
Metrics : P@K, R@K (K = 10, 20, 30, 50, 100), AP, AUROC, median event rank,
          median rank per event type.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from common import REPO, OUT

KS = [10, 20, 30, 50, 100]
EVENTS = REPO / "method_b_handoff" / "reference" / "events_investigated.csv"

# first matching rule wins; checked against the order-1 explanation of each date
TYPE_RULES = [
    ("typhoon", ["颱風"]),
    ("school calendar", ["開學", "休業式", "暑假"]),
    ("christmas", ["平安夜", "聖誕"]),
    ("holiday / long weekend", ["連假", "勞動節", "春節", "元旦", "上班日"]),
]
OTHER = "other (earthquake, expo, concert)"


def event_type(text):
    for name, words in TYPE_RULES:
        if any(w in text for w in words):
            return name
    return OTHER


def load(path):
    d = pd.read_csv(path, parse_dates=["date"])
    return d.set_index("date")["score"].astype(float)


MODELS = {
    "A (station x weekday x hour)": load(OUT / "scores_A.csv"),
    "B (OD dual max)": load(REPO / "method_b_handoff" / "verified_final" / "scores_B_final.csv"),
    "C (PCA, daily OD)": load(OUT / "scores_C_pca_od.csv"),
    "C' (PCA, station x hour)": load(OUT / "scores_C_pca_station.csv"),
    "A ablation: fixed baseline": load(OUT / "scores_A-fixed.csv"),
    "A ablation: no weekday": load(OUT / "scores_A-noweekday.csv"),
    "A ablation: daily totals (no hour)": load(OUT / "scores_A-daily.csv"),
    "A ablation: system total only": load(OUT / "scores_A-system.csv"),
}

# ---- labels: one row per date, with its type ----
raw = pd.read_csv(EVENTS, encoding="utf-8-sig", parse_dates=["date"])
ev = (raw.sort_values(["date", "order"]).drop_duplicates("date")
      .assign(type=lambda d: d.event.map(event_type))[["date", "type", "event"]])
ev.to_csv(OUT / "event_types.csv", index=False)

# ---- common dates ----
common = pd.DatetimeIndex(sorted(set.intersection(*[set(s.index) for s in MODELS.values()])))
pos = ev[ev.date.isin(common)]
print(f"common dates: {len(common)}  {common.min().date()} .. {common.max().date()},  events: {len(pos)}")


def rank(s):
    """Scores on the common dates, ranked: score descending, ties -> earlier date first."""
    df = pd.DataFrame({"date": common, "score": s.reindex(common).values})
    df = df.sort_values(["score", "date"], ascending=[False, True])
    df["rank"] = np.arange(1, len(df) + 1)
    return df.set_index("date")


rows, ranks = [], {}
for m, s in MODELS.items():
    r = rank(s); ranks[m] = r
    y = r.index.isin(pos.date)                       # 1 = event day, in rank order
    row = {"model": m, "days": len(r), "events": int(y.sum()),
           "AP": average_precision_score(y, r.score), "AUROC": roc_auc_score(y, r.score),
           "median_event_rank": float(r.loc[pos.date, "rank"].median())}
    for K in KS:
        hits = int(y[:K].sum())
        row[f"P@{K}"] = hits / K
        row[f"R@{K}"] = hits / y.sum()
    for t, g in pos.groupby("type"):
        row[f"median rank: {t} (n={len(g)})"] = float(r.loc[g.date, "rank"].median())
    rows.append(row)

res = pd.DataFrame(rows).set_index("model")
res.round(3).to_csv(OUT / "metrics.csv")
pd.concat({m: r for m, r in ranks.items()}, axis=1).to_csv(OUT / "rankings_common.csv")
json.dump({"common_days": len(common), "first": str(common.min().date()), "last": str(common.max().date()),
           "events": len(pos), "event_types": pos.type.value_counts().to_dict()},
          open(OUT / "eval_config.json", "w"), indent=2, ensure_ascii=False)

pd.set_option("display.width", 250)
print(res[["events", "P@10", "P@20", "P@30", "P@50", "R@100", "AP", "AUROC", "median_event_rank"]].round(3).to_string())
print(res.filter(like="median rank:").to_string())
