"""Comparison figure: Precision@K curve of A / B / C on the official event list."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 11})
R = pd.read_csv(OUT / "rankings_common.csv", header=[0, 1], index_col=0, parse_dates=True)
ev = pd.read_csv(OUT / "event_types.csv", parse_dates=["date"]).date
models = [("A (station x weekday x hour)", "A  station totals", "#257de0", "-"),
          ("B (OD dual max)", "B  OD flows", "#f47230", "-"),
          ("C (PCA, daily OD)", "C  PCA on daily OD", "#00b894", "--")]
Ks = np.arange(1, 101)
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
for key, lab, col, ls in models:
    r = R[key].sort_values("rank")
    hits = r.index.isin(ev).cumsum()
    ax.plot(Ks, hits[:100] / Ks, color=col, lw=2, ls=ls, label=lab)
ax.set_title("Precision@K on the event list (774 days, 2024-06-18 to 2026-07-31)", loc="left", fontsize=11.5, color="#191919")
ax.set_xlabel("K (top-K days)"); ax.set_ylabel("Precision@K")
ax.grid(axis="y", color="#eeeeee"); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "fig_ABC_precision_at_k.png"); print("saved")
