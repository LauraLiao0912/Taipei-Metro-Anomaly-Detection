"""Method C: PCA reconstruction error.

Idea
----
On a normal day, the ~9,500 regularly used OD flows move together: a few patterns
(overall volume, weekday vs. weekend, commuter vs. leisure trips, ...) explain
most of the day-to-day variation. PCA learns those patterns from recent normal
history. A day that the patterns cannot rebuild well (large reconstruction
error) has an unusual OD structure, so we treat it as anomalous.

Two variants are scored:
  C  (main)  : daily OD matrix, one column per (origin, destination) pair
  C' (extra) : station x direction x hour 06-23, the same input as baseline A

Procedure (for every calendar month m)
--------------------------------------
1. Training window = the TRAIN_DAYS calendar days before the first day of m.
   Only past data is used, so there is no look-ahead.
2. (C only) keep OD pairs whose training-window mean is >= MIN_DAILY passengers/day.
3. log1p(x), then standardise each column with the training mean and std (+SD_EPS).
4. Fit PCA with N_COMP components on the training rows.
5. For every day d in month m: project onto the components, rebuild, and take
   score(d) = mean over columns of (standardised residual)^2.
No event labels are used anywhere. Parameter choices are explained in README
(section "Method C") and checked in method_c_sensitivity.py.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from common import DATA, OUT, od_daily_matrix, station_hourly_matrix

# ---- parameters (see README "Method C: how the parameters were chosen") ----
TRAIN_DAYS = 112   # 16 weeks of history: whole weeks (weekday balance), same window as B's calibration
MIN_TRAIN = 80     # skip a month if the window has fewer usable days (start of the data)
N_COMP = 10        # number of principal components = "normal patterns" kept
MIN_DAILY = 20     # C only: drop OD pairs averaging < 20 passengers/day (pure noise)
SD_EPS = 0.1       # added to each column's std so near-constant columns don't explode


def pca_scores(X, min_mean=None, train_days=TRAIN_DAYS, n_comp=N_COMP, min_train=MIN_TRAIN,
               sd_eps=SD_EPS, return_info=False):
    """Past-only PCA reconstruction error.

    X        : DataFrame, rows = dates (sorted), columns = features (passenger counts)
    min_mean : if set, keep only columns whose training-window mean >= min_mean
    Returns a Series date -> score (and, if return_info, one dict per fitted month).
    """
    L = np.log1p(X)                      # log: big and small flows on a comparable scale
    scores, info = {}, []
    for m in L.index.to_period("M").unique():
        start = m.start_time
        # 1. training window: strictly before this month
        in_train = (L.index < start) & (L.index >= start - pd.Timedelta(days=train_days))
        if in_train.sum() < min_train:   # not enough history yet (first months of 2024)
            continue
        train = L[in_train]

        # 2. column filter, decided on the training window only
        if min_mean is None:
            cols = X.columns
        else:
            cols = X.columns[X[in_train].mean() >= min_mean]

        # 3. standardise with training statistics
        tr = train[cols].to_numpy()
        mu = tr.mean(axis=0)
        sd = tr.std(axis=0) + sd_eps

        # 4. fit PCA ("full" SVD is deterministic: same result on every run)
        pca = PCA(n_comp, svd_solver="full").fit((tr - mu) / sd)

        # 5. score every day of this month
        test = L[L.index.to_period("M") == m][cols]
        Z = (test.to_numpy() - mu) / sd
        Z_hat = pca.inverse_transform(pca.transform(Z))   # rebuild from n_comp patterns
        resid = Z - Z_hat
        for d, r in zip(test.index, resid):
            scores[d] = float(np.mean(r ** 2))
        info.append({"month": str(m), "train_days": int(in_train.sum()), "features": len(cols),
                     "explained_var": float(pca.explained_variance_ratio_.sum())})
    s = pd.Series(scores, name="score").sort_index()
    return (s, info) if return_info else s


if __name__ == "__main__":
    # C (main): daily OD matrix
    Xod = od_daily_matrix(DATA)
    print("OD daily matrix:", Xod.shape)
    c_od, info = pca_scores(Xod, MIN_DAILY, return_info=True)
    c_od.rename_axis("date").to_frame().to_csv(f"{OUT}/scores_C_pca_od.csv")
    pd.DataFrame(info).to_csv(f"{OUT}/C_pca_od_fit_info.csv", index=False)

    # C' (extra): same input as baseline A
    Xst = station_hourly_matrix(DATA)
    print("station x hour matrix:", Xst.shape)
    c_st = pca_scores(Xst)
    c_st.rename_axis("date").to_frame().to_csv(f"{OUT}/scores_C_pca_station.csv")

    fi = pd.DataFrame(info)
    print(f"C scored {len(c_od)} days, {c_od.index.min().date()} .. {c_od.index.max().date()}")
    print(f"features per month: {fi.features.min()}-{fi.features.max()}, "
          f"explained variance of {N_COMP} components: {fi.explained_var.min():.1%}-{fi.explained_var.max():.1%}")
    print(c_od.sort_values(ascending=False).head(10))
