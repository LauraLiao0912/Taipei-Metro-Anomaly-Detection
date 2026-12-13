# Method B — Dual-channel OD Flow and Structural Anomaly Detection

臺北捷運人流異常日偵測 | Method B 交接版

## 1. 交接重點

**正式模型：Dual Max。** `Method_B.py` 是唯一必要的 Method B Python 程式。它整合 OD 矩陣、IPF、JSD、流量條件校準、OD Robust Z-score、時間聚合、雙通道融合、每日排名、OD 定位及 A/B 評估；不需依序執行原本 09–23 的探索性程式。已前處理的 OD 資料仍然是必要輸入，Baseline A 不屬於 Method B 程式，不需重跑即可使用其既有結果。

交接包中的 `verified_final/` 保存原先已完成的真實資料結果，**不是聲稱新整合程式已經從 Parquet 完整重跑的結果**。`figures/` 保存原來的 18 張研究圖表；這些圖表包含探索性實驗，並非全部由最終單一模型重新生成。舊實驗程式請保留在研究紀錄或本機，不需要成為正式模型的執行相依項目。

## 2. 專案檔案結構

將交接 ZIP 解壓縮至既有 Git 專案根目錄（Taipei-Metro-Anomaly-Detection），不要解壓在 outputs/ 下。

```text
Taipei-Metro-Anomaly-Detection/
├── Method_B.py                     # 唯一正式 Method B 程式
├── README_Method_B.md              # 本文件
├── requirements_method_b.txt       # 專用套件清單，不覆蓋原專案 requirements.txt
├── data/processed/                 # 既有資料，不在本交接包內
│   ├── od_hourly/year_month=YYYYMM/*.parquet
│   └── metadata/station_mapping.csv
├── baseline_out/                   # 既有 Baseline A，可選
│   └── scores_A_weekday_x_hour.csv
├── outputs/method_b/
│   ├── cache/                      # 可重建，不上傳 Git
│   ├── final/                      # 原始完整實驗輸出，保留
│   └── final_standalone/           # Method_B.py 新版完整運算輸出
└── method_b_handoff/
    ├── verified_final/             # 已驗證的正式交接結果
    ├── reference/                  # 評估所需原始分數、事件及 830 天通道分數
    ├── figures/                    # 18 張已生成研究圖
    ├── figures_preview.png
    └── verification.txt
```

## 3. 執行方式（Windows PowerShell）

在專案根目錄開啟已啟用的 `.venv`。若未啟用，可執行 `.\.venv\Scripts\Activate.ps1`。不需要重新建立虛擬環境。

```powershell
python -m pip install -r requirements_method_b.txt
python Method_B.py --self-test
```

### 3.1 快速驗證：只重新計算每日雙通道融合與 A/B 評估

這個模式使用交接包內已儲存的 830 天原始雙通道每日分數，**不讀取 OD Matrix、不重跑 IPF、不重新定位 OD pairs**。

```powershell
python Method_B.py --replay-channels method_b_handoff/reference/daily_channels_830.csv --a method_b_handoff/reference/scores_A_weekday_x_hour.csv --events method_b_handoff/reference/events_investigated.csv --reference method_b_handoff/verified_final/scores_B_final.csv
```

輸出 `outputs/method_b/final_replay/`。預期 774 天、41 個清單事件、排名差異 0；分數最大誤差容許 1e-12。若排名不一致或誤差超過容許範圍，程式停止並寫入 reference_check.json，不應覆蓋原先正式分數。

### 3.2 完整執行：使用本機原始 Matrix Cache 或已前處理的 OD Parquet

```powershell
python Method_B.py --a method_b_handoff/reference/scores_A_weekday_x_hour.csv --events method_b_handoff/reference/events_investigated.csv --reference method_b_handoff/verified_final/scores_B_final.csv
```

程式優先讀取既有 `outputs/method_b/cache/` 的 od_matrices.npy、snapshot_lookup.npy、origin_ids.npy、destination_ids.npy。如果缺少既有 Cache，會自動由 `data/processed/od_hourly/` 建立僅包含主要營運時段的 Cache。此步驟需要約 0.9 GB 額外磁碟空間；完整模型計算仍需執行 15,948 次主要時段 IPF，並重新計算入選 Structure 時段的預期矩陣以定位 OD pairs。沒有前處理好的 Parquet 或有效 Cache 時，需先取得原專案資料。

輸出 `outputs/method_b/final_standalone/`，不覆蓋原有 `outputs/method_b/final/`。以 reference_check.json 和 final_config.json 確認驗收狀態。

若要強制從 Parquet 重建主要時段 Cache，在完整指令最後加上 `--rebuild-cache`。若只要重新計算每日分數而不重新計算定位，在完整指令最後加上 `--daily-only --out outputs/method_b/final_daily_only`。

亦可直接執行 `python Method_B.py`；程式會使用專案預設資料路徑，若 Baseline A 或正式事件清單不存在則不計算評估指標，但 Method B 自身的異常計分不受影響。

## 4. 方法與固定參數

- 原始穩定網路範圍：2024-01-02 至 2026-07-31，共 942 天；network_schema_version = 1；119 origin labels × 108 destination labels（並非實體站數）；06:00–23:59。保留原始 OD 的 zero cells 與 self-loops。凌晨 00、01、05 的近似收斂實驗不納入正式評分。
- OD 基準：過去 8 個相同星期與相同時段，僅使用當天以前的資料；歷史平均矩陣供 IPF 與配對篩選使用。
- Flow 通道：歷史平均流量至少 5 人次的 OD cells；以歷史中位數 m、MAD 計算 abs(x-m)/max(1.4826 MAD, 2, sqrt(m+1))；分數上限 10；有效 cells 平均後 log1p，當天 Top-5 小時平均。
- Structure 通道：均勻混合平滑 α=1e-8；IPF 相對邊際誤差容忍 1e-8、最多 1,000 次；控制觀測矩陣的起訖站邊際分布。以 log base 2 的 JSD 衡量 IPF 預期矩陣與觀測矩陣之差異。
- Structure 校準：相同小時過去 112 天內、至少 56 個歷史分數，依 log(passenger_count) 距離取最近 40 筆歷史資料；positive robust Z = max(0,(JSD - median)/max(1.4826 MAD,1e-6))；log1p；當天 Top-3 小時平均。當前旅運量超出歷史範圍時標記以供解釋，不直接刪除。
- 最終融合：兩個通道各自使用過去 112 天、至少 56 天進行 smoothed midrank percentile：(number_less + 0.5 × number_equal + 0.5)/(n+1)。最終分數為 max(flow_cal, structure_cal)。不以事件標籤計分。同分時日期升冪。
- 定位：Flow 使用高分五小時內最高 clipped robust Z 的十個有效 OD pairs（同分再看未截斷分數）；Structure 使用高分三小時內最高 JSD contribution 的十個 OD pairs；零分小時不輸出定位。兩種 residual 基準不同，分別是歷史中位數及 IPF 預期人流，不能混用。兩通道定位都保留，並標註 winning_channel。

### 評估日期與 Warm-up

| 階段 | 期間 | 天數 |
|---|---|---:|
| V1 原始資料 | 2024-01-02–2026-07-31 | 942 |
| 初次 IPF 計分 | 2024-02-27–2026-07-31 | 886 |
| Flow / Structure 每日通道 | 2024-04-23–2026-07-31 | 830 |
| 最終 Dual Max 及共同評估 | 2024-06-18–2026-07-31 | 774 |

## 5. Method C 及後續評估的交接檔案

以下檔案皆位於 `method_b_handoff/verified_final/`，可直接使用，不必等待重跑。

| 檔案 | 用途 |
|---|---|
| scores_B_final.csv | 774 天正式 B 每日異常分數、日期、排名 |
| scores_A_common.csv | 原始 A 分數限制於同 774 天後的重新排名 |
| common_dates.csv | A/B 共同日期，後續與 C 取交集 |
| evaluation_dates_and_labels.csv | 日期與正式清單標籤（41 個正向日期） |
| comparison_AB_common.csv | A、B 分數與排名合併，便於接續 C |
| metrics_AB_final.csv | A、B 及兩通道效能指標，`dual_max` 為正式 B |
| rankings_AB_final.csv | 六組主要分數排名及正式事件標記 |
| channel_scores_final.csv | Flow、Structure 原始分數、百分位、主導通道 |
| top30_B_final.csv | 正式 B Top 30 |
| peak_hours_flow.csv | Flow Top-5，3,870 筆 |
| od_localization_flow.csv | Flow 代表性 OD pairs，38,700 筆 |
| peak_hours_structure.csv | Structure 正分 Top-3，2,039 筆（712 天） |
| od_localization_structure.csv | Structure 代表性 OD pairs，20,390 筆 |
| final_config.json | 原始正式模型與定位完成狀態 |

Method C 請至少輸出 `date,score`；若日期範圍與 A/B 不同，以三種方法共同日期為準，重新排序三種方法、重新計算有效事件數與所有指標。**不要直接使用完整期間的既有 rank 欄位比較不同日期範圍。** 日期同分排序規則為 score descending, date ascending；AUROC 和 AP 直接使用分數。正式事件清單為 reference/events_investigated.csv（全部不重複日期作正向標籤，不看星號；score 欄位不參與評分），原始 `events_provisional.csv` 僅供敏感度分析。

### 已取得的比較結果

774 天、41 個正式事件日期。P@K/R@K 為相對於事件清單的指標。

| Metric | Baseline A | Method B |
|---|---:|---:|
| P@10 | 0.2000 | 0.2000 |
| P@20 | 0.1000 | 0.3000 |
| P@30 | 0.0667 | 0.2333 |
| P@50 | 0.2800 | 0.2600 |
| P@100 | 0.4100 | 0.2300 |
| R@100 | 1.0000 | 0.5610 |
| AP | 0.3518 | 0.2417 |
| AUROC | 0.9534 | 0.9012 |

B 的優勢是前段 Top-K（20、30）及 OD pair 解釋；A 的整體排序 AP/AUROC、R@100 仍較高。不要宣稱 B 全面優於 A。兩個通道各自的分數及定位可供後續研究，不需要以 C 的結果重新調整已定稿 B。

## 6. 驗證與限制

- 已驗證：原先正式輸出完整；新程式通過自我測試；十組模擬 119×108 OD 矩陣的 IPF 和 Flow 分數與原始實作完全一致；既有真實 IPF JSD 資料重新校準後的每日 Structure 分數最大差異約 9.77e-14；使用真實儲存通道分數重現 774 天融合排名，排名差異 0、分數最大誤差約 1.11e-16、A/B 全部指標一致。
- 尚待驗證：本機從 Cache／Parquet 開始，以新 `Method_B.py` 完整重跑及重新定位。交接包內沒有約 1 GB 的 Matrix Cache 或原始 OD 資料；測試環境沒有 pyarrow，所以未驗證 Parquet 重建分支。若版本不同而產生同分排序或數值差異，先查閱 reference_check.json，保留原始結果。
- 正式事件清單可能受到 Baseline A 的排名影響；未列事件不等同於已確認正常日。未經獨立事件驗證，所有效能指標均為探索性結果。
- Dual Max 由多輪已知案例分析選出，並非完全獨立的測試集。百分位數產生同分及飽和，第 30/31 名可能同分；日期升冪僅為一致的排序規則。
- 只分析穩定網路 V1、主要時段；低流量條件校準只能降低流量相關性，不能完全消除低流量造成的統計波動。Top 10 OD pairs 只是代表性定位，不表示因果關係或完整異常來源。
- 原探索性圖表使用不同研究階段的期間；最後效能比較統一使用 774 天，請勿混用不同期間的指標。

## 7. GitHub 交接

先在 Method B 工作分支確認新檔案。不要直接執行 `git add .`，不要上傳 `.venv/`、原始 CSV、Cache、全部中間結果或重複的資料。原有 09–23 程式暫時保留本機，不需要刪除；正式新增的程式只有 Method_B.py。

```powershell
git branch --show-current
git status --short
git add Method_B.py README_Method_B.md requirements_method_b.txt method_b_handoff/
git diff --cached --stat
git status --short
git commit -m "Finalize standalone Method B and handoff results"
```

確認正在 `method-b` 分支後：

```powershell
git push -u origin method-b
```

若 `.gitignore` 排除了交接包內的檔案，僅對需要交接的明確路徑使用 `git add -f`，例如 `git add -f Method_B.py README_Method_B.md requirements_method_b.txt method_b_handoff/`。確認 staged file list 沒有不必要的資料或其他組員未完成的修改，再 commit。由組員 review 後合併，不強制推送、不覆蓋其他分支。
