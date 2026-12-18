# 資料處理流程（原始 9.54 GiB CSV → data/processed）

**組內約定（2026-12-15）**：「可重跑」的範圍是從組員整理好的 `data/processed/` 開始。這段已經驗證過：`python method_ac_eval/run_all.py` 連跑兩次結果完全一樣，A、B 的指標也跟組員的 `metrics_AB_final.csv` 一致。原始 CSV → processed 這段由資料組員負責，下面的流程只當作紀錄。

| 步驟 | 程式 | 輸入 | 輸出 | 狀態 |
|---|---|---|---|---|
| 1. 下載 | `01_Data_Acquisition.py` | 資料集索引 `臺北捷運每日分時各站OD流量統計資料.csv`（政府資料開放平臺下載，含每月 CSV 的 URL） | `data/raw/metro_od_YYYYMM.csv`（34 個月，約 9.54 GiB）、`logs/` 內 SHA-256 | repo 有程式；**索引檔不在 repo** |
| 2. 品質檢查 | `02_Data_Quality.py` | `data/raw/` | `outputs/data_quality/01_monthly_data_profile.csv`、`04_station_monthly_profile.csv`、`05_date_hour_coverage.csv` | **程式被 .gitignore 排除，repo 裡沒有** |
| 3. 轉 Parquet + 彙整 | `03_Data_Preprocessing.py`（DuckDB） | `data/raw/` + 步驟 2 的三個報表 | `data/processed/`：od_hourly、od_daily、station_*、system_*、metadata | repo 有程式；先用 `--pilot` 只跑 2024-01 |
| 4. 模型 | `Method_B.py`、`method_ac_eval/run_all.py` | `data/processed/` | B 分數；A、C、評估 | 可從 processed 直接重跑 |

## 附註：從原始 CSV 重跑（不在本組要求範圍內）
1. `02_Data_Quality.py` 沒有放進 repo，而步驟 3 一開始就要讀它產生的三個報表，缺了會直接報錯。
2. 下載索引 CSV 沒有放進 repo，也沒有寫明下載網址。
3. `requirements.txt` 少了 `tqdm`（步驟 1 有用到）。

## 如果之後要補（可選）
- 把 `02_Data_Quality.py` 從 .gitignore 拿掉並 commit（或至少把三個報表放進 `metadata/`）
- commit 索引 CSV，或在 README 寫上資料集頁面網址
- requirements 加上 `tqdm`
- README 寫上執行順序：`python 01_Data_Acquisition.py` → `python 02_Data_Quality.py` → `python 03_Data_Preprocessing.py --pilot`（試跑）→ `python 03_Data_Preprocessing.py`

處理後資料可用 `metadata/preprocessing_summary.csv` 驗證：279,907,464 筆、2,145,665,900 人次、942 個主要分析日。
