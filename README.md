# Taipei Metro Passenger Flow Anomaly Detection

NYCU Big Data — Final Project

## Project Objective

利用臺北捷運歷史 OD 人流資料，探討站點間的移動流向資訊是否能提升異常偵測及定位能力。

## Dataset Overview

| Attribute | Value |
|---|---|
| Collection Period | 2024/01/01–2026/10/31 |
| Total Records | 279,907,464 |
| Passenger Counts | 2,145,665,900 |
| Processed Data Size | 240.91 MB |
| Data Format | Parquet |
| Primary Analysis Period | 2024/01/02–2026/07/31 |
| Primary Analysis Dates | 942 |
| Primary OD Matrix | 119 × 108 |

## Processed Datasets

所有研究用資料皆位於 `data/processed/`。

| Dataset | Description |
|---|---|
| system_daily | 全系統每日人流 |
| system_hourly | 全系統分時人流 |
| station_daily | 各站每日進出站人流 |
| station_hourly | 各站分時進出站人流 |
| od_daily | 每日起訖站流向 |
| od_hourly | 分時起訖站流向 |
| metadata | 站點編碼、日期標記及資料驗證 |

## Environment Setup

Recommended Python Version: Python 3.11

```bash
python -m pip install -r requirements.txt
```

## Data Usage

資料前處理已完成，可直接使用 `data/processed/` 內的 Parquet 資料進行模型開發，不需要重新下載原始 CSV。

資料蒐集及前處理程式保留作為參考，目前不保證僅使用此 Repository 的檔案即可重現完整前處理流程。

## Data Analysis Report

完整資料分析結果、研究圖表及 Baseline 選擇依據：

[Notion — Data Analysis Report](https://app.notion.com/p/4262b1cbeb3b8041bfdafc20edd6e670?source=copy_link)

