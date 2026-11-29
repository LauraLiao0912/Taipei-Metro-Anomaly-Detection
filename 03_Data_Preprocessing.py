"""Taipei Metro: audited, lossless CSV -> date-partitioned Parquet + EDA tables.
Run at project root. Requires duckdb and pandas. Pilot output is separate.
"""
from pathlib import Path
import argparse
import shutil
import time
import os
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
QUALITY = ROOT / 'outputs' / 'data_quality'
P = argparse.ArgumentParser()
P.add_argument('--pilot', action='store_true', help='Process January 2024 only')
P.add_argument('--memory', default='4GB')
args = P.parse_args()
OUT = ROOT / 'data' / ('processed_pilot' if args.pilot else 'processed')
STAGE = OUT.with_name(OUT.name + '_building')
if OUT.exists() or STAGE.exists():
    raise SystemExit(f'Output or staging directory already exists. Inspect or rename it first: {OUT} / {STAGE}')

def q(x):
    return "'" + str(x).replace('\\', '/').replace("'", "''") + "'"

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

monthly = pd.read_csv(QUALITY / '01_monthly_data_profile.csv')
coverage = pd.read_csv(QUALITY / '05_date_hour_coverage.csv', parse_dates=['date'])
station = pd.read_csv(QUALITY / '04_station_monthly_profile.csv')
months = [int(x.strftime('%Y%m')) for x in pd.date_range('2024-01-01','2026-10-01',freq='MS')]
require(sorted(monthly.year_month.astype(int).tolist()) == months, 'Full 34-month quality reports required.')
require(not coverage.duplicated(['date','hour']).any(), 'Overlapping date-hour snapshots need investigation.')
require((coverage.observed_od_pairs == coverage.origin_stations * coverage.destination_stations).all(), 'Incomplete observed OD matrix.')
for c in ['missing_records','invalid_dates','invalid_hours','invalid_passenger_counts','negative_counts','duplicate_records','conflicting_key_groups']:
    require((monthly[c] == 0).all(), f'Quality check failed: {c}')
if args.pilot:
    months = months[:1]
coverage = coverage[coverage.year_month.isin(months)].copy()
monthly = monthly[monthly.year_month.isin(months)].copy()
# Stable identifiers across pilot/full. Labels are not physical station IDs.
labels = sorted(station.station.unique())
mapping = pd.DataFrame({'station_id': range(1,len(labels)+1), 'station':labels})
for role in ['origin','destination']:
    mapping['present_as_'+role] = mapping.station.isin(station.loc[station['present_as_'+role], 'station'])

STAGE.mkdir(parents=True)
for d in ['od_hourly','station_hourly','od_daily','station_daily','system_hourly','system_daily','metadata']:
    (STAGE/d).mkdir()
con = duckdb.connect()
con.execute(f'SET memory_limit = {q(args.memory)}')
con.execute(f'SET threads = {min(8,os.cpu_count() or 4)}')
con.execute('SET preserve_insertion_order=false')
temp = ROOT/'data'/'duckdb_temp'; temp.mkdir(exist_ok=True)
con.execute(f'SET temp_directory={q(temp)}')
con.register('mapping',mapping)
con.register('expected_coverage',coverage)
mapping.to_csv(STAGE/'metadata'/'station_mapping.csv',index=False,encoding='utf-8-sig')
station.to_csv(STAGE/'metadata'/'station_monthly_membership.csv',index=False,encoding='utf-8-sig')
coverage.to_csv(STAGE/'metadata'/'expected_date_hour_coverage.csv',index=False)
logs=[]; t0=time.perf_counter()
try:
    for i,ym in enumerate(months,1):
        start=time.perf_counter(); f=RAW/f'metro_od_{ym}.csv'
        require(f.is_file(),f'Missing source: {f}')
        con.execute('DROP TABLE IF EXISTS batch')
        con.execute(f'''CREATE TABLE batch AS
          SELECT TRY_CAST(REPLACE(TRIM("日期"), '/', '-') AS DATE) AS date,
                 TRY_CAST(TRIM("時段") AS INTEGER) AS hour,
                 o.station_id::USMALLINT AS origin_id,
                 d.station_id::USMALLINT AS destination_id,
                 CASE WHEN regexp_full_match(TRIM("人次"),'[0-9]+') THEN TRY_CAST(TRIM("人次") AS UINTEGER) END AS passenger_count,
                 {ym}::INTEGER AS source_month,
                 CASE WHEN {ym} < 202608 THEN 1 ELSE 2 END::UTINYINT AS network_schema_version,
                 TRIM("進站") = TRIM("出站") AS is_self_loop
          FROM read_csv({q(f)},header=true,all_varchar=true) r
          LEFT JOIN mapping o ON TRIM(r."進站")=o.station
          LEFT JOIN mapping d ON TRIM(r."出站")=d.station''')
        n,s,bad = con.execute('''SELECT count(*),sum(passenger_count),count(*) FILTER (WHERE date IS NULL OR hour IS NULL OR hour NOT BETWEEN 0 AND 23 OR origin_id IS NULL OR destination_id IS NULL OR passenger_count IS NULL) FROM batch''').fetchone()
        ref=monthly.loc[monthly.year_month==ym].iloc[0]
        require(bad==0 and n==int(ref.total_records) and s==int(ref.total_passengers), f'{ym}: raw reconciliation failed')
        dup=con.execute('''SELECT count(*) FROM (SELECT date,hour,origin_id,destination_id FROM batch GROUP BY ALL HAVING count(*)>1)''').fetchone()[0]
        require(dup==0,f'{ym}: duplicate keys')
        mismatch=con.execute(f'''WITH a AS (SELECT date,hour,count(*) n,sum(passenger_count) s,count(DISTINCT origin_id) no,count(DISTINCT destination_id) nd FROM batch GROUP BY date,hour), b AS (SELECT date::DATE date,hour,total_records,total_passengers,origin_stations,destination_stations FROM expected_coverage WHERE year_month={ym}) SELECT count(*) FROM a FULL JOIN b USING(date,hour) WHERE a.n IS DISTINCT FROM b.total_records OR a.s IS DISTINCT FROM b.total_passengers OR a.no IS DISTINCT FROM b.origin_stations OR a.nd IS DISTINCT FROM b.destination_stations''').fetchone()[0]
        require(mismatch==0,f'{ym}: snapshot reconciliation failed')
        # Assert each observed role uses exactly the source month's audited labels.
        for role in ['origin','destination']:
            expected=set(station.loc[(station.year_month==ym)&station['present_as_'+role],'station'])
            actual={r[0] for r in con.execute(f'SELECT DISTINCT m.station FROM batch b JOIN mapping m ON b.{role}_id=m.station_id').fetchall()}
            require(actual==expected,f'{ym}: {role} label set mismatch')
        actual_months=[r[0] for r in con.execute('SELECT DISTINCT year(date)*100+month(date) FROM batch ORDER BY 1').fetchall()]
        for actual in actual_months:
            folder=STAGE/'od_hourly'/f'year_month={actual}'; folder.mkdir(exist_ok=True)
            dest=folder/f'source_{ym}.parquet'
            con.execute(f'''COPY (SELECT date,CAST("hour" AS UTINYINT) AS "hour",origin_id,destination_id,passenger_count,source_month,network_schema_version,is_self_loop,passenger_count=0 AS is_zero_flow FROM batch WHERE year(date)*100+month(date)={actual} ORDER BY date,hour,origin_id,destination_id) TO {q(dest)} (FORMAT PARQUET, COMPRESSION ZSTD)''')
        logs.append({'source_month':ym,'records':n,'passengers':s,'csv_bytes':f.stat().st_size,'seconds':round(time.perf_counter()-start,2)})
        pd.DataFrame(logs).to_csv(STAGE/'metadata'/'conversion_log.csv',index=False)
        print(f'[{i}/{len(months)}] {ym}: {n:,} rows | {s:,} passengers | {logs[-1]["seconds"]:.2f}s',flush=True)
    con.execute('DROP TABLE IF EXISTS batch')
    totals=[]
    for folder in sorted((STAGE/'od_hourly').glob('year_month=*')):
        ym=int(folder.name.split('=')[1]); print(f'Aggregating actual month {ym}',flush=True)
        con.execute(f'CREATE OR REPLACE VIEW od AS SELECT * FROM read_parquet({q(folder/"*.parquet")},hive_partitioning=false)')
        n,s=con.execute('SELECT count(*),sum(passenger_count) FROM od').fetchone()
        dup=con.execute('SELECT count(*) FROM (SELECT date,hour,origin_id,destination_id FROM od GROUP BY ALL HAVING count(*)>1)').fetchone()[0]
        require(dup==0,f'{ym}: cross-source duplicate key')
        queries={
          'system_hourly': 'SELECT date,hour,sum(passenger_count)::BIGINT passenger_count,count(*) od_records,count(*) FILTER (WHERE passenger_count=0) zero_flow_records FROM od GROUP BY date,hour',
          'system_daily': 'SELECT date,sum(passenger_count)::BIGINT passenger_count,count(DISTINCT hour) observed_hours FROM od GROUP BY date',
          'od_daily': 'SELECT date,origin_id,destination_id,network_schema_version,sum(passenger_count)::BIGINT passenger_count,count(*) observed_hours FROM od GROUP BY ALL',
          'station_hourly': '''WITH a AS (SELECT date,hour,origin_id station_id,sum(passenger_count)::BIGINT entries FROM od GROUP BY ALL), b AS (SELECT date,hour,destination_id station_id,sum(passenger_count)::BIGINT exits FROM od GROUP BY ALL) SELECT date,hour,station_id,entries,exits FROM a FULL JOIN b USING(date,hour,station_id)''',
          'station_daily': '''WITH a AS (SELECT date,origin_id station_id,sum(passenger_count)::BIGINT entries FROM od GROUP BY ALL), b AS (SELECT date,destination_id station_id,sum(passenger_count)::BIGINT exits FROM od GROUP BY ALL) SELECT date,station_id,entries,exits FROM a FULL JOIN b USING(date,station_id)'''
        }
        for name,sql in queries.items():
            dest=STAGE/name/f'{ym}.parquet'
            con.execute(f'COPY ({sql} ORDER BY ALL) TO {q(dest)} (FORMAT PARQUET, COMPRESSION ZSTD)')
            fields='sum(entries),sum(exits)' if name.startswith('station') else 'sum(passenger_count)'
            got=con.execute(f'SELECT {fields} FROM read_parquet({q(dest)})').fetchone()
            require(all(x==s for x in got),f'{ym}: {name} passenger conservation failed')
        totals.append({'year_month':ym,'records':n,'passengers':s})
    require(sum(x['records'] for x in totals)==int(monthly.total_records.sum()),'Master row count mismatch')
    require(sum(x['passengers'] for x in totals)==int(monthly.total_passengers.sum()),'Master passenger sum mismatch')
    pd.DataFrame(totals).to_csv(STAGE/'metadata'/'actual_month_validation.csv',index=False)
    raw_bytes=sum(x['csv_bytes'] for x in logs)
    master_bytes=sum(f.stat().st_size for f in (STAGE/'od_hourly').rglob('*.parquet'))
    total_bytes=sum(f.stat().st_size for f in STAGE.rglob('*.parquet'))
    daily=coverage.groupby('date').hour.nunique().rename('observed_hours').reset_index()
    daily['boundary_flag']=daily.date.eq(pd.Timestamp('2024-01-01'))
    daily['stable_schema']=daily.date.lt(pd.Timestamp('2026-08-01'))
    daily['eligible_primary']=daily.stable_schema & ~daily.boundary_flag
    daily.to_csv(STAGE/'metadata'/'date_flags.csv',index=False)
    summary={'source_files':len(months),'records':sum(x['records'] for x in totals),'passengers':sum(x['passengers'] for x in totals),'raw_bytes':raw_bytes,'master_parquet_bytes':master_bytes,'all_parquet_bytes':total_bytes,'master_reduction_pct':100*(1-master_bytes/raw_bytes),'elapsed_seconds':round(time.perf_counter()-t0,2),'observed_dates':len(daily),'eligible_primary_dates':int(daily.eligible_primary.sum())}
    pd.DataFrame([summary]).to_csv(STAGE/'metadata'/'preprocessing_summary.csv',index=False)
    con.close()
    STAGE.rename(OUT)
    print(pd.Series(summary).to_string()); print(f'SUCCESS: {OUT}')
except Exception:
    con.close()
    print(f'FAILED. Inspect staging directory: {STAGE}. No final dataset published.')
    raise
