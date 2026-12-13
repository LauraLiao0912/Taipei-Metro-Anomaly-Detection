"""Final Method B: Dual Max, standalone from preprocessed OD Parquet or the original matrix cache.
Run from the repository root: python Method_B.py
No exploratory scripts or Baseline A are required for scoring.
"""
from pathlib import Path
import argparse
import json
import io
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
START = pd.Timestamp('2024-01-02')
END = pd.Timestamp('2026-07-31')
DATES = pd.date_range(START, END)
HOURS = np.arange(6, 24)
ALPHA, TOL, MAX_ITER = 1e-8, 1e-8, 1000
WEEKS, WINDOW, MIN_HISTORY, NEIGHBORS = 8, 112, 56, 40
MIN_FLOW, CLIP, MAD_FLOOR = 5., 10., 1e-6


def ipf(reference, observed):
    """Same uniform smoothing and relative marginal error as core_v2."""
    x = reference.astype(np.float64, copy=True)
    r = observed.sum(axis=1, dtype=np.float64)
    c = observed.sum(axis=0, dtype=np.float64)
    if x.sum() <= 0 or r.sum() <= 0:
        raise ValueError('Zero total in IPF')
    x = (1-ALPHA)*x + ALPHA*x.sum()/x.size
    x[r == 0, :] = 0; x[:, c == 0] = 0
    for it in range(1, MAX_ITER+1):
        a = x.sum(1)
        x *= np.divide(r, a, out=np.zeros_like(r), where=a>0)[:,None]
        b = x.sum(0)
        x *= np.divide(c, b, out=np.zeros_like(c), where=b>0)[None,:]
        err = max(np.max(np.abs(x.sum(1)-r)/np.maximum(r,1)),
                  np.max(np.abs(x.sum(0)-c)/np.maximum(c,1)))
        if not np.isfinite(err): break
        if err <= TOL: return x, it, float(err)
    raise RuntimeError(f'IPF failed: {err}')


def js_parts(expected, observed):
    p, q = expected/expected.sum(), observed/observed.sum()
    m = (p+q)/2
    parts = (rel_entr(p,m)+rel_entr(q,m))/(2*np.log(2))
    return float(np.clip(parts.sum(),0,1)), parts


def flow_cells(obs, hist):
    med = np.median(hist, axis=0)
    mean = hist.mean(axis=0)
    mad = 1.4826*np.median(np.abs(hist-med), axis=0)
    z = np.abs(obs-med)/np.maximum(mad, np.maximum(2., np.sqrt(med+1)))
    mask = mean >= MIN_FLOW
    if not mask.any(): raise ValueError('No eligible OD cells')
    # Match spatial() in experiment 17: sort before mean to preserve reduction order.
    score = float(np.log1p(np.sort(np.minimum(z[mask], CLIP))[::-1].mean()))
    return score, med, mean, z, mask


def read(path):
    return pd.read_csv(path, encoding='utf-8-sig', parse_dates=['date'])


def roundtrip(frame):
    """Retain original CSV boundary precision (pandas default parser)."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)), parse_dates=['date'])


def from_parquet(processed, cache):
    """Build primary-hour-only matrix cache from existing processed dataset.
    Validate every OD cell exactly once; no missing cells imputed.
    """
    import pyarrow.parquet as pq
    cols = ['date','hour','origin_id','destination_id','passenger_count','network_schema_version']
    folders = [processed/'od_hourly'/f'year_month={d:%Y%m}' for d in pd.date_range('2024-01-01','2026-07-01',freq='MS')]
    files = [sorted(f.glob('*.parquet')) for f in folders]
    if any(not f for f in files): raise FileNotFoundError('Missing monthly OD partitions in '+str(processed/'od_hourly'))
    def batches(paths):
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=131072, columns=cols):
                df = batch.to_pandas()
                df['date'] = pd.to_datetime(df.date)
                yield df[(df.network_schema_version==1)&df.date.between(START,END)&df.hour.between(6,23)]
    # Determine exact axes from first month, not the newer network schema.
    origins, destinations = set(), set()
    for df in batches(files[0]):
        origins.update(df.origin_id.unique()); destinations.update(df.destination_id.unique())
    origins = np.array(sorted(origins),dtype=np.int64); destinations = np.array(sorted(destinations),dtype=np.int64)
    if (len(origins),len(destinations)) != (119,108): raise ValueError('Unexpected V1 OD axes')
    cache.mkdir(parents=True,exist_ok=True)
    path = cache/'primary_matrices.tmp.npy'
    mats = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint32, shape=(len(DATES)*18,119,108))
    total = 0
    for folder, paths in tqdm(list(zip(folders,files)),desc='Build monthly OD matrices'):
        month = folder.name.split('=')[1]
        md = np.flatnonzero(DATES.strftime('%Y%m')==month)
        seen = np.zeros((len(md)*18,119,108),dtype=bool)
        for df in batches(paths):
            if df.empty: continue
            if df[cols].isna().any().any(): raise ValueError('Null OD record')
            d = (df.date-START).dt.days.to_numpy(dtype=np.int64)
            hour = df.hour.to_numpy(dtype=np.int64)-6
            oi = np.searchsorted(origins,df.origin_id); di = np.searchsorted(destinations,df.destination_id)
            if (oi>=119).any() or (di>=108).any() or not np.array_equal(origins[oi],df.origin_id.to_numpy()) or not np.array_equal(destinations[di],df.destination_id.to_numpy()): raise ValueError('OD axis changed')
            if (d<md[0]).any() or (d>md[-1]).any(): raise ValueError('Wrong month partition')
            idx = ((d-md[0])*18+hour)*119*108+oi*108+di
            flat = seen.ravel()
            if len(np.unique(idx))!=len(idx) or flat[idx].any(): raise ValueError('Duplicate OD cells')
            v = df.passenger_count.to_numpy()
            if (v<0).any() or (v>np.iinfo(np.uint32).max).any() or (v!=np.floor(v)).any(): raise ValueError('Invalid counts')
            flat[idx] = True
            mats[d*18+hour,oi,di] = v
            total += int(v.sum(dtype=np.uint64))
        if not seen.all(): raise ValueError(f'Missing cells in {month}: {seen.size-seen.sum()}')
    if total != 1937388727: raise ValueError(f'Unexpected primary volume {total}')
    mats.flush(); del mats
    path.replace(cache/'primary_matrices.npy')
    np.save(cache/'primary_origin_ids.npy',origins); np.save(cache/'primary_destination_ids.npy',destinations)
    return open_primary_cache(cache)


def open_primary_cache(cache):
    mats = np.load(cache/'primary_matrices.npy',mmap_mode='r')
    ids = np.arange(len(DATES)*18).reshape(len(DATES),18)
    origins = np.load(cache/'primary_origin_ids.npy'); destinations = np.load(cache/'primary_destination_ids.npy')
    return mats, ids, origins, destinations


def open_matrices(processed, cache, rebuild=False):
    if not rebuild and all((cache/n).exists() for n in ['od_matrices.npy','snapshot_lookup.npy','origin_ids.npy','destination_ids.npy']):
        mats = np.load(cache/'od_matrices.npy',mmap_mode='r')
        lookup = np.load(cache/'snapshot_lookup.npy')
        if mats.shape!=(19792,119,108) or lookup.shape!=(942,24): raise ValueError('Unexpected legacy cache shape')
        result = mats, lookup[:,6:24], np.load(cache/'origin_ids.npy'), np.load(cache/'destination_ids.npy')
    elif not rebuild and all((cache/n).exists() for n in ['primary_matrices.npy','primary_origin_ids.npy','primary_destination_ids.npy']):
        result = open_primary_cache(cache)
    else: result = from_parquet(processed,cache)
    mats, ids, oi, di = result
    if mats.shape[1:]!=(119,108) or ids.shape!=(942,18) or (ids<0).any() or (ids>=len(mats)).any() or len(np.unique(ids))!=ids.size or len(oi)!=119 or len(di)!=108 or len(np.unique(oi))!=119 or len(np.unique(di))!=108: raise ValueError('Invalid matrix cache')
    return result


def matrices_at(mats, ids, day, h):
    obs = mats[ids[day,h]].astype(np.float64)
    hist = mats[ids[day-7*np.arange(1,WEEKS+1),h]].astype(np.float64)
    return obs,hist


def calculate_hourly(mats, ids):
    rows=[]; raw=[]
    for day in tqdm(range(56,len(DATES)),desc='Primary IPF + OD Flow'):
        for h in range(18):
            obs,hist = matrices_at(mats,ids,day,h)
            ref = hist.mean(axis=0,dtype=np.float64)
            try: exp,it,err = ipf(ref,obs)
            except RuntimeError as e: raise RuntimeError(f'{DATES[day]} hour={h+6}: {e}') from e
            js,_ = js_parts(exp,obs)
            raw_js,_ = js_parts(ref,obs)
            rows.append(dict(date=DATES[day],hour=h+6,passenger_count=obs.sum(),historical_passengers=ref.sum(),raw_js=raw_js,adjusted_js=js,ipf_iterations=it,ipf_error=err,ipf_converged=True))
            if day>=112:
                score,_,_,_,mask=flow_cells(obs,hist)
                raw.append(dict(date=DATES[day],hour=h+6,od_raw_mean=score,eligible_pairs=int(mask.sum()),eligible_actual_share=float(obs[mask].sum()/obs.sum())))
    return pd.DataFrame(rows),pd.DataFrame(raw)


def calibrate_structure(core):
    h=core.sort_values(['hour','date']).copy()
    if h.duplicated(['date','hour']).any() or not h.groupby('date').hour.nunique().eq(18).all() or not np.isfinite(h[['adjusted_js','passenger_count']]).all().all() or (h.passenger_count<=0).any(): raise ValueError('Invalid core data')
    for _,g in h.groupby('hour'):
        days=g.date.to_numpy(dtype='datetime64[D]').astype('int64'); v=np.log(g.passenger_count.to_numpy()); js=g.adjusted_js.to_numpy()
        for i in range(len(g)):
            past=np.flatnonzero((days<days[i])&(days>=days[i]-WINDOW))
            if len(past)<MIN_HISTORY: continue
            near=past[np.argsort(np.abs(v[past]-v[i]),kind='stable')[:NEIGHBORS]]
            hist=js[near]; med=np.median(hist)
            h.loc[g.index[i],'volume_z']=max(0.,(js[i]-med)/max(1.4826*np.median(np.abs(hist-med)),MAD_FLOOR))
            h.loc[g.index[i],'outside_history_volume_range']=bool(v[i]<v[past].min() or v[i]>v[past].max())
    h=h.dropna(subset=['volume_z']).copy()
    return h.sort_values(['date','hour'])


def topmean(s,k): return float(np.sort(np.asarray(s,float))[::-1][:k].mean())


def daily_channels(hourly):
    d=hourly.groupby('date').agg(flow=('od_raw_mean',lambda s:topmean(s,5)),structure=('volume_z_log',lambda s:topmean(s,3))).reset_index()
    if not pd.DatetimeIndex(d.date).equals(DATES[112:]): raise ValueError('Expected 830 calibrated days')
    return d


def percentile(s):
    x=np.asarray(s,float); out=np.full(len(x),np.nan)
    for i in range(MIN_HISTORY,len(x)):
        h=x[max(0,i-WINDOW):i]; v=x[i]
        out[i]=(np.sum(h<v)+.5*np.sum(h==v)+.5)/(len(h)+1)
    return out


def fuse(channels):
    x=channels.sort_values('date').copy()
    if x.date.duplicated().any() or not np.isfinite(x[['flow','structure']]).all().all() or not pd.DatetimeIndex(x.date).equals(DATES[112:]): raise ValueError('Expected complete 830 day channels')
    x['flow_cal']=percentile(x.flow); x['structure_cal']=percentile(x.structure)
    x=x.dropna().copy(); x['dual_max']=x[['flow_cal','structure_cal']].max(axis=1)
    x['dominant_channel']=np.where(x.flow_cal>x.structure_cal,'flow',np.where(x.flow_cal<x.structure_cal,'structure','both'))
    return x


def rank(frame,col):
    r=frame[['date',col]].rename(columns={col:'score'}).sort_values(['score','date'],ascending=[False,True]).reset_index(drop=True)
    r['rank']=np.arange(1,len(r)+1)
    return r


def evaluate(details, a_path, events_path, out):
    from sklearn.metrics import average_precision_score,roc_auc_score
    a=read(a_path); events=read(events_path)
    if a.date.duplicated().any(): raise ValueError('Duplicate Baseline A dates')
    d=details.merge(a[['date','score']].rename(columns={'score':'Baseline_A'}),on='date',validate='one_to_one',how='left')
    if not np.isfinite(d.Baseline_A).all(): raise ValueError('Baseline A coverage mismatch')
    labels=set(events.date.dt.normalize()); d['listed_event']=d.date.isin(labels)
    rows=[]; rankings=[]
    for col in ['Baseline_A','flow','structure','flow_cal','structure_cal','dual_max']:
        r=rank(d,col); r['model']=col; r['listed_event']=r.date.isin(labels); y=r.listed_event.astype(int); n=int(y.sum())
        if not 0<n<len(r): raise ValueError('Need both event and unlisted dates')
        row=dict(model=col,days=len(r),events=n,AP=average_precision_score(y,r.score),AUROC=roc_auc_score(y,r.score),median_event_rank=r.loc[r.listed_event,'rank'].median())
        for k in [10,20,30,50,100]:
            hits=int(y.iloc[:k].sum()); row.update({f'hits@{k}':hits,f'P@{k}':hits/k,f'R@{k}':hits/n})
        rows.append(row); rankings.append(r)
    pd.DataFrame(rows).to_csv(out/'metrics_AB_final.csv',index=False)
    pd.concat(rankings,ignore_index=True).to_csv(out/'rankings_AB_final.csv',index=False)
    return d, int(d.listed_event.sum())


def localize(hourly,details,mats,ids,origins,destinations,names,out):
    base=hourly[hourly.date.isin(details.date)]
    for channel,col,k in [('flow','od_raw_mean',5),('structure','volume_z_log',3)]:
        peak=base.sort_values(['date',col,'hour'],ascending=[True,False,True]).groupby('date').head(k).copy()
        peak=peak[peak[col]>0].copy(); peak['hour_rank']=peak.groupby('date').cumcount()+1
        peak=peak.merge(details[['date','rank','dominant_channel']],on='date',validate='many_to_one').rename(columns={'rank':'final_daily_rank'})
        peak['channel']=channel; peak['winning_channel']=peak.dominant_channel.isin([channel,'both'])
        records=[]
        for r in tqdm(peak.itertuples(index=False),total=len(peak),desc=f'Localize {channel}'):
            day=(r.date-START).days; obs,hist=matrices_at(mats,ids,day,r.hour-6)
            if channel=='flow':
                score,med,mean,z,mask=flow_cells(obs,hist); clipped=np.minimum(z,CLIP)
                if not np.isclose(score,r.od_raw_mean,atol=1e-12,rtol=1e-12): raise ValueError('Flow reconstruction mismatch')
                flat=np.flatnonzero(mask.ravel()); order=flat[np.lexsort((flat,-z.ravel()[flat],-clipped.ravel()[flat]))[:10]]
            else:
                expected,_,_=ipf(hist.mean(axis=0,dtype=np.float64),obs); js,c=js_parts(expected,obs)
                if not np.isclose(js,r.adjusted_js,atol=1e-12,rtol=1e-12): raise ValueError('Structure reconstruction mismatch')
                flat=c.ravel(); order=np.argpartition(flat,-10)[-10:]; order=order[np.argsort(-flat[order],kind='stable')]
            for j,idx in enumerate(order,1):
                i,l=np.unravel_index(idx,obs.shape); oi,di=int(origins[i]),int(destinations[l])
                rec=dict(date=r.date,hour=r.hour,hour_rank=r.hour_rank,od_rank=j,origin_id=oi,destination_id=di,origin=names[oi],destination=names[di],actual_count=obs[i,l],final_daily_rank=r.final_daily_rank,dominant_channel=r.dominant_channel,channel=channel,winning_channel=r.winning_channel)
                if channel=='flow': rec.update(historical_median=med[i,l],historical_mean=mean[i,l],residual_from_median=obs[i,l]-med[i,l],robust_z=z[i,l],clipped_z=clipped[i,l])
                else:
                    res=obs[i,l]-expected[i,l]; val=max(0.,float(c[i,l])); rec.update(expected_count=expected[i,l],residual=res,absolute_residual=abs(res),js_contribution=val,contribution_pct=100*val/js if js>0 else 0.,direction='increase' if res>0 else 'decrease' if res<0 else 'unchanged',volume_z=r.volume_z,volume_z_log=r.volume_z_log,outside_history_volume_range=r.outside_history_volume_range)
                records.append(rec)
        peak.to_csv(out/f'peak_hours_{channel}.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(records).to_csv(out/f'od_localization_{channel}.csv',index=False,encoding='utf-8-sig')


def verify(details, reference):
    ref=read(reference); c=details.merge(ref[['date','score','rank']],on='date',suffixes=('_new','_ref'),validate='one_to_one')
    if len(c)!=len(details) or len(c)!=len(ref): raise ValueError('Reference coverage differs')
    diff=float((c.score_new-c.score_ref).abs().max()); mismatches=int((c.rank_new!=c.rank_ref).sum())
    result=dict(days=len(c),max_score_difference=diff,rank_mismatches=mismatches,passed=bool(diff<=1e-12 and mismatches==0))
    print('Reference check:',json.dumps(result)); return result


def self_test():
    h=np.array([[10.,0.],[0.,10.]]); o=np.array([[10.,0.],[5.,5.]])
    x,_,err=ipf(h,o); assert err<=TOL and np.allclose(x.sum(0),o.sum(0)) and np.allclose(x.sum(1),o.sum(1)); assert js_parts(o,o)[0]==0
    hist=np.repeat(np.array([[10.,20.],[30.,40.]])[None],8,axis=0)
    assert flow_cells(hist[0],hist)[0]==0
    assert np.isclose(flow_cells(hist[0]+2,hist)[0],np.log1p(np.sort(2/np.sqrt(hist[0]+1)).mean()))
    assert np.isclose(percentile(np.ones(60))[56],.5)
    d=pd.DataFrame({'date':DATES[112:],'flow':np.arange(830),'structure':np.arange(830)[::-1]})
    f=fuse(d); assert len(f)==774 and np.allclose(f.dual_max,f.flow_cal)
    # Future values cannot change prior percentile scores.
    d.loc[d.index[-1],'flow']=-100; assert np.array_equal(f.flow_cal.iloc[:-1],fuse(d).flow_cal.iloc[:-1])
    print('Self-test passed: IPF, JSD, OD robust score, percentile, fusion, past-only calibration.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed',type=Path,default=ROOT/'data/processed')
    p.add_argument('--cache',type=Path,default=ROOT/'outputs/method_b/cache')
    p.add_argument('--out',type=Path,help='Output directory (default: final_standalone or final_replay)')
    p.add_argument('--a',type=Path,default=ROOT/'baseline_out/scores_A_weekday_x_hour.csv')
    p.add_argument('--events',type=Path,default=ROOT/'data/events/events_investigated.csv')
    p.add_argument('--reference',type=Path,help='Optional previous scores_B_final.csv for reproduction check')
    p.add_argument('--replay-channels',type=Path,help='Reproduce daily fusion from saved 830-day channels; no OD recalculation or localization')
    p.add_argument('--rebuild-cache',action='store_true'); p.add_argument('--daily-only',action='store_true'); p.add_argument('--self-test',action='store_true')
    args=p.parse_args(); self_test()
    if args.self_test: return
    args.out=args.out or ROOT/'outputs/method_b'/('final_replay' if args.replay_channels else 'final_standalone')
    args.daily_only=bool(args.daily_only or args.replay_channels)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.daily_only and any((args.out/f'{prefix}_{c}.csv').exists() for c in ['flow','structure'] for prefix in ['od_localization','peak_hours']): raise ValueError('Use a fresh output directory for daily-only mode')
    if args.replay_channels:
        channels=read(args.replay_channels)[['date','flow','structure']]
        core=hourly=None
    else:
        mats,ids,oi,di=open_matrices(args.processed,args.cache,args.rebuild_cache)
        core,raw=calculate_hourly(mats,ids)
        # Reproduce the original CSV stage boundaries, without retaining exploratory models.
        core=roundtrip(core); cal=roundtrip(calibrate_structure(core)); cal['volume_z_log']=np.log1p(cal.volume_z)
        hourly=cal.merge(raw,on=['date','hour'],validate='one_to_one')
        if len(hourly)!=14940: raise ValueError('Expected 14,940 calibrated hours')
        channels=daily_channels(hourly)
        # The original flow daily table was written once; structure daily table twice.
        channels['flow']=roundtrip(channels[['date','flow']]).flow
        channels['structure']=roundtrip(roundtrip(channels[['date','structure']])).structure
    x=fuse(channels); final=rank(x,'dual_max'); details=final.merge(x,on='date',validate='one_to_one')
    result=verify(details,args.reference) if args.reference else None
    if result: (args.out/'reference_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    if result and not result['passed']:
        raise RuntimeError('Reference mismatch. Do not replace original final scores; inspect reference_check.json.')
    n=None
    if args.a.exists() and args.events.exists(): details,n=evaluate(details,args.a,args.events,args.out)
    else: print('Baseline A or event file unavailable; scoring proceeds without evaluation.')
    if not args.daily_only:
        mapping=pd.read_csv(args.processed/'metadata/station_mapping.csv',encoding='utf-8-sig'); names=dict(zip(mapping.station_id,mapping.station))
        localize(hourly,details,mats,ids,oi,di,names,args.out)
    final.to_csv(args.out/'scores_B_final.csv',index=False); final.head(30).to_csv(args.out/'top30_B_final.csv',index=False)
    final[['date']].sort_values('date').to_csv(args.out/'common_dates.csv',index=False); details.to_csv(args.out/'channel_scores_final.csv',index=False)
    if core is not None: core.to_csv(args.out/'hourly_core.csv',index=False); hourly.to_csv(args.out/'hourly_channels.csv',index=False)
    channels.to_csv(args.out/'daily_channels_uncalibrated.csv',index=False)
    cfg=dict(model='Dual Max',formula='max(flow_cal, structure_cal)',flow='od_raw_mean + top5',structure='hybrid_adj_100 + top3',calibration='past-only midrank percentile',window_days=112,min_history_days=56,days=len(x),first_date=str(x.date.min().date()),last_date=str(x.date.max().date()),listed_events=n,tie_break='date ascending',selection='exploratory; not independent test',event_labels_used_in_scoring=False,execution_mode='saved_channel_replay' if args.replay_channels else 'OD_matrix',ipf_fits=len(core) if core is not None else 0,ipf_failures=0 if core is not None else None,flow_localization_complete=not args.daily_only,structure_localization_complete=not args.daily_only,reference_check=result,primary_hours=list(range(6,24)),network_schema_version=1,localization_note='Positive contributing hours only; top ten representative pairs, not exhaustive.')
    (args.out/'final_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8'); print('Done:',args.out)


if __name__=='__main__': main()
