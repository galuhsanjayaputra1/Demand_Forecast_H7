# Reviewer-requested audit: uses ORIGINAL FINAL split and pre-test selected members.
# Run only after the FINAL notebook has completed its modeling cells.
from pathlib import Path
import itertools, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def paired_block_bootstrap(pred, pairs, n_rep=2000, block=4, seed=42):
    """Relative WAPE differences in percentage points; week blocks retain cross-series dependence."""
    frame=pred.copy()
    model_list=list(dict.fromkeys(m for pair in pairs for m in pair))
    for model in model_list:
        frame['ae_'+model]=(frame[model]-frame.target_7_days).abs()
    w=frame.groupby('Origin',sort=True)[['target_7_days']+['ae_'+m for m in model_list]].sum().to_numpy(float)
    n=len(w); assert n>=block
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(n_rep,int(np.ceil(n/block))))
    indices=(starts[:,:,None]+np.arange(block)).reshape(n_rep,-1)[:,:n]
    draws=w[indices].sum(1); obs=w.sum(0); valid=draws[:,0]>0
    rows=[]
    for a,b in pairs:
        i,j=model_list.index(a)+1,model_list.index(b)+1
        ds=100*(draws[valid,i]-draws[valid,j])/draws[valid,0]
        rows.append({'Model':a,'Benchmark':b,'Delta_WAPE_pp':100*(obs[i]-obs[j])/obs[0],
            'CI_low':np.quantile(ds,.025),'CI_high':np.quantile(ds,.975),
            'Weeks':n,'Block_weeks':block,'Replicates':len(ds)})
    return pd.DataFrame(rows)

def weekly_scales(daily, keys, cutoff='2015-12-31'):
    """Adjacent complete calendar weeks, training history only, no pre-observation zeros."""
    cutoff=pd.Timestamp(cutoff); last_sun=cutoff-pd.Timedelta(days=(cutoff.dayofweek-6)%7)
    rows=[]
    for key,g in daily[daily.Date.le(last_sun)].groupby(keys,sort=False,observed=True):
        first=g.Date.min()
        first_mon=first+pd.Timedelta(days=(-first.dayofweek)%7)
        if first_mon+pd.Timedelta(days=13)>last_sun: continue
        end=pd.date_range(first_mon+pd.Timedelta(days=6),last_sun,freq='W-SUN')
        week_end=g.Date+pd.to_timedelta(6-g.Date.dt.dayofweek,unit='D')
        totals=g.groupby(week_end).Demand.sum().reindex(end,fill_value=0).to_numpy(float)
        delta=np.diff(totals)
        rows.append(dict(zip(keys,key),MASE_scale=np.abs(delta).mean(),RMSSE_scale=np.square(delta).mean(),Training_differences=len(delta)))
    return pd.DataFrame(rows)

def scaled_errors(pred,daily,keys,models):
    s=weekly_scales(daily,keys)
    p=pred.merge(s,on=keys,how='left',validate='many_to_one')
    ok=p.MASE_scale.gt(0)&p.RMSSE_scale.gt(0)
    q=p[ok]; rows=[]
    for m in models:
        e=q[m]-q.target_7_days
        rows.append({'Model':m,'MASE':(e.abs()/q.MASE_scale).mean(),
              'RMSSE':np.sqrt((e.pow(2)/q.RMSSE_scale).mean()),'Eligible_rows':len(q),
              'Excluded_rows':len(p)-len(q),'Coverage_pct':100*len(q)/len(p)})
    return pd.DataFrame(rows),s

def tune_tsb(daily,panel,keys,metrics,alphas=(.05,.10,.20,.30,.50)):
    """Same daily TSB-style initialization as FINAL; tune on 2015 H2 WAPE only."""
    val=panel[panel.Origin.ge('2015-07-01')&panel.Target_End.le('2015-12-31')]
    test=panel[panel.Origin.ge('2016-01-01')&panel.Target_End.le('2016-12-31')]
    both=pd.concat([val,test]); cols=[*keys,'Origin']
    combos=list(itertools.product(alphas,repeat=2))
    parts=[]
    wanted={k:g.Origin.to_numpy() for k,g in both.groupby(keys,sort=False,observed=True)}
    for key,g in daily.groupby(keys,sort=False,observed=True):
        if key not in wanted: continue
        origin=pd.DatetimeIndex(wanted[key])
        first=g.Date.min(); end=origin.max()
        g=g[g.Date.le(end)]
        a=np.zeros((end-first).days+1)
        a[(g.Date-first).dt.days.to_numpy()]=g.Demand
        ix=(origin-first).days.to_numpy()
        pos=(a>0).astype(float)
        prob={x:pd.Series(pos).ewm(alpha=x,adjust=False).mean().to_numpy()[ix] for x in alphas}
        size={x:pd.Series(np.where(pos>0,a,np.nan)).ewm(alpha=x,adjust=False,ignore_na=True).mean().fillna(0).to_numpy()[ix] for x in alphas}
        parts.append(pd.DataFrame({**dict(zip(keys,key)),'Origin':origin,
            **{f'tsb_{i}':7*prob[b]*size[a] for i,(a,b) in enumerate(combos)}}))
    scores=both[cols+['target_7_days','baseline_tsb']].merge(pd.concat(parts,ignore_index=True),on=cols,validate='one_to_one')
    assert len(scores)==len(both)
    np.testing.assert_allclose(scores['tsb_'+str(combos.index((.1,.1)))],scores.baseline_tsb,rtol=1e-6,atol=.02)
    v=scores[scores.Origin.lt('2016-01-01')]
    rows=[{'alpha_size':a,'beta_occurrence':b,**metrics(v.target_7_days,v[f'tsb_{i}'])} for i,(a,b) in enumerate(combos)]
    table=pd.DataFrame(rows).sort_values(['WAPE_pct','RMSE','alpha_size','beta_occurrence']).reset_index(drop=True)
    best=table.iloc[0]; i=combos.index((best.alpha_size,best.beta_occurrence))
    preds=scores.loc[scores.Origin.ge('2016-01-01'),cols+['tsb_'+str(i)]].rename(columns={'tsb_'+str(i):'TSB tuned'})
    return table,preds

def grouped_audit(pred,models,metrics):
    g=pred.copy()
    g['Activity']=pd.cut(g.positive_days_28,[-1,2,10,28],labels=['0–2','3–10','11–28'])
    rows=[]
    for group in ['Warehouse','Activity']:
        for label,p in g.groupby(group,observed=True):
            for model in models:
                m=metrics(p.target_7_days,p[model])
                rows.append({'Group':group,'Level':str(label),'Model':model,'N':len(p),
                             **m,'Bias_units':(p[model]-p.target_7_days).mean()})
    return pd.DataFrame(rows)
