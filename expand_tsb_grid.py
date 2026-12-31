"""Retrospective TSB extension; same preprocessing, eligibility, forecast and splits.
Select on H2 2015 only, retain fixed XGB/RF weekly error sums from prior refit.
No machine-learning model is retrained; verify existing panel and old baseline first.
"""
from pathlib import Path
import argparse,hashlib,itertools,platform,json
import numpy as np
import pandas as pd
from forecast_pipeline_h7 import read_dataset,parse_dataset,aggregate_daily,KEYS,MIN_HISTORY,ACTIVE_WINDOW,HORIZON
from audit_methods import weekly_scales,scaled_errors,grouped_audit
from verify_bootstrap_baselines import compare_weekly
from sklearn.metrics import r2_score
GRID=(.001,.0025,.005,.01,.015,.02,.025,.03,.04,.05,.075,.10,.20,.30,.50)
OLD=(.05,.10,.20,.30,.50)
START=pd.Timestamp('2012-01-01'); END=pd.Timestamp('2016-12-31')
SHA='2bf973d5318637ae0cfbe78b363932e6c996ac47dcbbd8eab14798ae82cb6812'
def metrics(y,p):
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float); e=p-y
    return {'MAE':np.abs(e).mean(),'RMSE':np.sqrt(np.mean(e**2)),'WAPE_pct':100*np.abs(e).sum()/y.sum(),'R2':r2_score(y,p),'Bias_pct':100*e.sum()/y.sum()}
def run(dataset,out):
    root=Path(__file__).resolve().parent; old=root/'audit_results'
    out.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==SHA
    raw=read_dataset(dataset); clean,audit=parse_dataset(raw)
    daily=aggregate_daily(clean[clean.Date.between(START,END)])
    del raw,clean
    combos=list(itertools.product(GRID,repeat=2)); a_idx,b_idx=np.array([(GRID.index(a),GRID.index(b)) for a,b in combos]).T
    origins=pd.date_range(START,END-pd.Timedelta(days=7),freq='W-SUN')
    val_n=0; val_sum=0.; val_y2=0.; ae=np.zeros(len(combos)); se=ae.copy(); es=ae.copy()
    v_cache=[]; counts_panel=0
    for key,g in daily.groupby(KEYS,sort=False,observed=True):
        first=g.Date.min(); n=(END-first).days+1
        arr=np.zeros(n); arr[(g.Date-first).dt.days.to_numpy()]=g.Demand.to_numpy()
        pos=(arr>0).astype(int); c=np.r_[0.,np.cumsum(arr)]; cp=np.r_[0,np.cumsum(pos)]
        ix=(origins[origins>=first+pd.Timedelta(days=MIN_HISTORY)]-first).days.to_numpy()
        ix=ix[(cp[ix+1]-cp[np.maximum(ix+1-ACTIVE_WINDOW,0)])>0]
        dates=first+pd.to_timedelta(ix,unit='D'); counts_panel+=len(ix)
        y=(c[ix+8]-c[ix+1]).astype('float32').astype(float)
        v=(dates>=pd.Timestamp('2015-07-01')) & (dates+pd.Timedelta(days=7)<=pd.Timestamp('2015-12-31'))
        t=dates>=pd.Timestamp('2016-01-01')
        if not (v.any() or t.any()): continue
        # Generate validation predictions only for grid scoring. Test is held until selection.
        if v.any():
            vi=ix[v]; p=np.array([pd.Series(pos[:vi.max()+1]).ewm(alpha=b,adjust=False).mean().to_numpy()[vi] for b in GRID])
            s=np.array([pd.Series(np.where(pos[:vi.max()+1]>0,arr[:vi.max()+1],np.nan)).ewm(alpha=a,adjust=False,ignore_na=True).mean().fillna(0).to_numpy()[vi] for a in GRID])
            err=7*s[a_idx]*p[b_idx]-y[v]
            ae+=np.abs(err).sum(axis=1); se+=(err**2).sum(axis=1); es+=err.sum(axis=1)
            val_n+=v.sum(); val_sum+=y[v].sum(); val_y2+=(y[v]**2).sum()
        if t.any(): v_cache.append((key,arr,pos,dates[t],ix[t],y[t],cp))
    assert counts_panel==639883 and val_n==67277,(counts_panel,val_n)
    table=pd.DataFrame({'alpha_size':[a for a,b in combos],'beta_occurrence':[b for a,b in combos],'MAE':ae/val_n,'RMSE':np.sqrt(se/val_n),'WAPE_pct':100*ae/val_sum,'R2':1-se/(val_y2-val_sum**2/val_n),'Bias_pct':100*es/val_sum}).sort_values(['WAPE_pct','RMSE','alpha_size','beta_occurrence']).reset_index(drop=True)
    # Reproduce all 25 published validation configurations before accepting expansion.
    reference=pd.read_csv(old/'tsb_tuning.csv')
    check=reference.merge(table,on=['alpha_size','beta_occurrence'],suffixes=('_old','_new'),validate='one_to_one')
    assert len(check)==25
    for m in ['MAE','RMSE','WAPE_pct','R2','Bias_pct']: np.testing.assert_allclose(check[m+'_old'],check[m+'_new'],rtol=1e-9,atol=1e-7)
    table.to_csv(out/'tsb_expanded_validation.csv',index=False)
    a,b=table.loc[0,['alpha_size','beta_occurrence']]
    print('Validation selected',table.head(10).to_string(index=False),flush=True)
    parts=[]
    for key,arr,pos,dates,ix,y,cp in v_cache:
        p={}
        for A,B,name in [(a,b,'TSB expanded'),(.05,.05,'TSB tuned'),(.1,.1,'TSB')]:
            prob=pd.Series(pos).ewm(alpha=B,adjust=False).mean().to_numpy()[ix]
            size=pd.Series(np.where(pos>0,arr,np.nan)).ewm(alpha=A,adjust=False,ignore_na=True).mean().fillna(0).to_numpy()[ix]
            p[name]=7*prob*size
            if name=='TSB':p[name]=p[name].astype('float32').astype(float)
        parts.append(pd.DataFrame({**dict(zip(KEYS,key)),'Origin':dates,'target_7_days':y,'positive_days_28':cp[ix+1]-cp[ix+1-28],**p}))
    test=pd.concat(parts,ignore_index=True)
    assert len(test)==133475 and test.Origin.nunique()==51
    # Same dated aggregate targets, fixed and old tuned absolute errors.
    w=pd.read_csv(old/'bootstrap_weekly_sums.csv',parse_dates=['Origin']).sort_values('Origin').reset_index(drop=True)
    for name in ['TSB','TSB tuned','TSB expanded']:test['ae_'+name]=(test[name]-test.target_7_days).abs()
    new=test.groupby('Origin',sort=True)[['target_7_days','ae_TSB','ae_TSB tuned','ae_TSB expanded']].sum().reset_index()
    assert w.Origin.equals(new.Origin)
    for col in ['target_7_days','ae_TSB','ae_TSB tuned']:np.testing.assert_allclose(w[col],new[col],rtol=1e-7,atol=.2)
    # Retain original ML errors, replace only tuned TSB column in a copy.
    w['ae_TSB expanded']=new['ae_TSB expanded']; w.to_csv(out/'bootstrap_weekly_sums_expanded.csv',index=False)
    wb=w.copy(); wb['ae_TSB tuned']=wb['ae_TSB expanded']
    boot=compare_weekly(wb).replace({'TSB tuned':'TSB expanded'})
    boot.to_csv(out/'bootstrap_expanded.csv',index=False)
    scores=pd.DataFrame([{'Model':m,**metrics(test.target_7_days,test[m])} for m in ['TSB','TSB tuned','TSB expanded']]);scores.to_csv(out/'tsb_expanded_test_metrics.csv',index=False)
    scales,_=scaled_errors(test,daily,KEYS,['TSB','TSB tuned','TSB expanded']);scales.to_csv(out/'tsb_expanded_scaled_errors.csv',index=False)
    groups=grouped_audit(test,['TSB','TSB tuned','TSB expanded'],metrics);groups.to_csv(out/'tsb_expanded_grouped_metrics.csv',index=False)
    # Validate weekly pattern dataset against supplied diagnostics independently.
    early=daily[daily.Date.le('2014-12-31')]; rows=[]
    for key,g in early.groupby(KEYS,sort=False,observed=True):
        first=g.Date.min(); first_mon=first+pd.Timedelta(days=(-first.dayofweek)%7)
        ends=pd.date_range(first_mon+pd.Timedelta(days=6),'2014-12-28',freq='W-SUN')
        week_end=g.Date+pd.to_timedelta(6-g.Date.dt.dayofweek,unit='D')
        totals=g.groupby(week_end).Demand.sum().reindex(ends,fill_value=0).to_numpy(float); positive=totals[totals>0]
        adi=len(totals)/len(positive) if len(positive) else np.nan; cv2=(positive.std(ddof=1)/positive.mean())**2 if len(positive)>1 else np.nan
        pattern='Insufficient' if len(positive)<2 else ('Lumpy' if adi>=1.32 and cv2>=.49 else 'Intermittent' if adi>=1.32 else 'Erratic' if cv2>=.49 else 'Smooth')
        rows.append(dict(zip(KEYS,key),Complete_weeks=len(totals),Positive_weeks=len(positive),ADI_weeks=adi,CV2=cv2,Pattern=pattern))
    pat=pd.DataFrame(rows); pat.to_csv(out/'weekly_patterns_recomputed.csv',index=False)
    pat.Pattern.value_counts().to_csv(out/'weekly_pattern_counts_recomputed.csv')
    runinfo={'dataset_sha256':SHA,'dataset_audit':audit,'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'grid':GRID,'grid_size':len(combos),'panel_n':counts_panel,'validation_n':int(val_n),'test_n':len(test),'weeks':51,'best_alpha_size':float(a),'best_beta_occurrence':float(b),'old_grid_match':True,'old_weekly_error_sums_match':True,'ml_refit_performed':False}
    (out/'tsb_expanded_run.json').write_text(json.dumps(runinfo,indent=2,default=str))
    print(scores.to_string(index=False),scales.to_string(index=False),boot.to_string(index=False),groups[groups.Model.eq('TSB expanded')].to_string(index=False),pat.Pattern.value_counts().to_dict(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('audit_results'));args=p.parse_args();run(args.dataset,args.out)
