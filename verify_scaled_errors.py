"""Independent dense-week denominator check and sensitivity; no model fitting or test tuning."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from forecast_pipeline_h7 import KEYS,read_dataset,parse_dataset,aggregate_daily
from audit_methods import weekly_scales
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=Path('Dataset.zip'))
    parser.add_argument('--predictions',type=Path,default=Path('audit_outputs/predictions_retained.csv'))
    parser.add_argument('--out',type=Path,default=Path('audit_outputs'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    raw=read_dataset(args.dataset); clean,_=parse_dataset(raw)
    daily=aggregate_daily(clean[clean.Date.between('2012-01-01','2016-12-31')])
    pred=pd.read_csv(args.predictions)
    train=daily.loc[daily.Date.le('2015-12-27')].copy()
    train['week']=train.Date.dt.to_period('W-SUN').dt.end_time.dt.normalize()
    wide=train.groupby(KEYS+['week'],observed=True).Demand.sum().unstack('week').fillna(0)
    weeks=pd.date_range('2012-01-08','2015-12-27',freq='W-SUN')
    wide=wide.reindex(columns=weeks,fill_value=0)
    first=train.groupby(KEYS,observed=True).Date.min().reindex(wide.index)
    first_complete=first+pd.to_timedelta((-first.dt.dayofweek)%7+6,unit='D')
    valid=weeks.to_numpy()[None,:]>=first_complete.to_numpy()[:,None]
    deltas=np.where(valid[:,1:]&valid[:,:-1],np.diff(wide.to_numpy(float),axis=1),np.nan)
    cnt=np.isfinite(deltas).sum(axis=1)
    s=wide.index.to_frame(index=False)
    s['MASE_scale']=np.divide(np.nansum(abs(deltas),axis=1),cnt,out=np.full(len(cnt),np.nan),where=cnt>0)
    s['RMSSE_scale']=np.divide(np.nansum(deltas**2,axis=1),cnt,out=np.full(len(cnt),np.nan),where=cnt>0)
    s['Training_differences']=cnt
    verify=weekly_scales(daily,KEYS).merge(s,on=KEYS,validate='one_to_one',suffixes=('_original','_independent'))
    for col in ['MASE_scale','RMSSE_scale','Training_differences']:
        np.testing.assert_allclose(verify[col+'_original'],verify[col+'_independent'],rtol=1e-12,atol=1e-12)
    q=pred.merge(s,on=KEYS,how='left',validate='many_to_one')
    v=q[(q.MASE_scale>0)&(q.RMSSE_scale>0)].copy()
    models=['Seasonal Naive','Moving Average','TSB','XGBoost','Random Forest','TSB tuned']
    rows=[]
    for m in models:
        e=(v[m]-v.target_7_days).abs(); rows.append({'Model':m,'MASE':(e/v.MASE_scale).mean(),'RMSSE':np.sqrt((e**2/v.RMSSE_scale).mean()),'Eligible_rows':len(v),'Excluded_rows':len(q)-len(v),'Matched_training_scales':len(verify)})
    pd.DataFrame(rows).to_csv(args.out/'scaled_errors_independent.csv',index=False)
    v['xgb_ase']=(v.XGBoost-v.target_7_days).abs()/v.MASE_scale
    v['rf_ase']=(v['Random Forest']-v.target_7_days).abs()/v.MASE_scale
    sensitivity=[]
    for threshold in [.1,1,5,10,20,50,100]:
        small=v.MASE_scale.lt(threshold); kept=v[~small]
        sensitivity.append({'Threshold_units':threshold,'Min_positive_scale':v.MASE_scale.min(),'Excluded_positive_scale_rows':int(small.sum()),'Excluded_pct_of_positive_rows':100*small.mean(),'XGB_scaled_error_share_pct':100*v.loc[small,'xgb_ase'].sum()/v.xgb_ase.sum(),'XGB_MASE_sensitivity':kept.xgb_ase.mean(),'RF_MASE_sensitivity':kept.rf_ase.mean()})
    pd.DataFrame(sensitivity).to_csv(args.out/'mase_sensitivity.csv',index=False)
    low=pred[pred.positive_days_28.le(2)]
    assert low.target_7_days.sum()>0
    rows=[{'Model':m,'N':len(low),'Actual_units':low.target_7_days.sum(),'WAPE_pct':100*(low[m]-low.target_7_days).abs().sum()/low.target_7_days.sum()} for m in models]
    rows.append({'Model':'Zero forecast','N':len(low),'Actual_units':low.target_7_days.sum(),'WAPE_pct':100.})
    pd.DataFrame(rows).to_csv(args.out/'low_activity_zero_benchmark.csv',index=False)
    print('Verified',len(verify),'training scales,',len(v),'eligible scaled observations; results:',args.out)
if __name__=='__main__':main()
