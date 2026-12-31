"""Recompute the nine WAPE intervals in Table IX from weekly aggregates or refit predictions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from audit_methods import paired_block_bootstrap
PAIRS = [(m,b) for m in ['XGBoost','Random Forest']
         for b in ['Seasonal Naive','Moving Average','TSB','TSB tuned']]+[('XGBoost','Random Forest')]
MODELS=list(dict.fromkeys(m for pair in PAIRS for m in pair))
COLS=['target_7_days']+['ae_'+m for m in MODELS]
def aggregate_weekly(pred):
    assert len(pred)==133475 and pred.Origin.nunique()==51
    f=pred[['Origin','target_7_days']+MODELS].copy()
    for m in MODELS: f['ae_'+m]=(f[m]-f.target_7_days).abs()
    return f.groupby('Origin',sort=True)[COLS].sum().reset_index()
def compare_weekly(weekly, n_rep=2000, block=4, seed=42):
    w=weekly.sort_values('Origin')[COLS].to_numpy(float)
    n=len(w); assert n==51
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(n_rep,int(np.ceil(n/block))))
    indices=(starts[:,:,None]+np.arange(block)).reshape(n_rep,-1)[:,:n]
    draws=w[indices].sum(1); obs=w.sum(0); valid=draws[:,0]>0
    rows=[]
    for a,b in PAIRS:
        i,j=MODELS.index(a)+1,MODELS.index(b)+1
        ds=100*(draws[valid,i]-draws[valid,j])/draws[valid,0]
        rows.append({'Model':a,'Benchmark':b,'Delta_WAPE_pp':100*(obs[i]-obs[j])/obs[0],
                     'CI_low':np.quantile(ds,.025),'CI_high':np.quantile(ds,.975),'Weeks':n,
                     'Block_weeks':block,'Replicates':len(ds)})
    return pd.DataFrame(rows)
def verify(prediction_file=None,out=Path('audit_outputs'),weekly_file=Path('audit_results/bootstrap_weekly_sums.csv')):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if prediction_file:
        pred=pd.read_csv(prediction_file)
        weekly=aggregate_weekly(pred)
        result=compare_weekly(weekly)
        pd.testing.assert_frame_equal(result,paired_block_bootstrap(pred,PAIRS),check_exact=False,atol=1e-10,rtol=1e-10)
        weekly.to_csv(out/'bootstrap_weekly_sums.csv',index=False)
        print('Row-level forecast vs aggregated-week calculation: PASS (133,475 rows).')
    else:
        weekly=pd.read_csv(weekly_file)
        result=compare_weekly(weekly)
        print('Calculated from the 51 weekly sums supplied with the release.')
    result.to_csv(out/'bootstrap.csv',index=False)
    print(result.to_string(index=False))
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path)
    parser.add_argument('--weekly',type=Path,default=Path('audit_results/bootstrap_weekly_sums.csv'))
    parser.add_argument('--out',type=Path,default=Path('audit_outputs'))
    args=parser.parse_args()
    verify(args.predictions,args.out,args.weekly)
