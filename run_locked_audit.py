import sys,json,time,os
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,seaborn as sns
from sklearn.compose import ColumnTransformer,TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.feature_selection import VarianceThreshold
import xgboost,sklearn,joblib
from xgboost import XGBRegressor
from audit_methods import *
ROOT=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,default=ROOT/'Dataset.zip');args=parser.parse_args()
OUT=ROOT/'audit_outputs'; OUT.mkdir(exist_ok=True)
nb=json.load(open(ROOT/'CRISP_DM_XGBoost_RandomForest_H7_FINAL_Audit_Reviewer.ipynb'))
def source(i):return ''.join(nb['cells'][i]['source'])
SEED=42; N_JOBS=6; START=pd.Timestamp('2012-01-01');END=pd.Timestamp('2016-12-31')
# Load exact module from FINAL (not its older artifact).
s=source(12).split("MODULE_SOURCE = r'''",1)[1].split("'''\nmodule_path",1)[0]
Path(__file__).with_name('forecast_pipeline_h7.py').write_text(s)
from forecast_pipeline_h7 import *
exec(source(70).split('print(')[0]);exec(source(81))
raw=read_dataset(args.dataset)
keys=KEYS+['Origin']
def prepare(raw_data):
    clean,audit=parse_dataset(raw_data)
    daily=aggregate_daily(clean[clean.Date.between(START,END)])
    features=make_features(daily,weekly_origin_dates(START,END),END,True)
    return daily,features,audit
def split(f):
    tr=f[f.Target_End.lt('2016-01-01')]; te=f[f.Origin.ge('2016-01-01')&f.Target_End.le(END)]
    return tr,te
def refit(f,label):
    tr,te=split(f); preds=te[keys+['Target_Start','Target_End','target_7_days','positive_days_28']].copy()
    for name,col in [('Seasonal Naive','baseline_seasonal'),('Moving Average','baseline_ma'),('TSB','baseline_tsb')]:preds[name]=te[col].to_numpy()
    model_map={}; counts=[]
    for name,ids in [('XGBoost',[1,5]),('Random Forest',[2,3])]:
        members=[]
        for i in ids:
            t=time.time();pipe=build_pipeline(name,grids[name][i]);pipe.fit(tr[FEATURES],tr.target_7_days);members.append(pipe)
            print(label,name,i,'fit',time.time()-t,flush=True)
        model=CalibratedForecast(members,[.8,.2],1.)
        model_map[name]=model
        preds[name]=np.maximum(model.predict(te[FEATURES]),0)
        for i,member in zip(ids,members):
            p=member.pipeline if isinstance(member,ScaledForecast) else member
            counts.append({'Data':label,'Model':name,'Config':i,'Input_features':len(FEATURE_SETS[grids[name][i]['feature_set']]),'Encoded':len(p.named_steps['preprocess'].get_feature_names_out()),'Selected':int(p.named_steps['select'].get_support().sum())})
        print(label,name,metrics(preds.target_7_days,preds[name]),flush=True)
    preds.to_csv(OUT/f'predictions_{label}.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/f'encoding_{label}.csv',index=False)
    return preds,model_map
print('start',flush=True)
daily,features,audit=prepare(raw); print('panel',features.shape,flush=True)
# Refit the exact FINAL-selected models, without re-selection; prior local RF artifact same config, but use same run fresh where feasible.
pred,trained=refit(features,'retained')
joblib.dump(trained,OUT/'locked_refit_models.joblib',compress=3)
model_names=['Seasonal Naive','Moving Average','TSB','XGBoost','Random Forest']
table,p_tuned=tune_tsb(daily,features,KEYS,metrics)
table.to_csv(OUT/'tsb_tuning.csv',index=False)
pred=pred.merge(p_tuned,on=keys,validate='one_to_one')
pred.to_csv(OUT/'predictions_retained.csv',index=False)
models=model_names+['TSB tuned']
pd.DataFrame([{'Model':m,**metrics(pred.target_7_days,pred[m])} for m in models]).to_csv(OUT/'reproduction_metrics.csv',index=False)
paired_block_bootstrap(pred,[(m,b) for m in ['XGBoost','Random Forest'] for b in ['TSB','TSB tuned']]+[('XGBoost','Random Forest')]).to_csv(OUT/'bootstrap.csv',index=False)
scaled_errors(pred,daily,KEYS,models)[0].to_csv(OUT/'scaled_errors.csv',index=False)
grouped_audit(pred,models,metrics).to_csv(OUT/'grouped_metrics.csv',index=False)
print('audit baseline complete',flush=True)
# feature checks at 4 separate dates
checks=[]
features_cols=list(dict.fromkeys(KEYS+FEATURES+['Origin']))
for date in ['2014-06-22','2015-06-21','2015-12-20','2016-12-18']:
    o=pd.Timestamp(date); a=features.loc[features.Origin.eq(o),features_cols].reset_index(drop=True)
    b=make_features(daily[daily.Date.le(o)],[o],o,False)[features_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-6,atol=1e-5)
    checks.append({'Origin':date,'Eligible_pairs':len(a),'Features':len(FEATURES),'Status':'PASS'})
    print('leakage',date,len(a),flush=True)
pd.DataFrame(checks).to_csv(OUT/'leakage.csv',index=False)
# Duplicate sensitivity: fixed FINAL configurations; no new model selection.
df2=raw.drop_duplicates(); daily2,features2,audit2=prepare(df2)
print('dedup',len(raw),len(df2),features2.shape,flush=True)
p2,_=refit(features2,'deduplicated')
# Keep the fixed original TSB and both ML blends. Report original and altered targets over matched keys as well.
common=pred.merge(p2,on=keys,suffixes=('_retained','_deduplicated'),validate='one_to_one')
rows=[]
for label,df in [('Retained',pred),('Deduplicated',p2)]:
    for m in ['TSB','XGBoost','Random Forest']:
        rows.append({'Scenario':label,'Cohort':'all eligible','Model':m,'N':len(df),'Actual_units':df.target_7_days.sum(),**metrics(df.target_7_days,df[m])})
for lbl in ['retained','deduplicated']:
    for m in ['TSB','XGBoost','Random Forest']:
        y=common['target_7_days_'+lbl]; p=common[m+'_'+lbl]
        rows.append({'Scenario':lbl.title(),'Cohort':'common keys','Model':m,'N':len(common),'Actual_units':y.sum(),**metrics(y,p)})
pd.DataFrame(rows).to_csv(OUT/'duplicate_sensitivity.csv',index=False)
pd.DataFrame([{'Scenario':'Retained','Raw_rows':len(raw),'Valid_rows':audit['valid_rows'],'Panel_rows':len(features)},{'Scenario':'Deduplicated','Raw_rows':len(df2),'Valid_rows':audit2['valid_rows'],'Panel_rows':len(features2)}]).to_csv(OUT/'duplicate_counts.csv',index=False)
print('all audits done',flush=True)
