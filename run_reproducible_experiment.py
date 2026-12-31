import sys,json,time,os,platform,hashlib, argparse,importlib.metadata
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
parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,default=ROOT/'Dataset.zip');parser.add_argument('--skip-dedup',action='store_true');args=parser.parse_args()
OUT=ROOT/'audit_outputs'; OUT.mkdir(exist_ok=True)
versions={'Python':platform.python_version(),**{k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','xgboost-cpu','joblib','matplotlib','seaborn']}}
versions['CPU_workers']=6;versions['Random_seed']=42
print('Environment:',versions,flush=True);pd.DataFrame(versions.items(),columns=['Package','Version']).to_csv(OUT/'environment.csv',index=False)
sha=hashlib.sha256(args.dataset.read_bytes()).hexdigest();print('Dataset SHA-256:',sha,flush=True);assert sha=='2bf973d5318637ae0cfbe78b363932e6c996ac47dcbbd8eab14798ae82cb6812' 
SEED=42; N_JOBS=6; START=pd.Timestamp('2012-01-01');END=pd.Timestamp('2016-12-31')
from forecast_pipeline_h7 import *
def build_preprocessor(input_features):
    cats=[v for v in CATEGORICAL if v in input_features]
    nums=[v for v in NUMERIC if v in input_features]
    return ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32),cats),("num","passthrough",nums)],remainder="drop")

def metrics(y,p):
    y=np.asarray(y,dtype=np.float64); p=np.asarray(p,dtype=np.float64)
    denominator=np.abs(y).sum()
    return {"MAE":mean_absolute_error(y,p),"RMSE":np.sqrt(mean_squared_error(y,p)),
            "WAPE_pct":100*np.abs(y-p).sum()/denominator if denominator else np.nan,
            "R2":r2_score(y,p) if len(y)>1 else np.nan,
            "Bias_pct":100*(p-y).sum()/denominator if denominator else np.nan}



TARGETS={"R2":.70,"MAE":5000.,"RMSE":33300.,"WAPE_pct":65.,"Abs_Bias_pct":10.}
FEATURE_SETS={"prior":PRIOR_FEATURES,"extended":FEATURES,"reduced":REDUCED_FEATURES}
xraw=dict(n_estimators=230,max_depth=4,learning_rate=.055,subsample=.85,colsample_bytree=.8,min_child_weight=15,reg_lambda=12,reg_alpha=1)
xtw=dict(n_estimators=200,max_depth=5,learning_rate=.06,subsample=.85,colsample_bytree=.8,min_child_weight=10,reg_lambda=10,objective="reg:tweedie",tweedie_variance_power=1.35)
rprior=dict(n_estimators=35,max_depth=12,min_samples_leaf=10,max_features=.7,max_samples=.7)
rnew=dict(n_estimators=30,max_depth=14,min_samples_leaf=8,max_features=.42,max_samples=.7)
def candidate(label,feature_set,transform,params):
    return dict(label=label,feature_set=feature_set,transform=transform,params=params)
grids={
"XGBoost":[
 candidate("Prior-Tweedie","prior","raw",xtw),
 candidate("Prior-R2-raw","prior","raw",xraw),
 candidate("Extended-raw","extended","raw",xraw),
 candidate("Extended-scaled","extended","scaled",xraw),
 candidate("Extended-Tweedie","extended","raw",dict(xtw,n_estimators=260,learning_rate=.045,reg_lambda=15)),
 candidate("Extended-log1p","extended","log1p",dict(xraw,max_depth=5))],
"Random Forest":[
 candidate("Prior-raw","prior","raw",rprior),
 candidate("Extended-raw","extended","raw",rnew),
 candidate("Extended-scaled","extended","scaled",rnew),
 candidate("Extended-log1p","extended","log1p",rnew)]
}
def build_pipeline(name,cfg):
    params=cfg["params"].copy()
    if name=="XGBoost":
        params.setdefault("objective","reg:squarederror")
        reg=XGBRegressor(tree_method="hist",random_state=SEED,n_jobs=N_JOBS,verbosity=0,**params)
    elif name=="Random Forest":
        reg=RandomForestRegressor(random_state=SEED,n_jobs=N_JOBS,**params)
    else: raise ValueError(name)
    if cfg["transform"]=="log1p":
        reg=TransformedTargetRegressor(regressor=reg,func=np.log1p,inverse_func=np.expm1,check_inverse=False)
    pipe=Pipeline([("preprocess",build_preprocessor(FEATURE_SETS[cfg["feature_set"]])),("select",VarianceThreshold(0.0)),("regressor",reg)])
    return ScaledForecast(pipe,.35) if cfg["transform"]=="scaled" else pipe

def composite(m):
    return .5*m["WAPE_pct"]/TARGETS["WAPE_pct"]+.5*m["RMSE"]/TARGETS["RMSE"]+max(0,abs(m["Bias_pct"])-10)/100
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
        fit_start=time.perf_counter()
        for i in ids:
            t=time.time();pipe=build_pipeline(name,grids[name][i]);pipe.fit(tr[FEATURES],tr.target_7_days);members.append(pipe)
            print(label,name,i,'fit',time.time()-t,flush=True)
        model=CalibratedForecast(members,[.8,.2],1.)
        fit_time=time.perf_counter()-fit_start
        infer_start=time.perf_counter()
        model_map[name]=model
        preds[name]=np.maximum(model.predict(te[FEATURES]),0)
        timing.append({'Data':label,'Model':name,'Fit_seconds':fit_time,'Inference_seconds':time.perf_counter()-infer_start,'N':len(te)})
        for i,member in zip(ids,members):
            preds[f'{name} member {i}']=np.maximum(member.predict(te[FEATURES]),0)
        for i,member in zip(ids,members):
            p=member.pipeline if isinstance(member,ScaledForecast) else member
            counts.append({'Data':label,'Model':name,'Config':i,'Input_features':len(FEATURE_SETS[grids[name][i]['feature_set']]),'Encoded':len(p.named_steps['preprocess'].get_feature_names_out()),'Selected':int(p.named_steps['select'].get_support().sum())})
        print(label,name,metrics(preds.target_7_days,preds[name]),flush=True)
    preds.to_csv(OUT/f'predictions_{label}.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/f'encoding_{label}.csv',index=False)
    return preds,model_map
timing=[]
print('start',flush=True)
daily,features,audit=prepare(raw); print('panel',features.shape,flush=True)
# Refit the exact FINAL-selected models, without re-selection; prior local RF artifact same config, but use same run fresh where feasible.
pred,trained=refit(features,'retained')
model_names=['Seasonal Naive','Moving Average','TSB','XGBoost','Random Forest']
table,p_tuned=tune_tsb(daily,features,KEYS,metrics)
table.to_csv(OUT/'tsb_tuning.csv',index=False)
pred=pred.merge(p_tuned,on=keys,validate='one_to_one')
pred.to_csv(OUT/'predictions_retained.csv',index=False)
models=model_names+['TSB tuned']
pd.DataFrame([{'Model':m,**metrics(pred.target_7_days,pred[m])} for m in models]).to_csv(OUT/'reproduction_metrics.csv',index=False)
from verify_bootstrap_baselines import PAIRS, aggregate_weekly
paired_block_bootstrap(pred,PAIRS).to_csv(OUT/'bootstrap.csv',index=False)
aggregate_weekly(pred).to_csv(OUT/'bootstrap_weekly_sums.csv',index=False)
scaled_errors(pred,daily,KEYS,models)[0].to_csv(OUT/'scaled_errors.csv',index=False)
grouped_audit(pred,models,metrics).to_csv(OUT/'grouped_metrics.csv',index=False)
# Component analysis on the same fixed cohort and original-unit outputs.
raw_col='XGBoost member 1'; log_col='XGBoost member 5'
np.testing.assert_allclose(pred.XGBoost,.8*pred[raw_col]+.2*pred[log_col],rtol=2e-6,atol=0.003)
# Check exact historical values to ensure that component findings concern the manuscript's run.
if (ROOT/'audit_results/reproduction_metrics.csv').is_file():
    old=pd.read_csv(ROOT/'audit_results/reproduction_metrics.csv').set_index('Model')
    new=pd.read_csv(OUT/'reproduction_metrics.csv').set_index('Model')
    np.testing.assert_allclose(new.loc[old.index,'WAPE_pct'],old.WAPE_pct,rtol=2e-6,atol=.0002)
zero=pred.target_7_days.eq(0); band=zero & pred.XGBoost.between(150,200)
comp=[]
for label,mask in [('All eligible',np.ones(len(pred),dtype=bool)),('Zero actual',zero),('Zero actual; blend 150-200',band)]:
    for m in [raw_col,log_col,'XGBoost']:
        v=pred.loc[mask,m]
        comp.append({'Cohort':label,'N':len(v),'Component':m,'Min':v.min(),'P25':v.quantile(.25),'Median':v.median(),'P75':v.quantile(.75),'Max':v.max(),'Mean':v.mean(),'N_150_200':v.between(150,200).sum(),'N_zero':v.eq(0).sum()})
    wraw=.8*pred.loc[mask,raw_col]; wlog=.2*pred.loc[mask,log_col]; total=pred.loc[mask,'XGBoost']
    comp.append({'Cohort':label,'N':mask.sum(),'Component':'Weighted raw share','Mean':wraw.sum()/total.sum(),'Median':(wraw/total.replace(0,np.nan)).median()})
pd.DataFrame(comp).to_csv(OUT/'component_diagnostics.csv',index=False)
pd.DataFrame([{'Component':m,**metrics(pred.target_7_days,pred[m])} for m in [raw_col,log_col,'Random Forest member 2','Random Forest member 3']]).to_csv(OUT/'component_metrics.csv',index=False)
q=pred.merge(weekly_scales(daily,KEYS),on=KEYS,validate='many_to_one',how='left')
q=q[q.MASE_scale.gt(0)&q.RMSSE_scale.gt(0)]
b=q.target_7_days.eq(0)&q.XGBoost.between(150,200)
c=[]
for m in [raw_col,log_col,'XGBoost','Random Forest']:
    err=(q[m]-q.target_7_days).abs()/q.MASE_scale
    c.append({'Model':m,'MASE':err.mean(),'RMSSE':np.sqrt(((q[m]-q.target_7_days)**2/q.RMSSE_scale).mean()),'Band_n':int(b.sum()),'Band_scaled_error_share_pct':100*err[b].sum()/err.sum()})
pd.DataFrame(c).to_csv(OUT/'component_scaled_errors.csv',index=False)
print(pd.DataFrame(comp).to_string(index=False),flush=True)
print(pd.DataFrame(c).to_string(index=False),flush=True)
pd.DataFrame(timing).to_csv(OUT/'timing.csv',index=False)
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
if args.skip_dedup: sys.exit(0)
# Duplicate sensitivity: fixed configurations; no new model selection.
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
pd.DataFrame(timing).to_csv(OUT/'timing.csv',index=False)
print('all audits done',flush=True)
