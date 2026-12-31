from pathlib import Path
import sys,hashlib,json,platform,argparse
import pandas as pd,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer,TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.feature_selection import VarianceThreshold
from xgboost import XGBRegressor
import xgboost,sklearn
parser=argparse.ArgumentParser(description="Weekly demand classification and raw XGBoost leaf-vector diagnostic")
parser.add_argument("--release-dir", required=True, type=Path, help="Extracted H7-repro-20261231 folder")
parser.add_argument("--dataset", required=True, type=Path)
parser.add_argument("--predictions", type=Path, help="Optional path to predictions_retained.csv")
parser.add_argument("--out", type=Path, default=Path("supplementary_results"))
args=parser.parse_args()
OUT=args.out.resolve(); OUT.mkdir(parents=True, exist_ok=True)
PKG=args.release_dir.resolve()
sys.path.insert(0,str(PKG))
from forecast_pipeline_h7 import *
SEED=42;N_JOBS=6; START=pd.Timestamp('2012-01-01');END=pd.Timestamp('2016-12-31')
dataset=args.dataset.resolve()
assert hashlib.sha256(dataset.read_bytes()).hexdigest()=='2bf973d5318637ae0cfbe78b363932e6c996ac47dcbbd8eab14798ae82cb6812'
print(platform.python_version(),pd.__version__,np.__version__,sklearn.__version__,xgboost.__version__,flush=True)
raw=read_dataset(dataset)
clean,_=parse_dataset(raw)
daily=aggregate_daily(clean[clean.Date.between(START,END)])
early=daily[daily.Date.le('2014-12-31')]
cut=pd.Timestamp('2014-12-31')
last_sun=cut-pd.Timedelta(days=(cut.dayofweek-6)%7)
rows=[]
for key,g in early.groupby(KEYS,sort=False,observed=True):
    first=g.Date.min()
    first_mon=first+pd.Timedelta(days=(-first.dayofweek)%7)
    end=pd.date_range(first_mon+pd.Timedelta(days=6),last_sun,freq='W-SUN')
    week_end=g.Date+pd.to_timedelta(6-g.Date.dt.dayofweek,unit='D')
    totals=g.groupby(week_end).Demand.sum().reindex(end,fill_value=0).to_numpy(float)
    pos=totals[totals>0]
    adi=len(totals)/len(pos) if len(pos) else np.nan
    cv2=(pos.std(ddof=1)/pos.mean())**2 if len(pos)>1 else np.nan
    pattern='Insufficient' if len(pos)<2 else ('Lumpy' if adi>=1.32 and cv2>=.49 else 'Intermittent' if adi>=1.32 else 'Erratic' if cv2>=.49 else 'Smooth')
    rows.append(dict(zip(KEYS,key),Complete_weeks=len(totals),Positive_weeks=len(pos),ADI_weeks=adi,CV2=cv2,Pattern=pattern))
w=pd.DataFrame(rows);w.to_csv(OUT/'weekly_patterns.csv',index=False)
counts=w.Pattern.value_counts().reindex(['Lumpy','Intermittent','Erratic','Smooth','Insufficient'],fill_value=0)
counts.to_csv(OUT/'weekly_pattern_counts.csv')
print('Weekly pattern counts:',counts.to_dict(), 'total',len(w),flush=True)
# Figure 2: weekly classification only (same pair cohort, no incomplete boundary weeks).
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
fig,ax=plt.subplots(figsize=(3.1,1.74375),dpi=300)
v=counts.sort_values(ascending=True)
bars=ax.barh(v.index,v.values,color='#3979b4',height=.63)
ax.bar_label(bars,labels=[f'{x:,}' for x in v],padding=3,fontsize=8)
ax.set_xlim(0,2200);ax.set_xticks([0,500,1000,1500,2000]);ax.set_xlabel('Number of pairs',fontsize=8,labelpad=2)
ax.tick_params(axis='both',labelsize=7.5,length=2,pad=2)
ax.spines[['top','right']].set_visible(False)
fig.subplots_adjust(left=.29,bottom=.23,right=.96,top=.96)
fig.savefig(OUT/'fig2_weekly.png',dpi=300);plt.close(fig)
# Recreate raw model from exactly the frozen released configuration.
del raw,clean,early,w
print('Constructing features',flush=True)
features=make_features(daily,weekly_origin_dates(START,END),END,True)
print('panel',features.shape,flush=True)
tr=features[features.Target_End.lt('2016-01-01')]
te=features[features.Origin.ge('2016-01-01')&features.Target_End.le(END)]
from sklearn.compose import ColumnTransformer
cats=[v for v in CATEGORICAL if v in PRIOR_FEATURES]
nums=[v for v in NUMERIC if v in PRIOR_FEATURES]
pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32),cats),('num','passthrough',nums)],remainder='drop')
reg=XGBRegressor(tree_method='hist',random_state=42,n_jobs=6,verbosity=0,objective='reg:squarederror',n_estimators=230,max_depth=4,learning_rate=.055,subsample=.85,colsample_bytree=.8,min_child_weight=15,reg_lambda=12,reg_alpha=1)
pipe=Pipeline([('preprocess',pre),('select',VarianceThreshold(0.0)),('regressor',reg)])
pipe.fit(tr[FEATURES],tr.target_7_days)
pred=np.maximum(pipe.predict(te[FEATURES]),0)
# Match by keys and origin so we only diagnose the published refit if predictions agree.
p0=pd.read_csv((args.predictions or PKG/'audit_outputs/predictions_retained.csv'),parse_dates=['Origin'])
keys=KEYS+['Origin']
left=te[keys+['target_7_days']].copy(); left['raw_refit']=pred
q=left.merge(p0[keys+['XGBoost member 1','XGBoost']],on=keys,validate='one_to_one',sort=False)
assert len(q)==len(te)==133475
assert q[keys].reset_index(drop=True).equals(left[keys].reset_index(drop=True)), 'Unexpected merge order' 
old=q['XGBoost member 1'].to_numpy()
np.testing.assert_allclose(q.raw_refit,old,atol=.003,rtol=2e-6)
print('Raw predictions reproduce published refit; max abs diff',np.max(np.abs(q.raw_refit-old)),flush=True)
band=q.target_7_days.eq(0)&q.XGBoost.between(150,200)
modal=band & np.isclose(q.raw_refit,209.58969116210938,atol=.0001,rtol=0)
X=pipe[:-1].transform(te[FEATURES])
leaf=reg.apply(X[modal.to_numpy()]).astype(np.int32)
u,counts=np.unique(leaf,axis=0,return_counts=True)
mode_count=int(counts.max())
# In a boosted tree, identical terminal-leaf selections yield identical additive scores.
print('Band N',band.sum(),'Modal raw N',modal.sum(),'Distinct full leaf vectors',len(u),'Largest leaf vector',mode_count,flush=True)
# inspect training rows in the most frequent complete terminal-leaf signature
top=u[counts.argmax()]
train_leaves=reg.apply(pipe[:-1].transform(tr[FEATURES])).astype(np.int32)
same=(train_leaves==top).all(axis=1)
y=tr.target_7_days.to_numpy()[same]
print('Train matching top leaf vector n/positive/zero/mean',len(y),int((y>0).sum()),int((y==0).sum()),float(y.mean()) if len(y) else None,flush=True)
result={'Test_N':len(q),'Band_N':int(band.sum()),'Modal_raw_209_58969_N':int(modal.sum()),'Modal_share_pct':float(100*modal.sum()/band.sum()),'Distinct_leaf_vectors_in_modal':len(u),'Most_frequent_leaf_vector_N':mode_count,'Matching_train_N':len(y),'Matching_train_positive_N':int((y>0).sum()),'Matching_train_zero_N':int((y==0).sum()),'Matching_train_mean':float(y.mean()) if len(y) else None,'max_abs_difference':float(np.max(np.abs(q.raw_refit-old)))}
(OUT/'raw_leaf_diagnostic.json').write_text(json.dumps(result,indent=2))
print(result,flush=True)
