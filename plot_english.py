# Execute after reproduction predictions exist. English relabelled figures.
import os,sys,json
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
from xgboost import XGBRegressor
import xgboost,joblib,shap
from forecast_pipeline_h7 import *
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'audit_outputs'; SEED=42; N_JOBS=6
n=json.load(open(ROOT/'CRISP_DM_XGBoost_RandomForest_H7_FINAL_Audit_Reviewer.ipynb'))
def source(i):return ''.join(n['cells'][i]['source'])
sns.set_theme(style='whitegrid')
predictions=pd.read_csv(OUT/'predictions_retained.csv',parse_dates=['Origin','Target_Start','Target_End'])
weekly=predictions.groupby('Origin')[['target_7_days','XGBoost','Random Forest']].sum()
fig,ax=plt.subplots(figsize=(13,5))
weekly.rename(columns={'target_7_days':'Actual demand'}).plot(ax=ax)
ax.set(title='Weekly actual and predicted demand (all eligible pairs)',xlabel='Forecast origin',ylabel='Demand (units)')
plt.tight_layout();plt.savefig(OUT/'15_actual_predicted_en.png',dpi=160);plt.close()
s=source(120).replace('log(1+aktual)','log(1 + actual)').replace('log(1+prediksi)','log(1 + predicted)').replace('17_residual.png','17_residual_en.png').replace('plt.show()','plt.close()')
exec(s)
# Refit the same dominant XGB configuration; RF retained artifact uses identical selected configuration.
exec(source(70).split('print(')[0]);exec(source(81))
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,default=ROOT/'Dataset.zip');args=parser.parse_args()
raw=read_dataset(args.dataset);clean,_=parse_dataset(raw)
start,end=pd.Timestamp('2012-01-01'),pd.Timestamp('2016-12-31')
daily=aggregate_daily(clean[clean.Date.between(start,end)])
features=make_features(daily,weekly_origin_dates(start,end),end,True)
final_train=features[features.Target_End.lt('2016-01-01')]
test=features[features.Origin.ge('2016-01-01')&features.Target_End.le(end)]
trained=joblib.load(OUT/'locked_refit_models.joblib')
for name,model in trained.items():
 np.testing.assert_allclose(predictions[name],model.predict(test[FEATURES]),rtol=1e-5,atol=.1)
 print('match',name,flush=True)
member_table=pd.DataFrame([{'Model':'XGBoost','Label':'Prior-R2-raw'},{'Model':'XGBoost','Label':'Extended-log1p'},{'Model':'Random Forest','Label':'Extended-scaled'},{'Model':'Random Forest','Label':'Extended-log1p'}])
from IPython.display import display
s=source(122).replace('importance internal','internal feature importance').replace('18_feature_importance.png','18_feature_importance_en.png').replace('plt.show()','plt.close()')
exec(s)
s=source(124).replace('komponen dominan |SHAP|','dominant component |SHAP|').replace('Pengaruh pada ','Effect on ').replace('19_shap.png','19_shap_en.png').replace('plt.show()','plt.close()')
exec(s)
print('plots complete',flush=True)
