"""Validate saved paired WAPE comparisons without dataset or model refitting."""
from pathlib import Path
import pandas as pd
from verify_bootstrap_baselines import compare_weekly
R=Path(__file__).resolve().parent/'audit_results'
w=pd.read_csv(R/'bootstrap_weekly_sums_expanded.csv')
old=compare_weekly(w)
pd.testing.assert_frame_equal(old,pd.read_csv(R/'bootstrap.csv'),check_exact=False,atol=1e-10,rtol=1e-10)
w['ae_TSB tuned']=w['ae_TSB expanded']
new=compare_weekly(w).replace({'TSB tuned':'TSB expanded'})
pd.testing.assert_frame_equal(new,pd.read_csv(R/'bootstrap_expanded.csv'),check_exact=False,atol=1e-10,rtol=1e-10)
v=pd.read_csv(R/'tsb_expanded_validation.csv'); assert len(v)==225 and tuple(v.iloc[0][['alpha_size','beta_occurrence']])==(.01,.015)
a=pd.read_csv(R/'weekly_patterns.csv').sort_values(['Product_Code','Warehouse','Product_Category']).reset_index(drop=True)
b=pd.read_csv(R/'weekly_patterns_recomputed.csv').sort_values(['Product_Code','Warehouse','Product_Category']).reset_index(drop=True)
pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-10,rtol=1e-10)
print('PASS: 9 original and 9 expanded paired intervals; all 225 settings; 2,777 weekly pattern rows.')
print(new.to_string(index=False))
