from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
O=ROOT/'audit_outputs'
D=ROOT/'audit_figures';D.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'grid.alpha':.35,'savefig.facecolor':'white'})
def save(fig,name):fig.savefig(D/(name+'.png'),dpi=450,bbox_inches='tight',pad_inches=.05);plt.close(fig)
g=pd.read_csv(O/'grouped_metrics.csv')
for typ,levels,fn in [('Warehouse',['Whse_A','Whse_C','Whse_J','Whse_S'],'fig5'),('Activity',['0–2','3–10','11–28'],'fig6')]:
 fig,ax=plt.subplots(figsize=(3.2,2.18))
 colors=['#2A6DA8','#E09042','#61966E'];xx=np.arange(len(levels));width=.24
 for j,m in enumerate(['XGBoost','Random Forest','TSB tuned']):
  tab=g[(g.Group==typ)&(g.Model==m)].set_index('Level')
  ax.bar(xx+(j-1)*width,tab.loc[levels,'WAPE_pct'],width,color=colors[j],label=m)
 ax.axhline(100,ls='--',lw=.8,color='#777777');ax.set_xticks(xx,levels);ax.set_ylabel('WAPE (%)');ax.set_xlabel('Warehouse' if typ=='Warehouse' else 'Positive days in prior 28 days')
 ax.legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3,frameon=False,fontsize=7,handlelength=1,handletextpad=.3,columnspacing=.6);ax.grid(axis='y')
 ax.set_ylim(0,170 if typ=='Activity' else 138)
 save(fig,fn)
# Reconstruct plots with slightly larger labels at publication size.
p=pd.read_csv(O/'predictions_retained.csv')
s=p.sample(10000,random_state=42)
fig,axs=plt.subplots(2,2,figsize=(6.28,3.10),layout='constrained')
for i,m in enumerate(['XGBoost','Random Forest']):
 ax=axs[0,i];a=np.log1p(s.target_7_days);b=np.log1p(s[m]);lim=max(a.max(),b.max());ax.scatter(a,b,s=2,alpha=.20,color='#245b91',linewidths=0);ax.plot([0,lim],[0,lim],ls='--',color='#444',lw=.7);ax.set(title=m,xlabel='log(1 + actual)',ylabel='log(1 + predicted)');ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(4));ax.grid()
 ax=axs[1,i];e=s.target_7_days-s[m];ax.hist(np.sign(e)*np.log1p(np.abs(e)),bins=60,color='#3979b4',edgecolor='white',linewidth=.2);ax.set(xlabel='Signed log absolute error',ylabel='Count',title='Residual: '+m);ax.grid(axis='y');ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(4))
save(fig,'fig4')
# Same fixed configurations, prior saved SHAP and importance data; checked repeated refit matches.
a=ROOT/'audit_results'
shap=pd.read_csv(a/'shap_summary.csv')
for kind in ['importance','shap']:
 fig,axs=plt.subplots(1,2,figsize=(6.28,2.85),layout='constrained')
 for m,ax in zip(['XGBoost','Random Forest'],axs):
  if kind=='importance':
   z=pd.read_csv(a/f"feature_importance_{m.replace(' ','_')}.csv");labels=z.iloc[:,0];v=z.iloc[:,1];xlabel='Internal importance'
  else:
   z=shap[shap.Model.eq(m)].nlargest(12,'Mean_Abs_SHAP').sort_values('Mean_Abs_SHAP');labels=z.Feature;v=z.Mean_Abs_SHAP;xlabel='Mean |SHAP| (raw units)' if m=='XGBoost' else 'Mean |SHAP| (scaled units)'
  ax.barh(range(len(v)),v,color='#3979b4' if kind=='importance' else '#26897c',height=.72);ax.set_yticks(range(len(v)),[x.replace('num__','').replace('cat__','') for x in labels],fontsize=8);ax.tick_params(axis='y',length=0,pad=2);ax.xaxis.set_major_locator(MaxNLocator(4));ax.set_title(m);ax.set_xlabel(xlabel);ax.grid(axis='x')
 save(fig,'fig7' if kind=='importance' else 'fig8')
if (O/'timing.csv').exists():
 t=pd.read_csv(O/'timing.csv').query("Data=='retained'");fig,axs=plt.subplots(1,2,figsize=(3.2,1.85),layout='constrained')
 for ax,col,title,vals in [(axs[0],'Fit_seconds','Refit (s)',t.Fit_seconds),(axs[1],'Inference_seconds','Inference (ms / 1,000)',t.Inference_seconds*1e6/t.N)]:
  b=ax.bar(['XGB','RF'],vals,color=['#2A6DA8','#E09042']);ax.set_title(title,fontsize=8);ax.bar_label(b,fmt='%.1f',fontsize=8,padding=2);ax.set_ylim(0,max(vals)*1.25);ax.grid(axis='y')
 save(fig,'fig9')
