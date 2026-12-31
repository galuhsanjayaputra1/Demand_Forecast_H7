"""Plot group comparisons and validation grid from the supplied executed CSVs."""
from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'audit_results'
old=pd.read_csv(R/'grouped_metrics.csv')
new=pd.read_csv(R/'tsb_expanded_grouped_metrics.csv')
g=pd.concat([old[old.Model.isin(['XGBoost','Random Forest'])],new[new.Model.eq('TSB expanded')]])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'grid.alpha':.35,'savefig.facecolor':'white'})
for typ,levels,fn in [('Warehouse',['Whse_A','Whse_C','Whse_J','Whse_S'],'fig5_expanded'),('Activity',['0–2','3–10','11–28'],'fig6_expanded')]:
    fig,ax=plt.subplots(figsize=(3.2,2.15)); xx=np.arange(len(levels)); width=.24
    for j,(m,c,l) in enumerate(zip(['XGBoost','Random Forest','TSB expanded'],['#2A6DA8','#E09042','#61966E'],['XGBoost','RF','TSB expanded'])):
        z=g[(g.Group==typ)&(g.Model==m)].set_index('Level')
        ax.bar(xx+(j-1)*width,z.loc[levels,'WAPE_pct'],width,color=c,label=l)
    ax.axhline(100,ls='--',lw=.8,color='#777777');ax.set_xticks(xx,levels);ax.set_ylabel('WAPE (%)');ax.set_xlabel('Warehouse' if typ=='Warehouse' else 'Positive days in prior 28 days')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=3,frameon=False,handlelength=1,handletextpad=.3,columnspacing=.6);ax.grid(axis='y')
    ax.set_ylim(0,170 if typ=='Activity' else 138)
    fig.subplots_adjust(left=.15,right=.98,bottom=.22,top=.85);fig.savefig(R/(fn+'.png'),dpi=450);plt.close(fig)
v=pd.read_csv(R/'tsb_expanded_validation.csv'); p=v.pivot(index='alpha_size',columns='beta_occurrence',values='WAPE_pct')
fig,ax=plt.subplots(figsize=(7,5.6),layout='constrained');im=ax.imshow(p.to_numpy(),cmap='viridis_r',aspect='auto'); ax.set_xticks(range(len(p.columns)),[str(x) for x in p.columns],rotation=45);ax.set_yticks(range(len(p.index)),[str(x) for x in p.index]);ax.set(xlabel='Occurrence smoothing β',ylabel='Size smoothing α',title='H2 2015: validation WAPE over 225 TSB settings')
best=v.iloc[0]; a=list(p.index).index(best.alpha_size);b=list(p.columns).index(best.beta_occurrence)
ax.scatter([b],[a],marker='s',s=90,facecolors='none',edgecolors='#e84030',linewidth=2,label=f'Best {best.WAPE_pct:.2f}%');ax.legend(loc='upper right');fig.colorbar(im,ax=ax,label='WAPE (%)');fig.savefig(R/'tsb_validation_grid.png',dpi=450);plt.close(fig)
