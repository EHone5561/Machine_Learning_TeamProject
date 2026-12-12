from pathlib import Path
import pandas as pd,numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parent;s=r/'results/sparse';out=r/'figures/sparse'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(fig,name):
 fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
summary=pd.read_csv(s/'summary.csv');order=['baseline91','corr21','fixed10','fixed5','nested_sparse'];labels=['91 features','21 correlations','Top 10','Top 5','Nested sparse'];x=np.arange(len(order));fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
for ax,metric,title in zip(axes,['auroc','ba'],['AUROC','Balanced accuracy']):
 for i,(pr,lab,color) in enumerate([('block','Block holdout','#16796e'),('episode','Repeated 4-fold','#70869b')]):
  v=summary[summary.protocol.eq(pr)].set_index('method').loc[order,metric];ax.bar(x+(i-.5)*.36,v,.35,label=lab,color=color)
 ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_ylim(0,1);ax.set_title(title);ax.axhline(.5,color='gray',ls='--',lw=.8);ax.grid(axis='y',alpha=.2)
axes[0].legend(loc='lower left',fontsize=9);fig.suptitle('Sim expert only | train-fold feature selection');save(fig,'01_expert_comparison')
ck=json.loads((r/'models/coordination10_sim.json').read_text());df=pd.DataFrame({'feature':[x.split('|')[1].replace('_',' ',1) for x in ck['columns']],'coefficient':ck['coefficient']}).sort_values('coefficient');df['feature']=[x.split('|')[1].replace('_',' ',1) for x in ck['columns']] if False else df.feature
# use original joint pair names, split at each two-token joint
names=[' – '.join([c.split('|')[1][:4],c.split('|')[1][5:]]) for c in ck['columns']];df=pd.DataFrame({'feature':names,'coefficient':ck['coefficient']}).sort_values('coefficient');fig,ax=plt.subplots(figsize=(7,4.7));ax.barh(df.feature,df.coefficient,color=np.where(df.coefficient>0,'#16796e','#b7693b'));ax.axvline(0,color='gray',lw=1);ax.set_xlabel('Standardized logistic coefficient');ax.set_title('Coordination10 | full-development fit');ax.grid(axis='x',alpha=.2);save(fig,'02_coefficients')
sel=pd.read_csv(s/'selected_features.csv').query('protocol=="episode" and method=="fixed10"');f=sel.feature.value_counts().sort_values();fig,ax=plt.subplots(figsize=(7,6));ax.barh([c.split('|')[1][:4]+' – '+c.split('|')[1][5:] for c in f.index],f,color='#4f8492');ax.set_xlim(0,20.5);ax.set_xlabel('Selected folds / 20');ax.set_title('Top-10 feature selection stability');ax.grid(axis='x',alpha=.2);save(fig,'03_selection_stability')
m=pd.read_csv(s/'mixed_oof_metrics.csv');fig,axes=plt.subplots(1,2,figsize=(9,4.3),sharey=True);order=['Real','Sim','pooled'];x=np.arange(3)
for ax,metric,title in zip(axes,['balanced_accuracy','auroc'],['Balanced accuracy','AUROC']):
 for i,(model,lab,color) in enumerate([('Centered91','91 features','#70869b'),('Coordination10','10 correlations','#16796e')]):
  v=m[m.model.eq(model)].set_index('domain').loc[order,metric];bars=ax.bar(x+(i-.5)*.36,v,.34,label=lab,color=color);ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
 ax.set_ylim(0,1);ax.set_xticks(x,['Real','Sim','Pooled']);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.axhline(.5,color='gray',ls='--',lw=.8)
axes[0].legend(loc='lower left',fontsize=9);fig.suptitle('Full mixture | paired block OOF, 91 development episodes');save(fig,'04_mixed_pipeline')
