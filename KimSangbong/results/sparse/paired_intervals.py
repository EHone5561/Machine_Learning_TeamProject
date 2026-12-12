"""Conditional paired bootstrap over held-out episodes within block and class.
Does not capture uncertainty across new acquisition blocks or model refits.
"""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
p=pd.read_csv(ROOT/'outer_predictions.csv').query('protocol=="block"')
rng=np.random.default_rng(20261212); B=20000
all_methods=['baseline91','corr21','fixed5','fixed10','nested_sparse','nested_full']
values={m:[] for m in all_methods}
for block,g in p.groupby('block'):
    label=g.drop_duplicates('key').set_index('key').label
    pos=label.index[label.eq(1)]; neg=label.index[label.eq(0)]
    ii=rng.integers(len(pos),size=(B,len(pos))); jj=rng.integers(len(neg),size=(B,len(neg)))
    for method in all_methods:
        d=g[g.method.eq(method)].set_index('key'); a=d.loc[pos,'raw'].to_numpy()[ii]; b=d.loc[neg,'raw'].to_numpy()[jj]
        auc=((a[:,:,None]>b[:,None,:])+.5*(a[:,:,None]==b[:,None,:])).mean((1,2))
        ba=.5*(d.loc[pos,'prediction'].to_numpy()[ii].mean(1)+1-d.loc[neg,'prediction'].to_numpy()[jj].mean(1))
        values[method].append(np.stack([auc,ba],axis=1))
base=np.mean(values['baseline91'],axis=0); rows=[]
for m in all_methods[1:]:
    diff=np.mean(values[m],axis=0)-base
    for j,metric in enumerate(['auroc','ba']):
        low,high=np.quantile(diff[:,j],[.025,.975]); rows.append(dict(method=m,metric=metric,low=low,high=high))
pd.DataFrame(rows).to_csv(ROOT/'paired_intervals.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
