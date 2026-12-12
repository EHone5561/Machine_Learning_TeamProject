"""Outcome-blind comparison of fixed two-cluster representations, using archived episode features.
Run: python compare.py /path/to/M1-FINAL-CLUSTERING-SCORING-20261208-v1-evidence.zip
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[var]='1'
import sys, json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score
SEED=20261208
OUT=Path(__file__).resolve().parent
archive=Path(sys.argv[1]) if len(sys.argv)>1 else OUT.parent/'M1-FINAL-CLUSTERING-SCORING-20261208-v1-evidence.zip'
with ZipFile(archive) as z:
    df=pd.read_csv(z.open('results/episode_assignments.csv')).query('domain == "sim"').sort_values('key').reset_index(drop=True)
    frozen=json.loads(z.read('motion_reference.json'))['sim']
configs={
    '6_baseline':(frozen['columns'],frozen['weight']),
    '3_features':(['coordination','path_length','tracking'],[1,1,1]),
    '2_features':(['coordination','path_length'],[1,1]),
}
n=len(df); allidx=np.arange(n); rng=np.random.default_rng(SEED)
subs=[np.sort(rng.choice(allidx,int(.8*n),replace=False)) for _ in range(60)]
folds=[(f'random_{i}',tr,te) for i,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(allidx))]+[(f'block_{b}',allidx[df.block.ne(b)],allidx[df.block.eq(b)]) for b in (0,1)]
old=df.cluster_id.map({'S1':0,'S2':1}).to_numpy(); assert n==43

def match(a,b):
    mat=np.zeros((2,2),int); np.add.at(mat,(a,b),1); i,j=linear_sum_assignment(-mat); m=np.empty(2,int); m[j]=i; return m

def fit(raw,weights,tr):
    mean=raw[tr].mean(0); sd=raw[tr].std(0); sd=np.where(sd>1e-10,sd,1.)
    X=(raw-mean)/sd*np.array(weights); y=KMeans(n_clusters=2,random_state=SEED,n_init=20).fit_predict(X[tr]); centers=np.array([X[tr][y==i].mean(0) for i in (0,1)]); centers=centers[np.argsort(centers[:,0],kind='stable')]; labels=cdist(X,centers).argmin(1)
    return X, labels, centers

summary=[]; rows=[]; stability=[]; assignments=df[['key','block','label','object','cluster_id','coordination','path_length','tracking']].copy(); profiles=[]
for name,(cols,w) in configs.items():
    raw=df[cols].to_numpy(float); assert np.isfinite(raw).all()
    X,ref,centers=fit(raw,w,allidx); sizes=np.bincount(ref,minlength=2); aligned=match(old,ref)[ref]
    if name=='6_baseline': assert np.array_equal(old,ref), 'baseline does not reproduce archived assignments'
    aris=[]
    for i,tr in enumerate(subs):
        _,pred,_=fit(raw,w,tr); ari=adjusted_rand_score(ref,pred); aris.append(ari); stability.append(dict(model=name,replicate=i,ari=ari))
    for fold,tr,te in folds:
        _,pred,_=fit(raw,w,tr); pred=match(ref[tr],pred[tr])[pred]; rows.append(dict(model=name,fold=fold,n=len(te),correct=int((ref[te]==pred[te]).sum()),agreement=(ref[te]==pred[te]).mean(),ari=adjusted_rand_score(ref[te],pred[te]),n_pred_cluster1=int((pred[te]==0).sum())))
    f=pd.DataFrame(rows).query('model==@name'); rand=f[f.fold.str.startswith('random')]; block=f[f.fold.str.startswith('block')].set_index('fold')
    summary.append(dict(model=name,features=len(cols),sizes='/'.join(map(str,sizes)),silhouette=silhouette_score(X,ref),davies_bouldin=davies_bouldin_score(X,ref),ari_median=np.median(aris),ari_q10=np.quantile(aris,.1),random_agreement=rand.correct.sum()/rand.n.sum(),late_to_early=block.loc['block_0','agreement'],early_to_late=block.loc['block_1','agreement'],late_to_early_ari=block.loc['block_0','ari'],early_to_late_ari=block.loc['block_1','ari'],agreement_with_baseline=(aligned==old).mean(),ari_with_baseline=adjusted_rand_score(old,ref)))
    assignments[name]=ref+1
    for k in (0,1):
        g=df.loc[ref==k]; profiles.append(dict(model=name,cluster=k+1,n=len(g),success=int(g.label.sum()),failure=int(len(g)-g.label.sum()),**{c:g[c].mean() for c in frozen['columns']}))
for file,data in [('summary',summary),('holdout',rows),('subsamples',stability),('profiles',profiles)]: pd.DataFrame(data).to_csv(OUT/(file+'.csv'),index=False)
assignments.to_csv(OUT/'assignments.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False)); print(pd.DataFrame(profiles).to_string(index=False)); print(pd.DataFrame(rows).query('fold.str.startswith("block")',engine='python').to_string(index=False))
