from pathlib import Path
from zipfile import ZipFile
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import sys
ROOT=Path(__file__).resolve().parent
P=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results/runs/cluster_audit'
P.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/clustering/assignments.csv')
cols=['coordination','roughness']; assert len(df)==91 and df.key.is_unique and df[cols].notna().all().all()
raw=df[cols].to_numpy(); domains=df.domain.to_numpy(); y=df.label.to_numpy(); seed=20261212

def transform(train, test, mode):
    X=np.empty((len(test),2))
    if mode=='pooled': return StandardScaler().fit(raw[train]).transform(raw[test])
    for d in np.unique(domains):
        tr=train[domains[train]==d]; mask=domains[test]==d
        X[mask]=StandardScaler().fit(raw[tr]).transform(raw[test[mask]])
    return X

rows=[]; profiles=[]; assignments=df[['key','domain','label','block',*cols]].copy(); idx=np.arange(len(df)); results={}
with threadpool_limits(limits=1):
    for mode in ['pooled','within_domain']:
        X=transform(idx,idx,mode)
        for k in [2,3,4,5]:
            model=KMeans(n_clusters=k,n_init=50,random_state=seed).fit(X)
            # order clusters by increasing mean roughness in standardized coordinates
            order=np.argsort(model.cluster_centers_[:,1]); mapping=np.argsort(order); a=mapping[model.labels_]; centers=model.cluster_centers_[order]
            ar=[]
            for j in range(60):
                ix=np.random.default_rng(seed+j).choice(idx,int(.8*len(df)),replace=False)
                Z=transform(ix,ix,mode)
                b=KMeans(n_clusters=k,n_init=50,random_state=seed+j).fit_predict(Z)
                ar.append(adjusted_rand_score(a[ix],b))
            # block holdout: compare with full-data labels using label-invariant ARI on test subset
            block_ari=[]
            for block in sorted(df.block.unique()):
                tr=idx[df.block.to_numpy()!=block]; te=idx[df.block.to_numpy()==block]
                m=KMeans(n_clusters=k,n_init=50,random_state=seed).fit(transform(tr,tr,mode))
                block_ari.append(adjusted_rand_score(a[te],m.predict(transform(tr,te,mode))))
            counts=np.bincount(a,minlength=k)
            cross=pd.crosstab(a,domains).reindex(index=range(k),columns=['real','sim'],fill_value=0)
            mixed=int(np.sum((cross.real>0)&(cross.sim>0)))
            rows.append(dict(mode=mode,k=k,silhouette=silhouette_score(X,a),dbi=davies_bouldin_score(X,a),median_ari=np.median(ar),p10_ari=np.quantile(ar,.1),min_size=counts.min(),sizes='/'.join(map(str,counts)),domain_ari=adjusted_rand_score(domains,a),mixed_clusters=mixed,block0_ari=block_ari[0],block1_ari=block_ari[1]))
            for c in range(k):
                mask=a==c
                profiles.append(dict(mode=mode,k=k,cluster=c+1,n=mask.sum(),real=np.sum(mask&(domains=='real')),sim=np.sum(mask&(domains=='sim')),success=int(y[mask].sum()),failure=int(mask.sum()-y[mask].sum()),coordination=raw[mask,0].mean(),roughness=raw[mask,1].mean(),coordination_z=X[mask,0].mean(),roughness_z=X[mask,1].mean()))
            assignments[f'{mode}_k{k}']=a+1
            results[mode,k]=(X,a,centers)
metrics=pd.DataFrame(rows); prof=pd.DataFrame(profiles); print('DOMAIN STATS\n',df.groupby('domain')[cols].agg(['mean','std','min','max']).to_string()); print('\nMETRICS\n',metrics.round(3).to_string(index=False)); print('\nPROFILES\n',prof.round(3).to_string(index=False)); print('\nCORRELATIONS\n',df.groupby('domain')[cols].corr().to_string())
metrics.to_csv(P/'metrics.csv',index=False); prof.to_csv(P/'profiles.csv',index=False); assignments.to_csv(P/'assignments.csv',index=False)
# compare raw geometry and both scaling methods, k=2 and 3
colors=['#227c77','#c18a48','#60779a','#a05b70','#666666']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
for d,mark,c in [('real','o','#227c77'),('sim','^','#c18a48')]:
    mask=domains==d; axes[0].scatter(*raw[mask].T,marker=mark,c=c,s=38,alpha=.8,label=d.title(),edgecolors='white',linewidths=.4)
axes[0].set(title='Original feature space',xlabel='Coordination',ylabel='Roughness'); axes[0].legend(frameon=False)
for ax,(mode,k) in zip(axes[1:],[('pooled',2),('within_domain',2)]):
    X,a,centers=results[mode,k]
    for c in range(k):
        for d,mark in [('real','o'),('sim','^')]:
            mask=(a==c)&(domains==d)
            ax.scatter(*X[mask].T,marker=mark,c=colors[c],s=38,alpha=.8,edgecolors='white',linewidths=.4,label=f'C{c+1} / {d.title()} ({mask.sum()})')
        ax.scatter(*centers[c],marker='X',c=colors[c],s=125,edgecolors='black',linewidths=.7)
    ax.set(title='Pooled scaling' if mode=='pooled' else 'Within-domain scaling',xlabel='Coordination (z)',ylabel='Roughness (z)'); ax.axhline(0,color='.85',lw=.7,zorder=0); ax.axvline(0,color='.85',lw=.7,zorder=0); ax.legend(frameon=False,fontsize=8,loc='best')
fig.savefig(P/'comparison.png',dpi=220,bbox_inches='tight'); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,4.1),layout='constrained')
for ax,k in zip(axes,[2,3]):
    X,a,centers=results['within_domain',k]
    for c in range(k):
        for d,mark in [('real','o'),('sim','^')]:
            mask=(a==c)&(domains==d); ax.scatter(*X[mask].T,marker=mark,c=colors[c],s=45,alpha=.85,edgecolors='white',linewidths=.4,label=f'C{c+1} / {d.title()} ({mask.sum()})')
        ax.scatter(*centers[c],marker='X',c=colors[c],s=140,edgecolors='black',linewidths=.7)
    ax.set(title=f'Within-domain scaling · K={k}',xlabel='Coordination (z)',ylabel='Roughness (z)'); ax.axhline(0,color='.85',lw=.7,zorder=0); ax.axvline(0,color='.85',lw=.7,zorder=0); ax.legend(frameon=False,fontsize=8,loc='best')
fig.savefig(P/'within_domain.png',dpi=220,bbox_inches='tight'); plt.close(fig)
