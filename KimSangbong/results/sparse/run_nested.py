"""Development-only nested evaluation of sparse Sim expert. No frozen artifacts modified."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, average_precision_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
K=(3,5,7,10); CS=(.01,.03,.1,.3,1.)
SEED=20261212

def rank(x,y):
    # Fit supervised feature ranking on training rows only; stable tie order.
    with np.errstate(divide='ignore',invalid='ignore'):
        f,_=f_classif(x,y)
    return np.argsort(-np.nan_to_num(f,nan=-np.inf),kind='stable')

def predict(x,y,test,c):
    sc=StandardScaler().fit(x)
    model=LogisticRegression(C=c,max_iter=750).fit(sc.transform(x),y)
    raw=model.decision_function(sc.transform(test))
    return expit(raw),expit(raw-logit(y.mean())),sc,model

def evaluate(y,raw,adj):
    return dict(auroc=roc_auc_score(y,raw),ba=balanced_accuracy_score(y,adj>=.5),accuracy=accuracy_score(y,adj>=.5),auprc=average_precision_score(y,raw))

def search(x,y,coord,seed):
    n=min(3,int(np.bincount(y).min()))
    assert n>=2
    choices=[('sparse',k,c) for k in K for c in CS]+[('full',91,c) for c in CS]
    scores={a:[] for a in choices}
    for tr,va in RepeatedStratifiedKFold(n_splits=n,n_repeats=3,random_state=seed).split(x,y):
        order=coord[rank(x[tr][:,coord],y[tr])]
        for a in choices:
            kind,k,c=a; ix=order[:k] if kind=='sparse' else np.arange(x.shape[1])
            raw,adj,_,_=predict(x[tr][:,ix],y[tr],x[va][:,ix],c)
            scores[a].append(evaluate(y[va],raw,adj))
    rows=[]
    for (kind,k,c),vals in scores.items():
        avg=pd.DataFrame(vals).mean().to_dict(); rows.append(dict(kind=kind,k=k,C=c,**avg))
    df=pd.DataFrame(rows)
    # Predeclared selection: mean validation BA, then AUROC, then fewer features and stronger L2.
    winners={kind:df[df.kind==kind].sort_values(['ba','auroc','k','C'],ascending=[False,False,True,True]).iloc[0] for kind in ('sparse','full')}
    return winners,df

def run():
    data=pd.read_csv(ROOT/'sim_features.csv').set_index('key').sort_index(); cols=[c for c in data if c not in ['label','block']]; assert len(cols)==91
    coord=np.array([i for i,c in enumerate(cols) if c.startswith('coord|') and not c.startswith('coord|pc')]); assert len(coord)==21
    X=data[cols].to_numpy(); y=data.label.to_numpy(int); keys=data.index
    assert np.isfinite(X).all() and len(y)==43 and y.sum()==17
    split=pd.read_csv(ROOT/'splits.csv').query('domain==1 and (protocol=="episode" or repeat==0)')
    ref=pd.read_csv(ROOT/'baseline_reference.csv'); out=[]; preds=[]; selections=[]; inner=[]
    for (protocol,repeat,fold),g in split.groupby(['protocol','repeat','fold']):
        g=g.set_index('key').loc[keys]; tr=np.flatnonzero(g.role.eq('train')); te=np.flatnonzero(g.role.eq('test'))
        assert not np.intersect1d(tr,te).size and np.array_equal(g.label,y) and np.array_equal(g.block,data.block)
        w,grid=search(X[tr],y[tr],coord,SEED+100*repeat+fold+(1000 if protocol=='episode' else 0))
        context=dict(protocol=protocol,repeat=repeat,fold=fold,train_n=len(tr),test_n=len(te),test_block=int(data.block.iloc[te[0]]) if protocol=='block' else -1)
        inner.extend(grid.assign(**context).to_dict('records'))
        order=coord[rank(X[tr][:,coord],y[tr])]
        configs=[('baseline91',np.arange(91),.1),('corr21',coord,.1),('fixed5',order[:5],.1),('fixed10',order[:10],.1),('nested_sparse',order[:int(w['sparse'].k)],float(w['sparse'].C)),('nested_full',np.arange(91),float(w['full'].C))]
        for name,ix,c in configs:
            raw,adj,sc,m=predict(X[tr][:,ix],y[tr],X[te][:,ix],c)
            if name=='baseline91':
                r=ref.query('protocol==@protocol and repeat==@repeat and fold==@fold').set_index('key').loc[keys[te]]
                assert np.max(abs(raw-r.raw_score))<1e-8
            out.append(dict(**context,method=name,k=len(ix),C=c,**evaluate(y[te],raw,adj)))
            for j,p,a in zip(te,raw,adj):preds.append(dict(**context,method=name,key=keys[j],label=y[j],block=data.block.iloc[j],raw=p,adjusted=a,prediction=int(a>=.5)))
            for j,coef in zip(ix,m.coef_[0]):selections.append(dict(**context,method=name,feature=cols[j],coefficient=coef))
    metrics=pd.DataFrame(out); pred=pd.DataFrame(preds); sel=pd.DataFrame(selections)
    assert len(metrics)==22*6
    summary=metrics.groupby(['protocol','method'])[['auroc','ba','accuracy','auprc','k']].mean().reset_index()
    metrics.to_csv(ROOT/'outer_metrics.csv',index=False); summary.to_csv(ROOT/'summary.csv',index=False); pred.to_csv(ROOT/'outer_predictions.csv',index=False); sel.to_csv(ROOT/'selected_features.csv',index=False);pd.DataFrame(inner).to_csv(ROOT/'inner_grid.csv',index=False)
    # Fit candidate using all development rows; not an independently evaluated fixed feature list.
    w,_=search(X,y,coord,SEED+2000); k=int(w['sparse'].k); c=float(w['sparse'].C); ix=coord[rank(X[:,coord],y)][:k]
    _,_,sc,m=predict(X[:,ix],y,X[:,ix],c)
    ck=dict(columns=[cols[i] for i in ix],mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coefficient=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),source_prior=float(y.mean()),source_keys=keys.tolist(),C=c,k=k,status='experimental_not_release')
    (ROOT/'candidate_centered_sim.json').write_text(json.dumps(ck,indent=2))
    print(summary.round(4).to_string(index=False));print('\nBlock directions\n',metrics.query('protocol=="block"')[['method','test_block','k','C','auroc','ba']].round(4).to_string(index=False));print('\nNested sparse feature counts\n',metrics.query('method=="nested_sparse"').groupby(['protocol','k','C']).size());print('\nFinal candidate\n',ck['columns'],k,c)
    return metrics,summary,pred,sel
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
