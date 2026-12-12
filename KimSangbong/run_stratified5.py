from pathlib import Path
import sys,json
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from mixed_demo.telemetry import read_csv,summarize,perturb,SELECTION_SCENARIOS
from mixed_demo.models import Trainer
from guarded_chart import score_guarded
from centered_runtime import centered_features,replace_sim
from frozen_launch import load_models

def main(real,sim,split_path,out):
    start=perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    records=[];paths=[];tapes=[];splits=pd.read_csv(split_path)
    with TemporaryDirectory() as td:
        for d,src in enumerate([real,sim]):
            with ZipFile(src) as z:
                for n in sorted(n for n in z.namelist() if n.endswith('.csv') and Path(n).parent.name in ('success','fail') and '__MACOSX' not in n):
                    key=f'{["first","second"][d]}/{Path(n).stem}';p=(Path(td)/key).with_suffix('.csv');p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(n));records.append((key,d,int(Path(n).parent.name=='success')));paths.append(p);tapes.append(read_csv(p))
        meta=pd.DataFrame(records,columns=['key','domain','label']);order=np.argsort(meta.key);meta=meta.iloc[order].reset_index(drop=True);paths=[paths[i] for i in order];tapes=[tapes[i] for i in order]
        y=meta.label.to_numpy();d=meta.domain.to_numpy();keys=meta.key.to_numpy()
        features={s:[summarize(perturb(t,s)) for t in tapes] for s in SELECTION_SCENARIOS};print('features',perf_counter()-start,flush=True)
        trainer=Trainer(features,y,d);all_features=pd.DataFrame([centered_features(t) for t in tapes]);_,old,_=load_models("centered91");cols=old['columns'];coord=[c for c in cols if c.startswith('coord|') and not c.startswith('coord|pc')]
        rows=[];selections=[]
        base_meta=splits.drop_duplicates('key').set_index('key').loc[keys]
        assert len(keys)==91 and len(set(keys))==91 and np.array_equal(base_meta.label,y) and np.array_equal(base_meta.domain,d)
        split_rows=[]
        for fold,(tr,te) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=20261212).split(keys,2*d+y)):
            for role,ix in [('train',tr),('test',te)]:
                for i in ix:split_rows.append(dict(protocol='episode',repeat=0,fold=fold,key=keys[i],label=y[i],domain=d[i],block=int(base_meta.block.iloc[i]),role=role))
        splits=pd.DataFrame(split_rows)
        splits.to_csv(out/'splits.csv',index=False)
        for (pair,fold),g in splits.query('protocol=="episode"').groupby(['repeat','fold']):
            g=g.set_index('key').loc[keys];assert np.array_equal(g.label,y) and np.array_equal(g.domain,d)
            tr=np.flatnonzero(g.role.eq('train'));te=np.flatnonzero(g.role.eq('test'));st=tr[d[tr]==1]
            fitted=trainer.calibrated(tuple(tr));base=score_guarded([paths[i] for i in te],fitted)
            xx=all_features.loc[st,coord].to_numpy();rank=np.argsort(-np.nan_to_num(f_classif(xx,y[st])[0],nan=-np.inf),kind='stable');ten=[coord[i] for i in rank[:10]]
            for name,columns in [('Centered91',cols),('Coordination10',ten)]:
                train=all_features.loc[st,columns].to_numpy();scaler=StandardScaler().fit(train);model=LogisticRegression(C=.1,max_iter=750).fit(scaler.transform(train),y[st]);ck=dict(columns=columns,mean=scaler.mean_,scale=scaler.scale_,coefficient=model.coef_[0],intercept=model.intercept_[0],source_prior=y[st].mean());result=replace_sim(base,[paths[i] for i in te],ck)
                for i,(_,r) in zip(te,result.iterrows()):rows.append(dict(model=name,pairing=pair,fold=fold,key=keys[i],domain=d[i],label=y[i],block=int(g.block.iloc[i]),p_sim=r.p_sim,score=r.decision_score,prediction=int(r.prediction=='success')))
                selections.extend(dict(model=name,pairing=pair,fold=fold,feature=c,coefficient=w) for c,w in zip(columns,model.coef_[0]))
            print('fold',pair,fold,'elapsed',perf_counter()-start,flush=True)
        pred=pd.DataFrame(rows);pred.to_csv(out/'mixed_oof_predictions.csv',index=False);pd.DataFrame(selections).to_csv(out/'mixed_fold_features.csv',index=False)
        avg=pred.groupby(['model','key','domain','label','block'],as_index=False).agg(score=('score','mean'),p_sim=('p_sim','mean'));avg.to_csv(out/'mixed_oof_averaged.csv',index=False)
        def metric(x):return dict(n=len(x),accuracy=accuracy_score(x.label,x.score>=.5),balanced_accuracy=balanced_accuracy_score(x.label,x.score>=.5),auroc=roc_auc_score(x.label,x.score),domain_accuracy=np.mean((x.p_sim>=.5)==x.domain))
        results=[]
        for name,x in avg.groupby('model'):
            results.append(dict(model=name,domain='pooled',**metric(x)))
            for d0,lab in [(0,'Real'),(1,'Sim')]:results.append(dict(model=name,domain=lab,**metric(x[x.domain==d0])))
        m=pd.DataFrame(results);m.to_csv(out/'mixed_oof_metrics.csv',index=False);print(m.to_string(index=False),flush=True)
        assert not pred.duplicated(['model','key']).any() and len(pred)==182
        fold_rows=[]
        for (name,fold),x in pred.groupby(['model','fold']):
            for domain,g in [('pooled',x),('Real',x[x.domain==0]),('Sim',x[x.domain==1])]:
                fold_rows.append(dict(model=name,fold=fold,domain=domain,**metric(g)))
        fm=pd.DataFrame(fold_rows);fm.to_csv(out/'fold_metrics.csv',index=False)
        print(fm.groupby(['model','domain'])[['accuracy','balanced_accuracy','auroc']].agg(['mean','std']).to_string(),flush=True)
        report=dict(seed=20261212,n_splits=5,strata='domain x outcome',scope='development-only stratified random episode CV; no acquisition-block separation; fitted within each outer training fold',elapsed=perf_counter()-start)
        (out/'validation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main(*sys.argv[1:])
