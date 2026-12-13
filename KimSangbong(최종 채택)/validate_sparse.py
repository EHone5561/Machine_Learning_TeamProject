from pathlib import Path
import sys,json
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score
from sklearn.feature_selection import f_classif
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
        for (pair,fold),g in splits.query('protocol=="block"').groupby(['repeat','fold']):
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
        ref=pd.read_csv(ROOT/'results/classification/integrated_predictions.csv').query('candidate=="B" and method=="raw_neutral_prior_score"');oldpred=pred.query('model=="Centered91"').merge(ref[['pairing','fold','key','score']],on=['pairing','fold','key'],suffixes=('','_archive'),validate='one_to_one');print('archived baseline diff',np.max(abs(oldpred.score-oldpred.score_archive)),flush=True)
        report=dict(elapsed=perf_counter()-start,baseline_archive_max_abs_delta=float(np.max(abs(oldpred.score-oldpred.score_archive))),baseline_archive_mean_abs_delta=float(np.mean(abs(oldpred.score-oldpred.score_archive))),baseline_archive_class_agreement=int(np.sum((oldpred.score>=.5)==(oldpred.score_archive>=.5))),baseline_archive_n=len(oldpred),scope='paired refit of Guarded calibration and both Sim experts, four outer splits, development only');(out/'mixed_oof_validation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main(*sys.argv[1:])
