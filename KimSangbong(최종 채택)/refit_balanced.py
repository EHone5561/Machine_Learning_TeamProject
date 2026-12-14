"""Exact archived OOF splits and final Sim head refit; existing Real/gate untouched.
Usage: python refit_balanced.py REAL.zip SIM.zip [--deploy]
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse,sys,json,hashlib,re
import numpy as np,pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score,recall_score,f1_score,confusion_matrix
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from mixed_demo.telemetry import read_csv,summarize,perturb,SELECTION_SCENARIOS
from mixed_demo.models import Trainer
from guarded_chart import score_guarded
from centered_runtime import centered_features,coordination_features,replace_sim,sim_probability
from motion import describe,score

def fit(features,y,indices,cols,balanced):
    a=features.iloc[indices][cols].to_numpy(); yy=y[indices]
    ranks=np.argsort(-np.nan_to_num(f_classif(a,yy)[0],nan=-np.inf),kind='stable');selected=[cols[i] for i in ranks[:10]]
    x=features.iloc[indices][selected].to_numpy(); scaler=StandardScaler().fit(x)
    # FINAL CHANGE: only class weighting changes; same C, feature selection and threshold.
    clf=LogisticRegression(C=.1,max_iter=750,class_weight='balanced' if balanced else None).fit(scaler.transform(x),yy)
    return dict(columns=selected,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coefficient=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),source_prior=float(yy.mean()),class_weight='balanced' if balanced else None,C=.1,k=10)

def metrics(x):
    y=x.label.to_numpy(); s=x.score.to_numpy(); p=s>=.5
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(n=len(x),accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),auroc=roc_auc_score(y,s),f1=f1_score(y,p),recall=recall_score(y,p),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),domain_accuracy=float(np.mean((x.p_sim>=.5)==x.domain)))

def main(args):
    out=ROOT/'results/balanced';out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as td:
        items=[]
        for d,zpath in enumerate([args.real,args.sim]):
            with ZipFile(zpath) as z:
                for n in sorted(z.namelist()):
                    p=Path(n)
                    if p.suffix.lower()!='.csv' or p.parent.name not in ('success','fail') or '__MACOSX' in n:continue
                    key=f'{["first","second"][d]}/{p.stem}';dest=(Path(td)/key).with_suffix('.csv');dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n));items.append((key,d,int(p.parent.name=='success'),dest))
        items.sort();keys=np.array([i[0] for i in items]);d=np.array([i[1] for i in items]);y=np.array([i[2] for i in items]);paths=[i[3] for i in items];tapes=[read_csv(p) for p in paths]
        assert len(keys)==91 and len(set(keys))==91 and sum(d)==43 and sum(y)==44
        features=pd.DataFrame([centered_features(t) for t in tapes]);old=json.loads((ROOT/'models/centered_sim.json').read_text());cols=[c for c in old['columns'] if c.startswith('coord|') and not c.startswith('coord|pc')];assert len(cols)==21
        direct=pd.DataFrame([coordination_features(t) for t in tapes]);print('Runtime feature max difference:',np.max(np.abs(direct[cols].to_numpy()-features[cols].to_numpy())),flush=True)
        trainer=Trainer({s:[summarize(perturb(t,s)) for t in tapes] for s in SELECTION_SCENARIOS},y,d)
        all_metrics=[];expert_rows=[];audit={}
        for protocol,folder in [('block','sparse'),('episode','stratified5')]:
            splits=pd.read_csv(ROOT/f'results/{folder}/splits.csv').query('protocol==@protocol');rows=[]
            for (pair,fold),g in splits.groupby(['repeat','fold']):
                g=g.set_index('key').loc[keys];assert np.array_equal(g.label,y) and np.array_equal(g.domain,d)
                tr=np.flatnonzero(g.role.eq('train'));te=np.flatnonzero(g.role.eq('test'));st=tr[d[tr]==1]
                base=score_guarded([paths[i] for i in te],trainer.calibrated(tuple(tr)))
                for name in ('prior','none','balanced'):
                    ck=fit(features,y,st,cols,name=='balanced')
                    if name=='none':ck['source_prior']=.5
                    result=replace_sim(base,[paths[i] for i in te],ck)
                    for i,(_,r) in zip(te,result.iterrows()):
                        rows.append(dict(model=name,pairing=pair,fold=fold,key=keys[i],domain=d[i],label=y[i],p_sim=r.p_sim,score=r.decision_score,block=int(g.block.iloc[i])))
                        if d[i]==1:expert_rows.append(dict(protocol=protocol,model=name,pairing=pair,fold=fold,key=keys[i],label=y[i],score=sim_probability(paths[i],ck)[1]))
                print(protocol,pair,fold,'done',flush=True)
            pred=pd.DataFrame(rows);pred.to_csv(out/f'{protocol}_fold_predictions.csv',index=False)
            archived=pd.read_csv(ROOT/f'results/{folder}/mixed_oof_predictions.csv').query('model=="Coordination10"');compare=pred.query('model=="prior"').merge(archived,on=['key','pairing','fold'],suffixes=('','_old'),validate='one_to_one');audit[protocol]=dict(max_abs_delta=float(abs(compare.score-compare.score_old).max()),agreement=int(((compare.score>=.5)==(compare.score_old>=.5)).sum()),n=len(compare));print(audit[protocol],flush=True)
            avg=pred.groupby(['model','key','domain','label'],as_index=False).agg(score=('score','mean'),p_sim=('p_sim','mean'));avg.to_csv(out/f'{protocol}_averaged.csv',index=False)
            for model,x in avg.groupby('model'):
                for label,subset in [('pooled',x),('Real',x[x.domain==0]),('Sim',x[x.domain==1])]:all_metrics.append(dict(protocol=protocol,model=model,domain=label,**metrics(subset)))
        m=pd.DataFrame(all_metrics);m.to_csv(out/'metrics.csv',index=False);print(m.to_string(index=False),flush=True);(out/'baseline_reproduction.json').write_text(json.dumps(audit,indent=2))
        ex=pd.DataFrame(expert_rows);ex.to_csv(out/'sim_expert_fold_predictions.csv',index=False)
        exm=ex.groupby(['protocol','model','pairing','fold']).apply(lambda a:roc_auc_score(a.label,a.score),include_groups=False).rename('auroc').reset_index();exm.to_csv(out/'sim_expert_fold_auc.csv',index=False);print(exm.groupby(['protocol','model']).auroc.mean(),flush=True)
        ck=fit(features,y,np.flatnonzero(d==1),cols,True);ck.update(source_keys=keys[d==1].tolist(),status='coordination10_balanced_development_selected',selection='Training-only ANOVA F top 10 of 21; standardization; L2 logistic C=0.1, class_weight=balanced; no inference prior adjustment.')
        # FINAL CHANGE: freeze success maxima on development only, not on test.
        quality=[]
        for key,domain,label,tape in zip(keys,d,y,tapes):
            route=['real','sim'][domain];x,_=describe(tape,route);raw=score(x,route);quality.append(dict(key=key,domain=route,label=int(label),quality_raw=raw))
        q=pd.DataFrame(quality);ceils=q[q.label==1].groupby('domain').quality_raw.max().to_dict();assert all(np.isfinite(v) and v>0 for v in ceils.values());q['quality_ceiling']=q.domain.map(ceils);q['quality_score']=(100*q.quality_raw/q.quality_ceiling).clip(0,100);q.to_csv(out/'quality_development.csv',index=False)
        quality_ref=dict(ceiling_raw_100=ceils,fit_rule='maximum raw quality among labeled successful development episodes, per true domain',note='Empirical reference, not physical upper bound. Clip at 100; no test labels used.')
        print('CEILINGS',ceils,flush=True);print(q.groupby(['domain','label']).quality_score.agg(['count','median','mean','min','max']),flush=True)
        (out/'coordination10_sim_candidate.json').write_text(json.dumps(ck,indent=2)+'\n');(out/'quality_reference_candidate.json').write_text(json.dumps(quality_ref,indent=2)+'\n')
        if args.deploy:
            dest=ROOT/'models/coordination10_sim.json';old_dest=ROOT/'models/coordination10_sim_prior_archive.json'
            if not old_dest.exists():old_dest.write_bytes(dest.read_bytes())
            dest.write_bytes((out/'coordination10_sim_candidate.json').read_bytes());qr=ROOT/'models/quality_reference.json';qr.write_bytes((out/'quality_reference_candidate.json').read_bytes())
            p=ROOT/'src/frozen_launch.py';s=p.read_text();h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
            s=re.sub(r'("coordination10_sim.json": ")[a-f0-9]+(")',lambda m:m[1]+h(dest)+m[2],s)
            if '"quality_reference.json":' in s:s=re.sub(r'("quality_reference.json": ")[a-f0-9]+(")',lambda m:m[1]+h(qr)+m[2],s)
            else:s=s.replace('MODEL_HASHES = {','MODEL_HASHES = {\n    "quality_reference.json": "'+h(qr)+'",')
            p.write_text(s)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('real');p.add_argument('sim');p.add_argument('--deploy',action='store_true')
    with threadpool_limits(limits=1):main(p.parse_args())
