"""FINAL CHANGE: labels are optional and only used AFTER prediction."""
from pathlib import PurePosixPath
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

LABELS = {'success':1,'fail':0,'failure':0,'1':1,'0':0}

def attach_labels(results, labels_path=None, use_folder_labels=True):
    result=results.copy()
    if labels_path is not None:
        labels=pd.read_csv(labels_path,dtype=str)
        if not {'episode_id','label'}.issubset(labels.columns):
            raise ValueError('Label CSV requires episode_id,label (relative path or ZIP member)')
        labels=labels[['episode_id','label']].copy()
        labels['episode_id']=labels.episode_id.str.replace('\\','/',regex=False)
        labels['label']=labels.label.str.strip().str.casefold().map(LABELS)
        if labels.episode_id.isna().any() or labels.episode_id.duplicated().any() or labels.label.isna().any():
            raise ValueError('Invalid or duplicate label IDs/labels')
        result=result.merge(labels,on='episode_id',how='left',validate='one_to_one')
        source='external label CSV'
    else:
        def label(ep):
            hits={LABELS[p.casefold()] for p in PurePosixPath(ep).parts[:-1] if p.casefold() in ('success','fail','failure')}
            if len(hits)>1: raise ValueError(f'Conflicting label folders: {ep}')
            return next(iter(hits),None)
        result['label']=result.episode_id.map(label) if use_folder_labels else None
        source='success/fail folder names' if use_folder_labels else 'none'
    result['true_outcome']=result.label.map({0:'fail',1:'success'})
    return result.drop(columns='label'), source

def report(results,source):
    valid=results[results.true_outcome.notna()].copy()
    evaluation=[]
    for name,frame in [('Overall',valid),*[(f'Routed {d}',x) for d,x in valid.groupby('domain')]]:
        if frame.empty:continue
        y=frame.true_outcome.map(LABELS); pred=frame.prediction.map(LABELS)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        both=y.nunique()==2
        evaluation.append(dict(group=name,n=len(frame),BA=float(balanced_accuracy_score(y,pred)) if both else None,AUROC=float(roc_auc_score(y,frame.decision_score)) if both else None,TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
    counts=results.groupby(['domain','prediction']).size().unstack(fill_value=0).reindex(columns=['fail','success'],fill_value=0)
    quality=results.groupby('domain').quality_score.agg(['count','mean','median','min','max']);quality['total']=results.groupby('domain').size()
    return counts,quality,pd.DataFrame(evaluation),dict(label_source=source,labelled=int(len(valid)),total=int(len(results)),evaluation=evaluation,quality_by_routed_domain={str(k):{c:(None if pd.isna(v) else float(v)) for c,v in r.items()} for k,r in quality.to_dict('index').items()},note='BA/AUROC require both true classes. No labels used in prediction. Development replay is in-sample, not OOF. Quality is domain-specific and not a success probability.')
