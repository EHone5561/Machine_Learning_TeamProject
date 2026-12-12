from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
import sys,json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score,balanced_accuracy_score
r=Path(__file__).resolve().parent; sys.path.insert(0,str(r/'src'))
from frozen_launch import load_models,score_paths
from centered_runtime import coordination_features,centered_features
from mixed_demo.telemetry import read_csv
from guarded_chart import reflected
from notebook_inference import discover_inputs,run_inference
from schema_conversion import TARGET
manifest=pd.read_csv(sys.argv[1]); source_dir=Path(sys.argv[2])
base=r/'data/mixed_second_schema.zip'; old=load_models('centered91');new=load_models()
with threadpool_limits(limits=1),TemporaryDirectory() as td:
 td=Path(td);a=[];b=[];c=[];old_rows=[];maxfeat=0
 with ZipFile(base) as z:
  for row in manifest.itertuples():
   p=td/'one.csv'; p.write_bytes(z.read(row.episode_id));t=read_csv(p)
   x=coordination_features(t);y=centered_features(t);maxfeat=max(maxfeat,max(abs(x[k]-y[k]) for k in x))
   n=score_paths([p],new);o=score_paths([p],old);a.append(n);old_rows.append(o)
   with ZipFile(source_dir/Path(row.source_archive).name) as zz: p.write_bytes(zz.read(row.source_member))
   b.append(score_paths([p],new))
   # Generate fully mirrored telemetry by swapping sides and multiplying signed arm coordinates.
   df=pd.read_csv(p);t=read_csv(p);tr=reflected(t)
   for j,joint in enumerate(('sh_p','sh_r','sh_y','el_p','wr_y','wr_p','wr_r')):
    for side,si in [('l',0),('r',1)]:
     st='state.' if 'state.l_sh_p' in df else 'observation.state.'
     df[st+side+'_'+joint]=tr.q[:,si,j];df['action.'+side+'_'+joint]=tr.u[:,si,j]
   for side,word,si in [('l','left',0),('r','right',1)]:
    for j,finger in enumerate(('index','middle','pinky','ring')):
     oldkey=st+side+'_hand_'+finger;key=oldkey if oldkey in df else st+word+'_'+finger;df[key]=tr.hand[:,si,j]
     oldkey='action.'+side+'_hand_'+finger;key=oldkey if oldkey in df else 'action.'+word+'_'+finger;df[key]=tr.hand_u[:,si,j]
   df.to_csv(p,index=False);c.append(score_paths([p],new))
 a,b,c,o=[pd.concat(v,ignore_index=True) for v in (a,b,c,old_rows)]
 labels=manifest.source_member.str.contains('/success/').astype(int).to_numpy();domain=np.where(manifest.source_schema.eq('native'),'real','sim');real=domain=='real';
 def same(x,y,col):return int((x[col].fillna('missing')==y[col].fillna('missing')).sum())
 def diff(x,y,col):return float(np.nanmax(abs(pd.to_numeric(x[col])-pd.to_numeric(y[col]))))
 result={'n':len(a),'feature_max_abs_delta':maxfeat,'domain_correct':int((a.domain_route==domain).sum()),'raw_converted':{k:same(a,b,k) for k in ('domain_route','prediction','cluster_id')},'reflection':{k:same(a,c,k) for k in ('domain_route','prediction','cluster_id')},'raw_converted_score_max_delta':diff(a,b,'decision_score'),'reflected_score_max_delta':diff(a,c,'decision_score'),'unchanged_cluster':same(a,o,'cluster_id'),'unchanged_quality_max_delta':diff(a,o,'quality_score'),'unchanged_gate_max_delta':diff(a,o,'p_sim'),'unchanged_real_score_max_delta':diff(a[real],o[real],'decision_score'),'full_fit_correct':int((a.prediction.eq('success').to_numpy()==labels).sum()),'full_fit_accuracy':accuracy_score(labels,a.prediction.eq('success')),'scope':'Development full-fit replay and synthetic reflection; not independent test.'}
 assert result['feature_max_abs_delta']<1e-12 and result['domain_correct']==91 and result['unchanged_cluster']==91 and result['unchanged_quality_max_delta']<1e-12 and result['unchanged_gate_max_delta']<1e-12 and result['unchanged_real_score_max_delta']<1e-12
 assert all(x==91 for x in result['raw_converted'].values()) and result['raw_converted_score_max_delta']<1e-12
 (r/'results/sparse/runtime_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
