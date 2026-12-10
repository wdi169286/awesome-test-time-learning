"""Recompute principal paired effects from raw records, with the original uncertainty units."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,hashlib,importlib.util,json,subprocess,sys
import numpy as np
R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('frozen_core',R/'code/ch8_study/core.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
summary=json.loads((R/'results/analyses/analysis/summary.json').read_text())['reports']
out=[]
def records(job):
 folder=R/'results/raw/main'/job
 path=folder/('records.jsonl'if(folder/'records.jsonl').exists()else'records.jsonl.gz')
 with (gzip.open(path,'rt',encoding='utf-8')if path.suffix=='.gz'else path.open(encoding='utf-8'))as f:
  for line in f:
   if line.strip():yield json.loads(line)
def collect(job,where,field):
 cells=defaultdict(lambda:defaultdict(list))
 for r in records(job):
  if not all(r.get(k)==v for k,v in where.items()):continue
  arm=tuple(r[k]for k in field)if isinstance(field,tuple)else r[field]
  key=(r['seed'],str(r['unit']))
  val=r['success']if 'success'in r else r['correct']
  # Support draws and answer positions remain within the same seed/task unit,
  # exactly as in the frozen analysis; they are not extra independent rows.
  cells[arm][key].extend(val if isinstance(val,list)else[float(val)])
 return {arm:{key:float(np.mean(values))for key,values in groups.items()}for arm,groups in cells.items()}
def expected(block,endpoint,where):
 values=[x for x in summary[block][endpoint]if all(x['key'].get(k)==str(v)for k,v in where.items())]
 assert len(values)==1,(block,endpoint,where,len(values));return values[0]
def matrix(cell):
 seeds=sorted({s for s,u in cell});units=sorted({u for s,u in cell})
 assert len(cell)==len(seeds)*len(units)
 return np.array([[cell[s,u]for u in units]for s in seeds])
def verify(name,cell,exp):
 got=core.crossed_interval(matrix(cell))
 for k in ['mean','seed_sd','ci95']:np.testing.assert_allclose(got[k],exp[k],atol=1e-12,rtol=0,err_msg=name+'/'+k)
 assert got['seeds']==exp['seeds']and got['units']==exp['units']
 out.append({'contrast':name,**got});print(name,round(100*got['mean'],5),flush=True)
def contrast(job,block,where,field,pos,neg,endpoint='paired_effect',summary_where=None):
 c=collect(job,where,field);assert c[pos].keys()==c[neg].keys()
 cell={k:c[pos][k]-c[neg][k]for k in c[pos]}
 verify(job+'/'+str(pos)+'-'+str(neg),cell,expected(block,endpoint,summary_where or where))

# Preparation interaction, retaining paired episode means rather than individual
# answer positions as independent source-training replicates.
c=collect('E1_main_v1',{'input':'symbols','family':'heldout'},('source','updated'))
arms=[('joint',True),('joint',False),('conventional',True),('conventional',False)]
assert all(c[a].keys()==c[arms[0]].keys()for a in arms)
verify('E1/heldout preparation-update interaction',{k:c[arms[0]][k]-c[arms[1]][k]-c[arms[2]][k]+c[arms[3]][k]for k in c[arms[0]]},expected('E1','preparation_update_interaction',{'input':'symbols','family':'heldout'}))

for job,model in [('language_00_main_v1','Qwen/Qwen3-1.7B'),('language_02_main_v1','Qwen/Qwen3-0.6B')]:
 where={'model':model,'support_quality':'identifying'}
 contrast(job,'E2_language',where,'method','contextual_update','frozen_icl')
for job,backbone in [('vision_01_main_v3','ViT-B/32'),('vision_03_main_v3','RN50')]:
 where={'dataset':'pets','backbone':backbone,'update_evidence':'invalid','query_evidence':'complete'}
 contrast(job,'E2_vision',where,'method','tpt_query','frozen_query')
where={'mechanism':'tda','domain_change':True,'task_change':False,'schedule':'ABBA','phase':1,'probe_task':0,'query_domain':1,'step':100}
contrast('streams_00_main_v1','E3',where,'strategy','retain','reset')
for job,block in [('feedback_00_main_v2','E4_text'),('feedback_vision_00_main_v3','E4_vision')]:
 for split in ['fresh','shift']:
  where={'feedback':'verifier','split':split}
  contrast(job,block,where,'method','updated_single','frozen_single')
  contrast(job,block,where,'method','updated_single','frozen_feedback_memory',endpoint='updated_vs_feedback_memory')
for task in ['VideoUnmaskSwap','PickHighlight']:
 for reference,endpoint in [('base','paired_effect'),('search','es_vs_search')]:
  contrast('robot_00_main_v3','E4_robot',{'task':task,'stage':'heldout'},'arm','es',reference,endpoint=endpoint)

# Replay all 768 paired contextual predictions with the originally declared
# seed/episode/query draw order, distinct from the main crossed-interval kernel.
units={}
for p in (R/'results/raw/e4_context/units').glob('*.json'):
 d=json.loads(p.read_text());payload=d['payload']
 digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
 assert digest==d['payload_sha256'];key=d['key'];tag=(key['seed'],key['split'])
 assert tag not in units and len(payload['records'])==128
 assert payload['verifier_calls_at_query']==0 and payload['weight_updates']==0
 units[tag]=sorted(payload['records'],key=lambda x:x['identity'])
assert len(units)==6
for split in ['fresh','shift']:
 grouped=[units[seed,split]for seed in [6201,6202,6203]]
 assert len({tuple(r['identity']for r in rows)for rows in grouped})==1
 delta=np.array([[float(r['old_updated_prediction']==r['target'])-float(r['correct'])for r in rows]for rows in grouped])
 rng=np.random.default_rng(9271);samples=[]
 for _ in range(3000):
  seeds=rng.choice([0,1,2],3,replace=True);rng.choice([0],1,replace=True);q=rng.integers(0,128,128)
  samples.append(delta[seeds][:,q].mean())
 got={'mean':float(delta.mean()),'seed_sd':float(delta.mean(axis=1).std(ddof=1)),'ci95':np.quantile(samples,[.025,.975]).tolist(),'seeds':3,'queries_per_seed':128}
 exp=(.046875,[-.0546875,.15625])if split=='fresh'else(.1484375,[.049479166666666664,.25])
 np.testing.assert_allclose([got['mean'],*got['ci95']],[exp[0],*exp[1]],atol=1e-12,rtol=0)
 out.append({'contrast':'E4 updated-minus-context/'+split,**got})

with (R/'results/principal_effects.csv').open(encoding='utf-8', newline='') as stream:
 published = list(csv.DictReader(stream))
assert len(published) == len(out)
for row, result in zip(published, out, strict=True):
 np.testing.assert_allclose(
  [float(row['effect_pp']), float(row['ci95_low_pp']), float(row['ci95_high_pp'])],
  [100*result['mean'], 100*result['ci95'][0], 100*result['ci95'][1]], atol=1e-12, rtol=0)
 if row.get('sd_pp'):
  np.testing.assert_allclose(float(row['sd_pp']),100*result['seed_sd'],atol=1e-12,rtol=0)
 assert int(row['seeds_or_orders']) == result['seeds']
 assert int(row['paired_units']) == result.get('units', result.get('queries_per_seed'))
(R/'replay_output').mkdir(exist_ok=True)
(R/'replay_output/principal_effects.json').write_text(json.dumps({'status':'passed','contrasts':out},indent=2),encoding='utf-8')
print(json.dumps({'status':'passed','raw_contrasts_replayed':len(out),'context_predictions':768}))
