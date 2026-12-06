"""Audit the completed robot cohort from immutable records; no model calls."""
from pathlib import Path
import argparse,collections,hashlib,importlib.util,json,sys
import numpy as np

def main(a):
    base=Path(a.base);out=Path(a.out);run=base/'results/robot_00_main_v3';snap=base/'snapshots/robot_00_main_v3'
    spec=importlib.util.spec_from_file_location('bound_robot_core',snap/'core.py')
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    load=lambda p:json.loads(p.read_text())
    state=load(run/'status.json');assert state['state']=='complete' and not state['pilot']
    binding=load(run/'binding.json');protocol=binding['protocol'];cfg=protocol['E4']['robot'];seeds=protocol['seeds'];tasks=cfg['tasks']
    assert seeds==[6201,6202,6203] and len(tasks)==2
    for name,h in binding['source_hashes'].items():assert core.digest(snap/name)==h,name
    assert core.digest(snap/'protocol.json')==binding['protocol_sha256']
    rows=list(core.rows(run/'records.jsonl'));assert len(rows)==1668
    key=lambda r:(r['task'],r['seed'],r['stage'],r['arm'],r['iteration'],r['unit'])
    records={key(r):r for r in rows};assert len(records)==len(rows),'Duplicate rollout identities'
    expected=set()
    for task in tasks:
      for seed in seeds:
        for gen in range(cfg['generations']):
          for arm in ['es','search']:
            for candidate in range(cfg['population']):
              for identity in cfg['train_identities'][2*gen:2*gen+2]:
                expected.add((task,seed,'adapt',arm,gen*cfg['population']+candidate,identity))
        for arm in ['base','search','es']:
          for identity in range(cfg['test_identities']):expected.add((task,seed,'heldout',arm,0,identity))
    assert set(records)==expected,'Missing, extra, or unexpected rollouts'
    initial={};train_states=collections.defaultdict(set);test_states=collections.defaultdict(set)
    for r in rows:
        assert r['dataset']==(cfg['train_dataset'] if r['stage']=='adapt' else 'test')
        theta=np.asarray(r['theta'],dtype=np.float64);assert theta.shape==(2,7) and np.isfinite(theta).all()
        assert isinstance(r['success'],bool)
        k=(r['task'],r['dataset'],r['unit']);h=(r['initial_rgb_sha256'],r['initial_state_sha256'])
        if k in initial:assert initial[k]==h,'Initial states differ across paired conditions'
        initial[k]=h
        (train_states if r['stage']=='adapt' else test_states)[r['task']].add(h)
    overlap={task:len(train_states[task]&test_states[task]) for task in tasks}
    assert not any(overlap.values()),'Train/test initial-state overlap'

    updates=list(core.rows(run/'updates.jsonl'));logs={(r['task'],r['seed'],r['arm'],r['generation']):r for r in updates}
    assert len(logs)==len(updates)==48
    gradients=[];actor_stats=[]
    for task in tasks:
      for seed in seeds:
        rng=np.random.default_rng(seed);theta=np.zeros((2,7));best=np.zeros((2,7));best_return=-1.
        for gen in range(cfg['generations']):
            eps=rng.normal(size=(cfg['population']//2,2,7));noise=np.stack([eps,-eps],axis=1).reshape(cfg['population'],2,7)
            ids=cfg['train_identities'][2*gen:2*gen+2]
            log=logs[task,seed,'es',gen]
            np.testing.assert_array_equal(log['theta_before'],theta)
            np.testing.assert_array_equal(log['epsilon'],noise)
            returns={}
            for arm in ['es','search']:
                vals=[]
                for candidate in range(cfg['population']):
                    actor=(theta if arm=='es' else np.zeros((2,7)))+cfg['sigma']*noise[candidate]
                    trial=[records[task,seed,'adapt',arm,gen*cfg['population']+candidate,identity] for identity in ids]
                    for r in trial:np.testing.assert_array_equal(r['theta'],actor)
                    value=float(np.mean([r['success'] for r in trial]));vals.append(value)
                    if arm=='search' and value>best_return:best_return=value;best=actor.copy()
                np.testing.assert_array_equal(vals,logs[task,seed,arm,gen]['returns'])
                assert logs[task,seed,arm,gen]['dataset']==cfg['train_dataset']
                assert logs[task,seed,arm,gen]['train_ids']==ids
                returns[arm]=np.asarray(vals)
            grad=((returns['es'][0::2]-returns['es'][1::2])[:,None,None]*noise[0::2]).mean(0)/(2*cfg['sigma'])
            np.testing.assert_array_equal(grad,log['gradient'])
            theta=np.clip(theta+cfg['learning_rate']*grad,-2.,2.)
            np.testing.assert_array_equal(theta,log['theta_after'])
            gradients.append(dict(task=task,seed=seed,generation=gen,norm=float(np.linalg.norm(grad))))
        saved=load(run/f'actor_{task}_{seed}.json')
        np.testing.assert_array_equal(saved['es'],theta);np.testing.assert_array_equal(saved['search'],best)
        assert saved['base_parameters_unchanged']
        for arm,actor in [('base',np.zeros((2,7))),('search',best),('es',theta)]:
            for identity in range(cfg['test_identities']):np.testing.assert_array_equal(records[task,seed,'heldout',arm,0,identity]['theta'],actor)
        actor_stats.append(dict(task=task,seed=seed,es_parameter_norm=float(np.linalg.norm(theta)),search_parameter_norm=float(np.linalg.norm(best))))

    parent=load(run/'resume_provenance.json');parent_dir=Path(parent['parent'])
    assert core.digest(parent_dir/'records.jsonl')==parent['records_sha256']
    assert core.digest(parent_dir/'binding.json')==parent['binding_sha256']
    parent_rows=list(core.rows(parent_dir/'records.jsonl'));assert len(parent_rows)==850
    inherited={key(r) for r in parent_rows};assert len(inherited)==850
    for r in parent_rows:
        now=dict(records[key(r)]);assert now.pop('reused_from')==str(parent_dir);assert now==r
    assert {key(r) for r in rows if r.get('reused_from')}==inherited
    parent_source=base/'snapshots'/parent_dir.name/'e4_robot.py'
    assert core.digest(parent_source)==parent['parent_source_sha256']=='20d5cd1c97c56e1ea37f56aa81f0832bddcdd63387cb244f4cfed0ce67fd6713'

    action_counts=collections.Counter();action_hashes={};max_residual=0.;orphan_parent=0;parent_segment=-1
    for path,is_parent in [(Path(parent['inherited_actions']),True),(run/'actions.jsonl.gz',False)]:
        action_hashes[str(path)]=core.digest(path)
        if is_parent:assert action_hashes[str(path)]==parent['inherited_actions_sha256']
        for r in core.rows(path):
            if is_parent and 'trial_seed' not in r:
                # The pinned original source streamed episode blocks without
                # outer-trial tags. Reconcile their order and every call against
                # the original completed records, not inferred seed counts.
                if r['policy_call']==0:parent_segment+=1
                if parent_segment>=len(parent_rows):orphan_parent+=1;continue
                assert parent_segment>=0
                reference=parent_rows[parent_segment];k=key(reference)
                assert (r['task'],r['dataset'],r['episode'])==(reference['task'],reference['dataset'],reference['unit'])
            else:
                k=(r['task'],r['trial_seed'],r['trial_stage'],r['trial_arm'],r['trial_iteration'],r['episode'])
                if is_parent and k not in inherited:orphan_parent+=1;continue
            assert k in records and (k in inherited)==is_parent
            theta=np.asarray(records[k]['theta'],dtype=np.float64)
            assert r['residual_theta_sha256']==hashlib.sha256(theta.tobytes()).hexdigest()
            assert np.isfinite(r['residual_max']) and 0<=r['residual_max']<=cfg['residual_scale']+1e-7
            assert r['dataset']==records[k]['dataset']
            assert r['mode']=='full' and not r['reads_blocked'] and r['writes_unchanged']
            assert r['policy_call']==action_counts[k],'Missing or reordered policy calls'
            action_counts[k]+=1;max_residual=max(max_residual,r['residual_max'])
    assert set(action_counts)==set(records)
    assert all(action_counts[k]==r['policy_calls'] for k,r in records.items()),'Policy-call count differs from completed episode'

    summary=load(base/'analysis/summary.json');published=summary['reports']['E4_robot'];computed={'accuracy':[],'paired_effect':[],'es_vs_search':[]}
    seed_scores=[]
    for task in tasks:
        # Preserve the frozen analyzer's lexicographic string-identity axis.
        # Reordering rows preserves point estimates but changes finite-draw
        # bootstrap indices for the fixed RNG; do not choose a new interval.
        identities=sorted(range(cfg['test_identities']),key=str)
        matrices={arm:np.array([[records[task,seed,'heldout',arm,0,i]['success'] for i in identities] for seed in seeds],dtype=float) for arm in ['base','search','es']}
        for arm,m in matrices.items():
            computed['accuracy'].append(dict(key=dict(task=task,arm=arm,stage='heldout'),**core.crossed_interval(m)))
            seed_scores.extend(dict(task=task,arm=arm,seed=seed,successes=int(m[j].sum()),episodes=m.shape[1]) for j,seed in enumerate(seeds))
        for endpoint,reference in [('paired_effect','base'),('es_vs_search','search')]:
            computed[endpoint].append(dict(key=dict(task=task,stage='heldout'),**core.crossed_interval(matrices['es']-matrices[reference])))
    for endpoint,items in computed.items():
        assert len(published[endpoint])==len(items)
        for item in items:
            match=next(v for v in published[endpoint] if v['key']==item['key'])
            assert match['seeds']==3 and match['units']==50
            np.testing.assert_allclose([item['mean'],item['seed_sd'],*item['ci95']],[match['mean'],match['seed_sd'],*match['ci95']],atol=1e-14,rtol=0)
    report=dict(status='passed',eligible_primary=True,formal_rollouts=len(rows),adaptation_rollouts=sum(r['stage']=='adapt' for r in rows),heldout_rollouts=sum(r['stage']=='heldout' for r in rows),reconciled_cached_rollouts=len(inherited),source_hashes_verified=len(binding['source_hashes']),tasks=tasks,seeds=seeds,heldout_identities_per_task=50,independent_pretrained_checkpoints=1,train_test_initial_state_overlap=overlap,update_generations=len(gradients),nonzero_gradients=sum(x['norm']>0 for x in gradients),zero_gradients=sum(x['norm']==0 for x in gradients),policy_calls_checked=sum(action_counts.values()),maximum_observed_residual=max_residual,residual_bound=cfg['residual_scale'],orphan_parent_action_records_excluded=orphan_parent,statistics_verified=10,scalar_estimates_verified=40,seed_scores=seed_scores,actor_stats=actor_stats,gradients=gradients,estimates=computed,action_log_hashes=action_hashes,records_sha256=core.digest(run/'records.jsonl'),updates_sha256=core.digest(run/'updates.jsonl'),summary_sha256=core.digest(base/'analysis/summary.json'),audit_code_sha256=core.digest(Path(__file__)),model_calls=0,training_runs=0)
    out.mkdir(parents=True,exist_ok=True);core.save(out/'quality_audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['seed_scores','actor_stats','gradients','estimates','action_log_hashes']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--out',required=True);main(p.parse_args())
