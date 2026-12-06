"""Paired summaries. Development records are excluded by construction."""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from common import save

def read(path):
    with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]

def native(root):
    rows=[r for p in root.glob('*/predictions.jsonl.gz') for r in read(p)]
    assert len(rows)==40000 and not any(r['development'] for r in rows)
    seeds=sorted({r['source_seed'] for r in rows});families=['association','rule','composition','random_table']
    report={'kind':'measured','records':len(rows),'queries_per_episode':16,'source_seeds':seeds,'families':{},'resampling':'paired crossed source-seed and task-cluster resampling; 2000 replicates'}
    rng=np.random.default_rng(121003)
    for family in families:
        part=[r for r in rows if r['family']==family]
        keys=sorted({r['episode'] for r in part});assert len(keys)==500
        shape=(5,2,2,500)
        metrics={name:np.empty(shape) for name in ['raw_accuracy','calibrated_accuracy','raw_nll','calibrated_nll','zero_accuracy','probe_accuracy','support_probe_accuracy','complement_accuracy','complement_factual_accuracy','inner_initial','inner_final']}
        clusters={r['episode']:r['cluster'] for r in part}
        for r in part:
            i=(seeds.index(r['source_seed']),int(r['source_update']=='diagonal'),int(r['deployment_update']=='diagonal'),keys.index(r['episode']))
            target=np.array(r['targets'])
            for name in ['raw','calibrated']:
                l=np.array(r['logits'][name]);p=np.exp(l-l.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
                metrics[name+'_accuracy'][i]=np.mean(l.argmax(-1)==target)
                metrics[name+'_nll'][i]=-np.log(np.maximum(p[np.arange(len(target)),target],1e-15)).mean()
            for field,label in [('zero_write','zero_accuracy'),('key_probe','probe_accuracy')]:metrics[label][i]=np.mean(np.argmax(r['logits'][field],-1)==target)
            prediction=np.argmax(r['logits']['valid_complement_state'],-1)
            metrics['complement_accuracy'][i]=np.mean(prediction==1-target)
            metrics['complement_factual_accuracy'][i]=np.mean(prediction==target)
            metrics['support_probe_accuracy'][i]=r['support_probe_accuracy']
            metrics['inner_initial'][i]=r['local_loss'][0];metrics['inner_final'][i]=r['local_loss'][-1]
        # Identical rule identities remain one resampling cluster across all models.
        unique=sorted(set(clusters.values()));group=np.array([unique.index(clusters[k]) for k in keys])
        counts=np.bincount(group,minlength=len(unique))
        seed_weights=rng.multinomial(5,np.ones(5)/5,size=2000)/5
        group_weights=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)
        episode_weights=group_weights[:,group];episode_weights=episode_weights/episode_weights.sum(1,keepdims=True)
        estimates={}
        for name,values in metrics.items():
            boots=np.einsum('bs,sijq,bq->bij',seed_weights,values,episode_weights,optimize=True)
            mean=values.mean((0,3));ci=np.quantile(boots,[.025,.975],axis=0)
            estimates[name]={'matrix':mean.tolist(),'intervals':np.moveaxis(ci,0,-1).tolist()}
            if name in ['raw_accuracy','calibrated_accuracy','raw_nll','calibrated_nll']:
                interaction=mean[0,0]-mean[0,1]-mean[1,0]+mean[1,1]
                ib=boots[:,0,0]-boots[:,0,1]-boots[:,1,0]+boots[:,1,1]
                estimates[name]['interaction']=float(interaction);estimates[name]['interaction_interval']=np.quantile(ib,[.025,.975]).tolist()
        report['families'][family]={'episodes':500,'task_clusters':len(unique),'estimates':estimates}
    summaries=[json.loads(p.read_text()) for p in root.glob('*/evaluation_summary.json')]
    report['maximum_cuda_mib']=max(r['peak_cuda_mib'] for r in summaries)
    save(root/'analysis.json',report)
    print(json.dumps({family:{k:report['families'][family]['estimates'][k]['matrix'] for k in ['raw_accuracy','calibrated_accuracy','probe_accuracy','complement_accuracy']} for family in families},indent=2))

def language(root):
    rows=read(root/'predictions.jsonl.gz');assert not any(r['development'] for r in rows)
    assert len(rows)==7680
    groups={};report={'kind':'measured','records':len(rows),'families':{}}
    for r in rows:
        key=(r['task'],r['draw'],r['verbalizer'],r['query_id'])
        groups.setdefault(key,{})[r['condition']]=r
    assert len(groups)==2560 and all(set(x)=={'frozen_icl','correct_support','shuffled_labels'} for x in groups.values())
    for family in ['pair','composition']:
        for verbalizer in ['AB','nonce','pooled']:
            subset=[v for k,v in groups.items() if v['frozen_icl']['family']==family and (verbalizer=='pooled' or k[2]==verbalizer)]
            tasks=sorted({v['frozen_icl']['task'] for v in subset});stats={}
            for scoring in ['likelihood','generation']:
                values=[]
                for task in tasks:
                    records=[v for v in subset if v['frozen_icl']['task']==task]
                    values.append([np.mean([(np.argmax(v[c]['candidate_log_likelihoods']) if scoring=='likelihood' else v[c]['generated_class'])==v[c]['target'] for v in records]) for c in ['frozen_icl','correct_support','shuffled_labels']])
                values=np.array(values);rng=np.random.default_rng(121004)
                boot=values[rng.integers(len(tasks),size=(5000,len(tasks)))].mean(1)
                gains=values.mean(0)-values.mean(0)[0];gb=boot-boot[:,0:1]
                stats[scoring]={'accuracy':values.mean(0).tolist(),'gain':gains.tolist(),'gain_intervals':np.quantile(gb,[.025,.975],axis=0).T.tolist(),'tasks':len(tasks)}
            report['families'][family+'_'+verbalizer]=stats
    report['parse_rate']=float(np.mean([r['generated_class'] is not None for r in rows]))
    save(root/'analysis.json',report);print(json.dumps(report,indent=2))

def vision(root):
    rows=read(root/'predictions.jsonl.gz');assert len(rows)==3000 and not any(r['development'] for r in rows)
    report={'kind':'measured','scenes':500,'records':3000,'conditions':{}}
    for condition in ['preserved','erased','counterfactual']:
        by={(r['scene'],r['updates']):r for r in rows if r['condition']==condition}
        output={}
        for method in ['original','all_probability','selected_probability','selected_hard_vote']:
            acc=[];nll=[];ent=[];ece=[];nll_rows=[]
            for step in [0,4]:
                p=np.array([by[i,step]['probabilities'][method] for i in range(500)]);y=np.array([by[i,step]['target'] for i in range(500)])
                correct=p.argmax(-1)==y;confidence=p.max(-1)
                score=0.
                bins=np.minimum((confidence*10).astype(int),9)
                for index in range(10):
                    mask=bins==index
                    if mask.any():score+=mask.mean()*abs(confidence[mask].mean()-correct[mask].mean())
                per_loss=-np.log(p[np.arange(500),y].clip(np.finfo(float).tiny))
                nll_rows.append(per_loss)
                acc.append(correct);nll.append(None if method=='selected_hard_vote' else float(per_loss.mean()));ece.append(None if method=='selected_hard_vote' else float(score))
                ent.append(float(np.mean([by[i,step]['marginal_entropy'] for i in range(500)])))
            diff=acc[1].astype(float)-acc[0];rng=np.random.default_rng(121005)
            indices=rng.integers(500,size=(5000,500));boot=diff[indices].mean(1)
            interval=np.quantile(boot,[.025,.975]).tolist();interval_method='paired image bootstrap'
            if not np.any(diff):
                bound=1-.05**(1/500);interval=[-bound,bound]
                interval_method='conservative exact no-change bound through total outcome-turnover probability'
            loss_difference=nll_rows[1]-nll_rows[0]
            output[method]={'accuracy':[float(x.mean()) for x in acc],'gain':float(diff.mean()),'gain_interval':interval,'gain_interval_method':interval_method,'nll':nll,'nll_difference_interval':None if method=='selected_hard_vote' else np.quantile(loss_difference[indices].mean(1),[.025,.975]).tolist(),'ECE10':ece,'marginal_entropy':ent,'introduced_error_rate':float((acc[0]&~acc[1]).sum()/max(acc[0].sum(),1)),'recovered_error_rate':float((~acc[0]&acc[1]).sum()/max((~acc[0]).sum(),1))}
        report['conditions'][condition]=output
    save(root/'analysis.json',report);print(json.dumps(report,indent=2))

def history(root):
    rows=read(root/'probes.jsonl.gz');assert len(rows)==64000 and not any(r['development'] for r in rows)
    report={'kind':'measured','records':len(rows),'probe_images_per_domain':200,'stream_order_seeds':5,'contrasts':{},'resampling':'5000 paired crossed resamples of stream-order seeds and probe identities, conditional on the two collections and fixed class set'}
    seeds=sorted({r['seed'] for r in rows})
    for correlation in ['iid','class_runs']:
        for schedule in ['AAAA','AABB','ABBA','ABAB']:
            for scope in ['current','other']:
                current=int(schedule[-1]=='B');domain=current if scope=='current' else 1-current
                part=[r for r in rows if r['correlation']==correlation and r['schedule']==schedule and r['block']==3 and r['probe_domain']==domain]
                assert len(part)==1000
                identities=sorted({r['identity'] for r in part});assert len(identities)==200
                methods=sorted(part[0]['logits']);matrix={m:np.empty((5,200)) for m in methods}
                for r in part:
                    i,j=seeds.index(r['seed']),identities.index(r['identity'])
                    for m in methods:matrix[m][i,j]=np.argmax(r['logits'][m])==r['target']
                rng=np.random.default_rng(121006)
                sw=rng.multinomial(5,np.ones(5)/5,size=5000)/5
                qw=rng.multinomial(200,np.ones(200)/200,size=5000)/200
                output={}
                for m,values in matrix.items():
                    delta=values-matrix['reset'];boot=np.einsum('bs,sq,bq->b',sw,delta,qw,optimize=True)
                    output[m]={'accuracy':float(values.mean()),'minus_reset':float(delta.mean()),'interval':np.quantile(boot,[.025,.975]).tolist()}
                report['contrasts'][correlation+'_'+schedule+'_'+scope]=output
    save(root/'analysis.json',report)
    print(json.dumps({k:{m:v[m] for m in ['frozen','reset','retain','observed_route','oracle_route']} for k,v in report['contrasts'].items() if k.endswith('_current')},indent=2))

def source_floor(root):
    rows=read(root/'predictions.jsonl.gz');assert len(rows)==10000
    seeds=sorted({r['source_seed'] for r in rows});keys=sorted({r['episode'] for r in rows})
    matrix=np.empty((5,2,2,500));reference=[]
    for r in rows:
        index=(seeds.index(r['source_seed']),int(r['source_update']=='diagonal'),int(r['deployment_update']=='diagonal'),keys.index(r['episode']))
        matrix[index]=np.mean(np.argmax(r['logits'],axis=-1)==r['targets'])
        reference.append(np.array_equal(r['parity_prior_prediction'],r['targets']))
    report={'kind':'posthoc_source_family_positive_control','records':len(rows),'source_rule_accuracy_matrix':matrix.mean((0,3)).tolist(),'parity_reference_accuracy':float(np.mean(reference)),'source_checkpoint_updates':'No retraining or calibration revision', 'selection_audit':json.loads((root/'checkpoint_selection_audit.json').read_text())}
    save(root/'analysis.json',report);print(json.dumps(report,indent=2))

def robot(root):
    """Paired live outcomes, keeping physical lift coverage distinct from choice."""
    import hashlib
    experiment=root/'robot_main_v1'
    assert json.loads((experiment/'status.json').read_text())['state']=='complete'
    final=json.loads((root/'server_run_v5/final_parameter_check.json').read_text())
    preflight=json.loads((root/'server_run_v5/read_control_preflight.json').read_text())
    assert final['status']=='passed' and final['before']==final['after'] and preflight['status']=='passed'
    rows=[json.loads(line) for line in (experiment/'episodes.jsonl').read_text().splitlines()]
    assert len(rows)==220 and not any(x['development'] for x in rows)
    assert all(x['dataset']=='test' for x in rows)
    by={(x['task'],x['episode'],x['mode']):x for x in rows}
    assert len(by)==220
    tasks=['VideoUnmaskSwap','PickHighlight'];rng=np.random.default_rng(121207)
    output={'kind':'measured_live_read_access','episodes':220,'unique_task_episode_units':100,
        'resampling':'5000 paired episode resamples within each of the two fixed tasks; one released checkpoint, no source-seed or task-population claim',
        'tasks':{},'preflight':preflight,'parameters_unchanged':True,'repeatability':{},
        'input_hashes':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [experiment/'episodes.jsonl',experiment/'actions.jsonl.gz',root/'server_run_v5/read_control_preflight.json',root/'server_run_v5/final_parameter_check.json']}}
    def contrast(delta):
        delta=np.asarray(delta,dtype=float)
        if not np.any(delta):
            u=1-.05**(1/len(delta))
            return dict(effect=0.,interval=[-u,u],method='conservative exact no-change bound through total paired outcome-turnover probability')
        indices=rng.integers(len(delta),size=(5000,len(delta)))
        return dict(effect=float(delta.mean()),interval=np.quantile(delta[indices].mean(1),[.025,.975]).tolist(),method='paired episode bootstrap')
    for task in tasks:
        primary=[[by[task,i,mode] for mode in ['full','blocked']] for i in range(50)]
        assert all(p[0]['initial_rgb_sha256']==p[1]['initial_rgb_sha256'] for p in primary)
        for i,pair in enumerate(primary):
            states=[np.load(experiment/f'{task}_{i}_{m}_initial.npz')['states'] for m in ['full','blocked']]
            np.testing.assert_allclose(*states,atol=1e-6,rtol=1e-6)
        summary={}
        for mode in ['full','blocked']:
            values=[by[task,i,mode] for i in range(50)]
            events=[x['first_manipulation'] for x in values if x['first_manipulation'] is not None]
            unambiguous=[x for x in events if x['unambiguous']]
            correct=[x for x in values if x['first_manipulation'] and x['first_manipulation']['unambiguous'] and x['first_manipulation']['target_correct']]
            summary[mode]=dict(n=50,successes=sum(x['success'] for x in values),success_rate=float(np.mean([x['success'] for x in values])),
                first_lift_events=len(events),unambiguous_first_lifts=len(unambiguous),first_lift_coverage=len(events)/50,
                correct_first_lifts=len(correct),correct_target_membership_given_unambiguous_lift=float(np.mean([x['target_correct'] for x in unambiguous])) if unambiguous else None,
                completed_given_correct_first_lift=float(np.mean([x['success'] for x in correct])) if correct else None,
                correct_first_lift_without_completion=sum(not x['success'] for x in correct),
                median_execution_steps=float(np.median([x['execution_steps'] for x in values])),
                median_seconds=float(np.median([x['seconds'] for x in values])),
                mean_maximum_stage=float(np.mean([x['maximum_task_stage'] for x in values])))
        delta=np.array([int(p[0]['success'])-int(p[1]['success']) for p in primary])
        summary['full_minus_blocked_success']=contrast(delta)
        summary['discordant_pairs']=dict(full_only=int((delta==1).sum()),blocked_only=int((delta==-1).sum()))
        output['tasks'][task]=summary
        repeats=[[by[task,i,m] for m in ['full','replica']] for i in range(10)]
        assert all(p[0]['initial_rgb_sha256']==p[1]['initial_rgb_sha256'] for p in repeats)
        output['repeatability'][task]=dict(episodes=10,completion_disagreements=sum(p[0]['success']!=p[1]['success'] for p in repeats),
            first_lift_identity_disagreements=sum((p[0]['first_manipulation'] or {}).get('objects')!=(p[1]['first_manipulation'] or {}).get('objects') for p in repeats),
            execution_step_disagreements=sum(p[0]['execution_steps']!=p[1]['execution_steps'] for p in repeats))
    # These are action records in live trajectories, not teacher actions.
    actions=read(experiment/'actions.jsonl.gz');action_by={}
    for x in actions:
        assert x['writes_unchanged'] and x['reads_blocked']==(x['mode']=='blocked')
        plan=np.array(x['action_chunk']);assert plan.shape==(20,8) and np.isfinite(plan).all()
        key=x['task'],x['episode'],x['mode'];action_by.setdefault(key,[]).append(x)
    assert len(actions)==sum(x['policy_calls'] for x in rows) and len(action_by)==220
    for key,values in action_by.items():
        assert [x['policy_call'] for x in values]==list(range(len(values)))
        assert len(values)==by[key]['policy_calls']
    for task in tasks:
        diffs=[];exact=0
        for i in range(10):
            full=action_by[task,i,'full'];replica=action_by[task,i,'replica']
            diffs.append(float(np.max(np.abs(np.array(full[0]['action_chunk'])-np.array(replica[0]['action_chunk'])))))
            exact+=len(full)==len(replica) and all(a['action_chunk']==b['action_chunk'] for a,b in zip(full,replica))
        output['repeatability'][task].update(first_chunk_max_absolute_difference=max(diffs),entire_action_sequence_exact=exact)
    # Pool only over these fixed two tasks, preserving paired identity within task.
    delta=np.array([[int(by[t,i,'full']['success'])-int(by[t,i,'blocked']['success']) for i in range(50)] for t in tasks])
    indices=rng.integers(50,size=(5000,2,50))
    boots=np.take_along_axis(np.broadcast_to(delta,(5000,2,50)),indices,axis=2).mean((1,2))
    interval=np.quantile(boots,[.025,.975]).tolist()
    if not np.any(delta):
        u=1-.05**.01;interval=[-u,u]
    output['pooled_fixed_tasks']={'full_minus_blocked_success':float(delta.mean()),'interval':interval}
    output['initial_pairing']={'primary_pairs':100,'repeat_pairs':20,'initial_states_matched_within':1e-6,'initial_RGB_history_hashes_exact':True}
    output['cost']={'live_policy_calls':len(actions),'sum_episode_timed_sections_seconds':sum(x['seconds'] for x in rows),
        'whole_client_run_seconds':json.loads((experiment/'status.json').read_text())['seconds'],
        'median_official_dispatch_timer_ms':float(np.median([x['infer_time_ms'] for x in actions])),
        'timer_limitation':'The official timer excludes history preparation and stops before conversion to NumPy synchronizes JAX. It is a dispatch diagnostic, not end-to-end inference latency. Episode wall times include actual execution and transport; whole-client timing also includes environment construction and final source-parameter verification.'}
    output['scope']='Whole-interface ablation may be out of distribution. It does not identify which historical fact is read or isolate intention from execution. First-lift membership is conditional on a physical event and is not latent decision accuracy.'
    save(root/'analysis.json',output)
    print(json.dumps({k:v for k,v in output.items() if k not in ['input_hashes','preflight']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['native','language','vision','history','source_floor','robot']);p.add_argument('root');a=p.parse_args();globals()[a.kind](Path(a.root))
