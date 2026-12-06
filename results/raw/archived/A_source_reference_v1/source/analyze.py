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
            acc=[];nll=[];ent=[];ece=[]
            for step in [0,4]:
                p=np.array([by[i,step]['probabilities'][method] for i in range(500)]);y=np.array([by[i,step]['target'] for i in range(500)])
                correct=p.argmax(-1)==y;confidence=p.max(-1)
                score=0.
                bins=np.minimum((confidence*10).astype(int),9)
                for index in range(10):
                    mask=bins==index
                    if mask.any():score+=mask.mean()*abs(confidence[mask].mean()-correct[mask].mean())
                acc.append(correct);nll.append(None if method=='selected_hard_vote' else float(-np.log(p[np.arange(500),y].clip(np.finfo(float).tiny)).mean()));ece.append(None if method=='selected_hard_vote' else float(score))
                ent.append(float(np.mean([by[i,step]['marginal_entropy'] for i in range(500)])))
            diff=acc[1].astype(float)-acc[0];rng=np.random.default_rng(121005)
            boot=diff[rng.integers(500,size=(5000,500))].mean(1)
            output[method]={'accuracy':[float(x.mean()) for x in acc],'gain':float(diff.mean()),'gain_interval':np.quantile(boot,[.025,.975]).tolist(),'nll':nll,'ECE10':ece,'marginal_entropy':ent,'introduced_error_rate':float((acc[0]&~acc[1]).sum()/max(acc[0].sum(),1)),'recovered_error_rate':float((~acc[0]&acc[1]).sum()/max((~acc[0]).sum(),1))}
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

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['native','language','vision','history']);p.add_argument('root');a=p.parse_args();globals()[a.kind](Path(a.root))
