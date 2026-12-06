"""Post-hoc paired error transitions from completed E4 records; no model calls."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json
import numpy as np

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def summarize(before,after,draws=3000,seed=9271):
    b=np.asarray(before,dtype=bool);a=np.asarray(after,dtype=bool)
    if b.shape!=a.shape or b.ndim!=2:raise ValueError('Need paired seed-by-identity arrays')
    n=b.size;wc=(~b)&a;cw=b&(~a)
    wrong=int((~b).sum());right=int(b.sum())
    correction=float(wc.sum()/wrong) if wrong else None
    regression=float(cw.sum()/right) if right else None
    gain=float(a.mean()-b.mean())
    assert abs(gain-(wc.mean()-cw.mean()))<1e-12
    if wrong and right:assert abs(gain-((1-b.mean())*correction-b.mean()*regression))<1e-12
    samples={k:[] for k in ['correction','regression','corrected_mass','introduced_mass','net_gain']}
    rng=np.random.default_rng(seed)
    for start in range(0,draws,256):
        count=min(256,draws-start)
        si=rng.integers(b.shape[0],size=(count,b.shape[0]));ui=rng.integers(b.shape[1],size=(count,b.shape[1]))
        x=b[si[:,:,None],ui[:,None,:]];y=a[si[:,:,None],ui[:,None,:]]
        fix=((~x)&y).sum((1,2));brk=(x&(~y)).sum((1,2));den_wrong=(~x).sum((1,2));den_right=x.sum((1,2))
        samples['correction'].extend((fix[den_wrong>0]/den_wrong[den_wrong>0]).tolist())
        samples['regression'].extend((brk[den_right>0]/den_right[den_right>0]).tolist())
        samples['corrected_mass'].extend((fix/n).tolist());samples['introduced_mass'].extend((brk/n).tolist());samples['net_gain'].extend(((fix-brk)/n).tolist())
    values=dict(correction=correction,regression=regression,corrected_mass=float(wc.mean()),introduced_mass=float(cw.mean()),net_gain=gain)
    metrics={k:dict(mean=v,ci95=np.quantile(samples[k],[.025,.975]).tolist() if samples[k] else None,valid_bootstrap_draws=len(samples[k]),undefined_bootstrap_draws=draws-len(samples[k])) for k,v in values.items()}
    # An all-zero resampled event cannot establish a zero population rate.
    # With the same frozen prediction across seeds, bound the event that ANY
    # observed seed changes a given eligible identity. This also bounds the
    # pooled rate, conditional on those trained seeds and iid query identities.
    for name,eligible,events in [('correction',~b,wc),('regression',b,cw)]:
        metrics[name]['interval_method']='crossed_percentile_95'
        if metrics[name]['mean'] in [0,1] and np.array_equal(b,np.broadcast_to(b[0],b.shape)):
            m=int(eligible[0].sum())
            if m:
                metrics[name]['bootstrap_ci95']=metrics[name]['ci95']
                boundary=float(1-.05**(1/m))
                metrics[name]['ci95']=[0.,boundary] if metrics[name]['mean']==0 else [1-boundary,1.]
                metrics[name]['interval_method']='one_sided_95_identity_event_bound; conditional_on_trained_seeds_and_iid_queries'
                metrics[name]['bound_event']='any_observed_seed_transition' if metrics[name]['mean']==0 else 'any_observed_seed_nontransition'
                metrics[name]['bound_identities']=m
    return dict(frozen_accuracy=float(b.mean()),updated_accuracy=float(a.mean()),counts=dict(correct_correct=int((b&a).sum()),correct_wrong=int(cw.sum()),wrong_correct=int(wc.sum()),wrong_wrong=int(((~b)&(~a)).sum()),base_correct=right,base_wrong=wrong,paired_state_queries=n),metrics=metrics)

def main(args):
    results=Path(args.results);out=Path(args.out)
    if out.exists():raise FileExistsError('Use a new immutable diagnostic directory: '+str(out))
    out.mkdir(parents=True)
    cases=[];inputs=[];pairs=[]
    published=json.loads(Path(args.expected_summary).read_text()) if args.expected_summary else None
    for modality,job in [('text','feedback_00_main_v2'),('vision','feedback_vision_00_main_v3')]:
        root=results/job;status=json.loads((root/'status.json').read_text());binding=json.loads((root/'binding.json').read_text())
        assert status['state']=='complete' and not status['pilot']
        assert binding['protocol']['E4']['cohort_offset']==3000000
        raw=root/'records.jsonl.gz';data={}
        with gzip.open(raw,'rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                if r['split'] not in ['fresh','shift'] or r['method'] not in ['frozen_single','updated_single']:continue
                key=(r['feedback'],r['split'],r['seed'],r['unit'],r['method'])
                assert key not in data,'Duplicate prediction record'
                assert r['correct']==(r['prediction']==r['target'])
                data[key]=r
        for feedback in ['agreement','verifier','corrupted_verifier']:
            for split in ['fresh','shift']:
                cells={k:v for k,v in data.items() if k[0]==feedback and k[1]==split}
                seeds=sorted({k[2] for k in cells});units=sorted({k[3] for k in cells})
                assert seeds==[6201,6202,6203] and len(units)==128
                before=[];after=[]
                for seed in seeds:
                    x=[];y=[]
                    for unit in units:
                        b=cells[feedback,split,seed,unit,'frozen_single'];a=cells[feedback,split,seed,unit,'updated_single']
                        assert b['target']==a['target']
                        x.append(b['correct']);y.append(a['correct'])
                        pairs.append(dict(modality=modality,feedback=feedback,split=split,seed=seed,unit=unit,before=b['correct'],after=a['correct']))
                    before.append(x);after.append(y)
                item=dict(modality=modality,feedback=feedback,split=split,seeds=seeds,identities=len(units),**summarize(before,after))
                if published:
                    endpoint=published['reports']['E4_'+modality]['paired_effect']
                    matches=[v for v in endpoint if v['key'].get('feedback')==feedback and v['key'].get('split')==split]
                    assert len(matches)==1,'Expected one modality-specific paired effect'
                    expected=matches[0]
                    net=item['metrics']['net_gain']
                    assert abs(net['mean']-expected['mean'])<1e-12
                    assert np.allclose(net['ci95'],expected['ci95'],rtol=0,atol=1e-12)
                cases.append(item)
        inputs.append(dict(job=job,records_sha256=digest(raw),binding_sha256=digest(root/'binding.json'),cohort_offset=3000000,source_hashes=binding['source_hashes']))
    with gzip.open(out/'paired_transitions.jsonl.gz','xt',encoding='utf-8') as f:
        for row in pairs:f.write(json.dumps(row,separators=(',',':'))+'\n')
    report=dict(status='complete',analysis='post_hoc_error_transition_diagnostic',model_calls=0,training_runs=0,independent_units='three adapter seeds crossed with 128 shared identities per split; 384 state-query pairs are not 384 independent examples',bootstrap=dict(draws=3000,seed=9271,scheme='crossed seed-by-identity, with all transition metrics using the same resamples',conditional_rates='Undefined denominator draws omitted only for that conditional rate and counted explicitly; net gain always uses every draw'),code_sha256=digest(__file__),inputs=inputs,cases=cases,interpretation='Conditional correction and regression rates have different denominators. Net gain equals corrected mass minus introduced mass, or (1-base_accuracy)*correction-base_accuracy*regression. Single-update transitions do not measure compounding or an improved improver.')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    flat=[]
    for item in cases:
        row={k:item[k] for k in ['modality','feedback','split','identities']};row.update(item['counts'])
        for name,v in item['metrics'].items():
            row[name]=v['mean'];row[name+'_low']=v['ci95'][0] if v['ci95'] else None;row[name+'_high']=v['ci95'][1] if v['ci95'] else None
        flat.append(row)
    with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(json.dumps(dict(status='complete',cases=len(cases),paired_records=len(pairs),model_calls=0,output=str(out))))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',required=True);p.add_argument('--out',required=True);p.add_argument('--expected-summary');main(p.parse_args())
