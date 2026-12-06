"""Publish only complete, nonpilot cohorts with the frozen repetition count."""
from collections import defaultdict
from pathlib import Path
import argparse,csv,json
import numpy as np
from core import rows,save,crossed_interval,config,BASE

def reduce_records(files,filters,group,unit,measure):
    cells=defaultdict(lambda:defaultdict(list))
    for path in files:
        for r in rows(path):
            if not all(r.get(k)==v for k,v in filters.items()):continue
            value=measure(r)
            if value is None:continue
            key=tuple((k,str(r[k])) for k in group)
            cells[key][(r['seed'],unit(r))].extend(value if isinstance(value,list) else [float(value)])
    return {key:{pair:float(np.mean(v)) for pair,v in values.items()} for key,values in cells.items()}

def summarize(cells,expected=3):
    output=[]
    for key,cell in cells.items():
        seeds=sorted({x[0] for x in cell});units=sorted({str(x[1]) for x in cell})
        normalized={(s,str(u)):v for (s,u),v in cell.items()}
        if len(seeds)!=expected:continue
        if any((s,u) not in normalized for s in seeds for u in units):raise ValueError('Unpaired units in '+str(key))
        matrix=np.array([[normalized[s,u] for u in units] for s in seeds])
        output.append(dict(key=dict(key),**crossed_interval(matrix)))
    return output

def contrast(cells,field,positive,negative,expected=3):
    index={tuple((k,v) for k,v in key if k!=field):{} for key in cells}
    for key,cell in cells.items():index[tuple((k,v) for k,v in key if k!=field)][dict(key)[field]]=cell
    effects={}
    for key,arms in index.items():
        if positive not in arms or negative not in arms:continue
        if arms[positive].keys()!=arms[negative].keys():raise ValueError('Contrast arms are not exactly paired')
        effects[key]={k:arms[positive][k]-arms[negative][k] for k in arms[positive]}
    return summarize(effects,expected)

def main(a):
    result=Path(a.results);out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    complete=[];states=[]
    for p in sorted(result.glob('*/status.json')):
        state=json.loads(p.read_text());review=p.parent/'quality_review.json'
        quality=json.loads(review.read_text()) if review.exists() else {}
        states.append(dict(job=p.parent.name,quality_review=quality,**state))
        if quality.get('eligible_primary') is False:continue
        if state['state']=='complete' and not state['pilot']:
            if state['block'] in ['E4_text','E4_vision']:
                binding=json.loads((p.parent/'binding.json').read_text())
                if binding['protocol']['E4'].get('cohort_offset',0)!=config()['E4'].get('cohort_offset',0):continue
            complete.append((state['block'],p.parent))
    save(out/'run_status.json',states)
    reports={};resources={}
    specs={
      'E1':(['input','source','updated','family'],lambda r:str(r['unit']),lambda r:r['correct'],3),
      'E2_language':(['model','support_quality','method'],lambda r:str(r['unit']),lambda r:r['correct'],3),
      'E2_vision':(['dataset','backbone','update_evidence','query_evidence','method'],lambda r:str(r['unit']),lambda r:r['correct'],3),
      'E3':(['mechanism','strategy','domain_change','task_change','schedule','phase','probe_task','query_domain','step'],lambda r:str(r['unit']),lambda r:r['correct'],5),
      'E3_language':(['strategy','domain_change','task_change','phase','task','probe_task','access','when'],lambda r:str(r['unit']),lambda r:r['correct'],5),
      'E4_text':(['modality','feedback','split','method'],lambda r:str(r['unit']),lambda r:r['correct'],3),
      'E4_vision':(['modality','feedback','split','method'],lambda r:str(r['unit']),lambda r:r['correct'],3),
      'E4_robot':(['task','arm','stage'],lambda r:str(r['unit']),lambda r:r['success'] if r['stage']=='heldout' else None,3)
    }
    for block,(group,unit,measure,expected) in specs.items():
        if a.blocks and block not in a.blocks:continue
        paths=[folder/('records.jsonl' if block=='E4_robot' else 'records.jsonl.gz') for b,folder in complete if b==block]
        if not paths:continue
        cells=reduce_records(paths,{},group,unit,measure)
        reports[block]={'accuracy':summarize(cells,expected)}
        field,p,n=('updated','True','False') if block=='E1' else ('method','contextual_update','frozen_icl') if block=='E2_language' else ('method','tpt_query','frozen_query') if block=='E2_vision' else ('arm','es','base') if block=='E4_robot' else ('strategy','retain','reset') if block.startswith('E3') else ('method','updated_single','frozen_single')
        reports[block]['paired_effect']=contrast(cells,field,p,n,expected)
        if block in ['E4_text','E4_vision']:
            reports[block]['updated_vs_feedback_memory']=contrast(cells,'method','updated_single','frozen_feedback_memory',3)
            cases={};peaks=[]
            for path in paths:
                for r in rows(path):cases[r['seed'],r['feedback']]=r['training_seconds']
                scope=json.loads((path.parent/'scope.json').read_text());peaks.append(scope['peak_cuda_mib'])
            resources[block]=dict(mean_training_seconds=float(np.mean(list(cases.values()))),case_count=len(cases),peak_cuda_mib=float(max(peaks)),scope='training time per seed/feedback case; peak allocator across completed model run')
        if block=='E4_robot':reports[block]['es_vs_search']=contrast(cells,'arm','es','search',3)
        if block=='E3':
            reports[block]['fixed_pool_binding_effect']=contrast(cells,'strategy','fixed_pool_rebind','retain',5)
            reports[block]['old_task_forgetting']=contrast(cells,'phase','0','1',5)
            reports[block]['return_recovery_effect']=contrast(cells,'step','100','0',5)
        if block=='E3_language':
            forgetting_cells={tuple((k,v) for k,v in key if k!='task'):value for key,value in cells.items()}
            reports[block]['old_task_forgetting']=contrast(forgetting_cells,'phase','0','1',5)
            reports[block]['return_recovery_effect']=contrast(cells,'when','after','before',5)
        if block=='E1':
            relation_cells=reduce_records(paths,{},group,lambda r:str((r['relation'],r['polarity'])),lambda r:r['correct'])
            reports[block]['relation_clustered_accuracy']=summarize(relation_cells,3)
            reports[block]['relation_clustered_update_effect']=contrast(relation_cells,'updated','True','False',3)
            effects={}
            for inp in ['symbols','rendered_symbols']:
                for fam in ['recall','source','heldout','composition']:
                    selected={}
                    for key,cell in cells.items():
                        k=dict(key)
                        if k['input']==inp and k['family']==fam and k['source'] in ['conventional','joint']:selected[k['source'],k['updated']]=cell
                    if len(selected)!=4:continue
                    arm=selected['joint','True'];others=[selected['joint','False'],selected['conventional','True'],selected['conventional','False']]
                    assert all(arm.keys()==x.keys() for x in others)
                    effects[(('input',inp),('family',fam))]={k:arm[k]-others[0][k]-others[1][k]+others[2][k] for k in arm}
            reports[block]['preparation_update_interaction']=summarize(effects,3)
            matched={}
            for inp in ['symbols','rendered_symbols']:
                for fam in ['recall','source','heldout','composition']:
                    selected={}
                    for key,cell in cells.items():
                        k=dict(key)
                        if k['input']==inp and k['family']==fam and k['source'] in ['conventional','task']:selected[k['source'],k['updated']]=cell
                    if len(selected)!=4:continue
                    arm=selected['task','True'];others=[selected['task','False'],selected['conventional','True'],selected['conventional','False']]
                    assert all(arm.keys()==v.keys() for v in others)
                    matched[(('input',inp),('family',fam))]={k:arm[k]-others[0][k]-others[1][k]+others[2][k] for k in arm}
            reports[block]['matched_loss_preparation_update_interaction']=summarize(matched,3)
        if block in ['E2_language','E2_vision']:
            loss_cells=reduce_records(paths,{},group,unit,lambda r:r['nll'])
            reports[block]['paired_nll_effect']=contrast(loss_cells,field,p,n,expected)
    expected_configs={'E1':['main'],'E2_language':config()['E2_language']['models'],
      'E2_vision':[d+':'+b for d in ['rendered','pets'] for b in config()['E2_vision']['backbones']],
      'E3':['tda:main','prototype:main','prompt:main','tda:fixed_pool_rebind','prototype:fixed_pool_rebind'],
      'E3_language':['main'],'E4_text':['main'],'E4_vision':['main'],'E4_robot':['main']}
    coverage={}
    for b,wanted in expected_configs.items():
        values=reports.get(b,{}).get('accuracy',[])
        if b=='E2_language':observed={v['key']['model'] for v in values}
        elif b=='E2_vision':observed={v['key']['dataset']+':'+v['key']['backbone'] for v in values}
        elif b=='E3':observed={v['key']['mechanism']+(':'+v['key']['strategy'] if v['key']['strategy']=='fixed_pool_rebind' else ':main') for v in values}
        else:observed={'main'} if values else set()
        coverage[b]=dict(expected=wanted,completed=sorted(observed),pending=[x for x in wanted if x not in observed])
    pending=[b for b,c in coverage.items() if c['pending']]
    save(out/'summary.json',dict(protocol=config()['id'],static_cohort_offset=config()['E4'].get('cohort_offset',0),reports=reports,resources=resources,coverage=coverage,reporting='mean, sample SD over seeds, crossed 95% interval; intervals conditional on declared task and checkpoint families',pending=pending))
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['block','endpoint','condition','mean','seed_sd','ci_low','ci_high','seeds','units'])
        for b,r in reports.items():
            for endpoint,values in r.items():
                for v in values:writer.writerow([b,endpoint,json.dumps(v['key']),v['mean'],v['seed_sd'],*v['ci95'],v['seeds'],v['units']])
    if 'E1' in reports:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.titlesize':9,'axes.labelsize':8})
        values=reports['E1']['preparation_update_interaction'];fig,axes=plt.subplots(1,2,figsize=(7.2,2.35),sharey=True,layout='constrained')
        for ax,inp in zip(axes,['symbols','rendered_symbols']):
            v=[x for x in values if x['key']['input']==inp];x=np.arange(len(v));y=np.array([z['mean']*100 for z in v]);bounds=np.array([z['ci95'] for z in v])*100
            ax.errorbar(x,y,yerr=np.stack([y-bounds[:,0],bounds[:,1]-y]),fmt='o',capsize=3)
            ax.axhline(0,color='gray',lw=.7)
            names={'recall':'Recall','source':'Source\nrules','heldout':'Held-out\npairs','composition':'New\ntriples'}
            ax.set_xticks(x,[names[z['key']['family']] for z in v]);ax.set_title(inp.replace('_',' '));ax.set_ylabel('Interaction (pp)' if inp=='symbols' else '')
        for extension in ['pdf','png']:
            temporary=out/('e1_interactions.partial.'+extension)
            fig.savefig(temporary,dpi=180,bbox_inches='tight')
            temporary.replace(out/('e1_interactions.'+extension))
        plt.close(fig)
    print(json.dumps(dict(completed_configurations={b:c['completed'] for b,c in coverage.items()},pending=pending)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default=str(BASE/'results'));p.add_argument('--out',default=str(BASE/'analysis'));p.add_argument('--blocks',nargs='*');main(p.parse_args())
