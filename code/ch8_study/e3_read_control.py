"""Change only readout binding in the exact retained pool; never rerun an encoder."""
from pathlib import Path
from itertools import groupby
import json
import numpy as np
import torch
from core import cli,run,Writer,save,rows,config,digest
from history import official
from e3 import Memory

def main(a):
    source=Path(a.source_run);source_status=json.loads((source/'status.json').read_text())
    assert source_status['state']=='complete' and source_status['block']=='E3' and source_status['pilot']==a.pilot
    with run(a.out,'E3',a.pilot) as out:
        data=torch.load(source/'features.pt',map_location='cpu',weights_only=False)
        banks,text=data['banks'],data['text'];device='cuda:'+str(a.gpu);weights=text.to(device).t()
        funcs,params=official();records=Writer(out/'records.jsonl.gz');matched=0
        trace=(r for r in rows(source/'stream.jsonl.gz') if r['strategy']=='retain')
        key=lambda r:(r['seed'],r['dc'],r['tc'],r['schedule'])
        # The mechanism is read from original prediction records, not inferred
        # from a directory name or a preferred outcome.
        mechanism=next(rows(source/'records.jsonl.gz'))['mechanism']
        assert mechanism in ['tda','prototype']
        for (s,dc,tc,schedule),events in groupby(trace,key):
            mem=Memory(mechanism,'retain',weights,funcs,params)
            for phase,phase_events in groupby(events,lambda r:r['phase']):
                block=list(phase_events);task=int(block[0]['task']);code=np.roll(np.arange(10),3*task)
                domain=int(block[0]['domain']);bank=banks[domain];idmap={v:i for i,v in enumerate(bank['ids'])}
                for step in range(len(block)+1):
                    if step in [0,len(block)//2,len(block)]:
                        for probe_task in sorted(set([0,task])):
                            pcode=np.roll(np.arange(10),3*probe_task)
                            for query_domain,pbank in enumerate(banks):
                                ids=pbank['partition']['probe'];positions=[pbank['ids'].index(i) for i in ids]
                                z=pbank['features'][positions].to(device)
                                with torch.no_grad():probs=mem.read(z,probe_task,pcode,rebind_all=True).softmax(-1)
                                for identity,idx,p in zip(ids,positions,probs):
                                    target=int(pcode[pbank['labels'][idx]])
                                    records.add(block='E3',mechanism=mechanism,strategy='fixed_pool_rebind',seed=s,unit=f'{query_domain}:{identity}',query_domain=query_domain,domain_change=dc,task_change=tc,schedule=schedule,phase=phase,letter=schedule[phase],current_task=task,probe_task=probe_task,step=step,correct=int(p.argmax())==target,nll=-float(p[target].clamp_min(1e-30).log()),state_bytes=mem.size(),task_cue=probe_task,codebook=pcode.tolist())
                    if step==len(block):break
                    event=block[step];idx=idmap[event['identity']];z=bank['features'][idx:idx+1].to(device)
                    with torch.no_grad():pred=int(mem.read(z,task,code).argmax(-1))
                    assert (pred==int(code[bank['labels'][idx]]))==event['prequential_correct'], 'Retained-pool replay differs from original'
                    mem.write(z,task,code);matched+=1
        records.close();save(out/'read_only_control.json',dict(source_run=str(source),source_sha256={n:digest(source/n) for n in ['features.pt','stream.jsonl.gz','binding.json']},matched_prequential_predictions=matched,only_change='read labels are rebound to the supplied current codebook; no history filtering, new writes or encoder calls',scope='Known invertible output-contract change, not proof of latent semantic task interference'))

if __name__=='__main__':
    p=cli('Fixed-history read binding');p.add_argument('--source-run',required=True);main(p.parse_args())
