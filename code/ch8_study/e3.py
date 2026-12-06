"""Domain change x explicitly signaled label-codebook change x state management.

The codebook maps semantic classes into output IDs. EVERY method sees the current
codebook. Unfiltered historical outputs are intentionally stale; selective reuse
rebinds semantic memory to the new codebook. Thus an unobserved task switch is
never used to manufacture a memory failure.
"""
from pathlib import Path
import copy,math
import numpy as np
import torch
from torch.nn import functional as F
from core import cli,config,run,seed,Writer,save
from history import feature_bank,official,CLASSES
from e2_vision import load
from vision import scores

class Memory:
    def __init__(self,kind,strategy,weights,funcs,params,model=None,initial_context=None):
        self.kind,self.strategy,self.w,self.f,self.p=kind,strategy,weights,funcs,params
        self.model=model;self.entries=[];self.time=0;self.context={};self.codes={}
        self.capacity=config()['E3']['entry_capacity']
        self.initial=None
        if model is not None:
            if initial_context is None:raise ValueError('Prompt arms require a canonical, unadapted initial context')
            self.initial=initial_context.detach().clone()
            with torch.no_grad():model.prompt_learner.ctx.copy_(self.initial)
        self.cached_text=None
    def boundary(self,task):
        if self.strategy=='reset':self.entries=[];self.context={}
        if self.kind=='prompt':
            key=task if self.strategy=='selective' else 0
            state=self.context.get(key,self.initial).clone()
            if self.strategy=='decay':state=self.initial+.5*(state-self.initial)
            with torch.no_grad():self.model.prompt_learner.ctx.copy_(state)
            self.cached_text=None
    def base(self,z,code):return (100*z@self.w)[:,torch.as_tensor(np.argsort(code),device=z.device)]
    def read(self,z,task,code,rebind_all=False):
        out=self.base(z,code)
        if self.kind=='prompt':
            # Prompt states represent SEMANTIC class names, hence their logits
            # are always rebound using the currently supplied codebook.
            if self.cached_text is None:
                with torch.no_grad(),torch.cuda.amp.autocast():self.cached_text=self.model.get_text_features().detach()
            out=(self.model.logit_scale.exp()*z.float()@self.cached_text.float().t())[:,torch.as_tensor(np.argsort(code),device=z.device)]
            return out.float()
        eligible=[e for e in self.entries if rebind_all or self.strategy!='selective' or e['task']==task]
        if not eligible:return out.float()
        if self.kind=='prototype':
            for c in range(10):
                group=[e for e in eligible if (int(code[e['semantic']]) if rebind_all or self.strategy=='selective' else e['output'])==c]
                if not group:continue
                ages=z.new_tensor([math.exp(-(self.time-e['time'])/config()['E3']['decay_tau']) if self.strategy=='decay' else 1 for e in group])
                vectors=torch.cat([e['z'] for e in group])
                prototype=F.normalize((vectors*ages[:,None]).sum(0),dim=0)
                out[:,c]+=3*(z@prototype)
            return out.float()
        # Reconstruct bounded official TDA positive and negative caches. The
        # altered label-codebook/persistence policy is study-defined.
        pos,neg={},{}
        for e in eligible:
            label=int(code[e['semantic']]) if rebind_all or self.strategy=='selective' else e['output']
            p=e['p'][:,torch.as_tensor(np.argsort(code if rebind_all or self.strategy=='selective' else e['code']),device=z.device)]
            item=[e['z'],e['entropy']]
            self.f['update_cache'](pos,label,item,self.p['positive']['shot_capacity'])
            n=self.p['negative'];norm=float(e['entropy'])/math.log(10)
            if n['entropy_threshold']['lower']<norm<n['entropy_threshold']['upper']:
                self.f['update_cache'](neg,label,item+[p],n['shot_capacity'],True)
        for negative,cache in enumerate([pos,neg]):
            if not cache:continue
            p=self.p['negative' if negative else 'positive'];t=p.get('mask_threshold');threshold=(t['lower'],t['upper']) if t else None
            if self.strategy!='decay':value=self.f['compute_cache_logits'](z,cache,p['alpha'],p['beta'],self.w,threshold)
            else:
                # Decay is applied to each retained kernel value, not merely
                # to an aggregate prediction or an invented cache age.
                age_by_id={id(e['z']):self.time-e['time'] for e in eligible}
                items=[(c,e) for c in sorted(cache) for e in cache[c]]
                keys=torch.cat([e[0] for c,e in items]).t()
                factors=z.new_tensor([math.exp(-age_by_id[id(e[0])]/config()['E3']['decay_tau']) for c,e in items])
                if negative:
                    probs=torch.cat([e[2] for c,e in items]);values=((probs>threshold[0])&(probs<threshold[1])).to(z.dtype)
                else:values=F.one_hot(torch.tensor([c for c,e in items],device=z.device),10).to(z.dtype)
                value=p['alpha']*((-p['beta']+p['beta']*(z@keys)).exp()*factors)@values
            out=out-value if negative else out+value
        return out.float()
    def write(self,z,task,code):
        self.time+=1
        with torch.no_grad():
            p=(100*z@self.w).float().softmax(-1);entropy=-(p*p.clamp_min(1e-30).log()).sum();label=int(p.argmax())
        if self.kind=='prompt':
            optimizer=torch.optim.AdamW([self.model.prompt_learner.ctx],lr=.005)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                logits=scores(self.model,z);prob=logits.float().softmax(-1);loss=-(prob*prob.clamp_min(1e-30).log()).sum()
            loss.backward();torch.nn.utils.clip_grad_norm_([self.model.prompt_learner.ctx],1.,error_if_nonfinite=True);optimizer.step()
            key=task if self.strategy=='selective' else 0
            self.context[key]=self.model.prompt_learner.ctx.detach().clone()
            self.cached_text=None
            return
        self.entries.append(dict(z=z.detach().clone(),task=task,semantic=label,output=int(code[label]),code=code.copy(),p=p.to(z.dtype),entropy=entropy.to(z.dtype),time=self.time))
        # Global capacity shared across all tasks. Evict worst-confidence entry;
        # this differs from per-class official admission and is disclosed.
        if len(self.entries)>self.capacity:self.entries.pop(max(range(len(self.entries)),key=lambda i:float(self.entries[i]['entropy'])))
    def size(self):
        if self.kind=='prompt':return sum(v.numel()*v.element_size() for v in self.context.values())
        return sum(e['z'].numel()*e['z'].element_size()+e['p'].numel()*e['p'].element_size()+48 for e in self.entries)

def main(a):
    cfg=config()['E3'];device='cuda:'+str(a.gpu)
    with run(a.out,'E3',a.pilot) as out:
        banks,text=feature_bank(out,a.gpu,a.pilot);weights=text.to(device).t()
        if not a.pilot:
            for partition_file in (out.parent).glob('*pilot*/partition.json'):
                pilot_domains=__import__('json').loads(partition_file.read_text())['domains']
                for domain,(bank,pilot_part) in enumerate(zip(banks,pilot_domains)):
                    assert not set(bank['ids'])&set(sum(pilot_part.values(),[])), 'Pilot/main image overlap: '+str(partition_file)
        funcs,params=official();rec=Writer(out/'records.jsonl.gz');trace=Writer(out/'stream.jsonl.gz')
        model=None;initial_context=None
        if a.mechanism=='prompt':
            model,_,_=load('ViT-B/32',a.gpu,CLASSES)
            initial_context=model.prompt_learner.ctx.detach().clone()
            save(out/'prompt_initialization.json',dict(scope='Every seed/factor/schedule/strategy starts from this canonical unadapted context',sha256=__import__('hashlib').sha256(initial_context.cpu().numpy().tobytes()).hexdigest()))
        for s in ([6101] if a.pilot else config()['stream_seeds']):
            for dc in [False,True]:
                for tc in [False,True]:
                    for schedule in (['ABBA'] if a.pilot else cfg['schedules']):
                        for strategy in cfg['strategies']:
                            seed(s);mem=Memory(a.mechanism,strategy,weights,funcs,params,model,initial_context)
                            old_accuracy={};phase_progress={}
                            for phase,letter in enumerate(schedule):
                                state=ord(letter)-65;domain=state if dc else 0;task=state if tc else 0
                                code=np.roll(np.arange(10),3*task);mem.boundary(task)
                                bank=banks[domain];idmap={v:i for i,v in enumerate(bank['ids'])}
                                # Each semantic state has disjoint image blocks;
                                # repeated schedules never present a probe as support.
                                pool=bank['partition']['stream'];order=np.random.default_rng(s+phase*101).permutation(pool)
                                stream=order[phase*min(100,len(pool)//4):(phase+1)*min(100,len(pool)//4)]
                                if a.pilot:stream=stream[:8]
                                milestones={0,len(stream)//2,len(stream)}
                                for step in range(len(stream)+1):
                                    if step in milestones:
                                        for probe_task in sorted(set([0,task])):
                                            pcode=np.roll(np.arange(10),3*probe_task)
                                            # Querying a prompt bank must not overwrite its
                                            # current-task context or update any model.
                                            saved=None
                                            if model is not None and strategy=='selective':
                                                saved=model.prompt_learner.ctx.detach().clone()
                                                with torch.no_grad():model.prompt_learner.ctx.copy_(mem.context.get(probe_task,mem.initial))
                                                mem.cached_text=None
                                            for query_domain,probe_bank in enumerate(banks):
                                                probe_ids=probe_bank['partition']['probe'][:(12 if a.pilot else len(probe_bank['partition']['probe']))]
                                                positions=[probe_bank['ids'].index(identity) for identity in probe_ids]
                                                z=probe_bank['features'][positions].to(device)
                                                with torch.no_grad():probs=mem.read(z,probe_task,pcode).softmax(-1)
                                                for identity,idx,prob in zip(probe_ids,positions,probs):
                                                    target=int(pcode[probe_bank['labels'][idx]])
                                                    rec.add(block='E3',mechanism=a.mechanism,strategy=strategy,seed=s,unit=f'{query_domain}:{identity}',query_domain=query_domain,domain_change=dc,task_change=tc,schedule=schedule,phase=phase,letter=letter,current_task=task,probe_task=probe_task,step=step,correct=int(prob.argmax())==target,nll=-float(prob[target].clamp_min(1e-30).log()),state_bytes=mem.size(),task_cue=probe_task,codebook=pcode.tolist())
                                            if saved is not None:
                                                with torch.no_grad():model.prompt_learner.ctx.copy_(saved)
                                                mem.cached_text=None
                                    if step==len(stream):break
                                    identity=int(stream[step]);idx=idmap[identity];z=bank['features'][idx:idx+1].to(device)
                                    with torch.no_grad():pred=mem.read(z,task,code).argmax(-1).item()
                                    mem.write(z,task,code)
                                    trace.add(seed=s,dc=dc,tc=tc,schedule=schedule,strategy=strategy,phase=phase,step=step,identity=identity,domain=domain,task=task,prequential_correct=pred==int(code[bank['labels'][idx]]),state_bytes=mem.size())
                            print(a.mechanism,s,dc,tc,schedule,strategy,flush=True)
        rec.close();trace.close();save(out/'scope.json',dict(official_components='TDA update_cache and compute_cache_logits; TPT text prompt construction',interventions='study-defined global-capacity admission, output codebooks, persistence and selective eligibility',prototype='confidence-selected prototype control, not PTA',prompt='single-view prompt persistence control, not DynaPrompt',probe_policy='read-only; no probe labels update state',selection_information='all methods receive current semantic-to-output codebook'))

if __name__=='__main__':
    p=cli('E3');p.add_argument('--mechanism',choices=['tda','prototype','prompt'],default='tda');main(p.parse_args())
