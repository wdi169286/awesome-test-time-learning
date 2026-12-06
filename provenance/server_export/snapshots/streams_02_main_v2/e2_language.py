"""Support identifiability x adapter update x inference access."""
import itertools,json,random
import numpy as np
import torch
from core import cli,config,run,seed,Writer,save,metric
from models import AnswerModel,attach,detach
from language import functions,official_path,mask,train_step
from native import gf2_rank

def problem(index,draw,condition,pilot=False):
    bits=((np.arange(128)[:,None]>>np.arange(7))&1).astype(int)
    rules=list(itertools.combinations(range(7),2))+list(itertools.combinations(range(7),3))
    relation=rules[(index+2)%len(rules)];rng=np.random.default_rng((21000 if pilot else 121000)+index*100+draw)
    polarity=int(rng.integers(2));labels=(bits[:,relation].sum(-1)%2)^polarity
    q=rng.choice(128,16,replace=False);eligible=np.setdiff1d(np.arange(128),q)
    if condition=='ambiguous':eligible=eligible[bits[eligible,-1]==0]
    for _ in range(10000):
        s=rng.choice(eligible,10,replace=False)
        rank=gf2_rank(np.column_stack([bits[s],np.ones(10)]))
        if rank==(7 if condition=='ambiguous' else 8):break
    else:raise RuntimeError('Failed to construct support')
    observed=labels[s].copy()
    if condition=='misleading':observed[:3]=1-observed[:3]
    hypotheses=((np.arange(256)[:,None]>>np.arange(8))&1)
    pred=(np.column_stack([bits,np.ones(128,dtype=int)])@hypotheses.T)%2
    errors=(pred[s]!=observed[:,None]).sum(0);valid=errors==errors.min()
    posterior=pred[q][:,valid].mean(1)
    return bits,s,q,observed,labels,dict(relation=relation,polarity=polarity,rank=rank,consistent_hypotheses=int((errors==0).sum()),minimum_support_errors=int(errors.min()),analytic_probability=posterior.tolist())

def main(a):
    cfg=config()['E2_language']
    with run(a.out,'E2_language',a.pilot) as out:
        model=AnswerModel(a.model,a.gpu);records=Writer(out/'records.jsonl.gz');updates=Writer(out/'updates.jsonl')
        funcs=functions(official_path(),['create_ttt_dataset','build_inference_prompt'],dict(json=json,random=random))
        for r in range(1 if a.pilot else cfg['relations']):
            for draw,s in enumerate([6101] if a.pilot else config()['seeds']):
                for condition in cfg['conditions']:
                    bits,support,queries,y_support,y,meta=problem(r,draw,condition,a.pilot)
                    question=lambda i:'Input bits '+''.join(map(str,bits[i]))+'. What is the output label?'
                    examples=[(question(i),['A','B'][label]) for i,label in zip(support,y_support)]
                    prefix='The rule is XOR of an unknown subset of seven binary inputs, possibly inverted. Output label A for 0 or B for 1.\n\n'
                    context=prefix+funcs['build_inference_prompt'](examples,leave_one_out=False,shuffle_examples=False)
                    prompts=[context+'Q: '+question(i)+'\nA:' for i in queries]
                    no_context=[prefix+'Q: '+question(i)+'\nA:' for i in queries]
                    def evaluate(name,with_context):
                        result=[]
                        for start in range(0,len(queries),4):
                            with torch.no_grad():logits=model.scores((prompts if with_context else no_context)[start:start+4])
                            result.extend(logits.cpu().tolist())
                        m=metric(torch.tensor(result),y[queries])
                        for j,i in enumerate(queries):records.add(block='E2_language',model=a.model,seed=s,unit=r,draw=draw,support_quality=condition,method=name,query=int(i),target=int(y[i]),support_ids=support.tolist(),query_ids=queries.tolist(),**meta,**{k:v[j] for k,v in m.items()})
                    evaluate('frozen_icl',True);evaluate('frozen_no_context',False)
                    seed(s);rep,params=attach(model.model,cfg['rank'])
                    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=0)
                    path=out/f'sequences_{r}_{draw}_{condition}.json'
                    funcs['create_ttt_dataset'](prefix,examples,cfg['updates'],str(path),True)
                    for step,row in enumerate(json.loads(path.read_text())):
                        ids,labels,n=mask(model.tokenizer,row['text']);assert n==10
                        value,norm=train_step(model.model,torch.tensor([ids],device=model.device),torch.tensor([labels],device=model.device),params,optimizer)
                        updates.add(relation=r,draw=draw,seed=s,quality=condition,step=step,loss=value,gradient_norm=norm)
                    evaluate('contextual_update',True);evaluate('updated_no_context',False)
                    model.unchanged();detach(rep);model.unchanged()
                    del params,rep,optimizer;torch.cuda.empty_cache()
                print('relation',r,'draw',draw,flush=True)
        records.close();updates.close();save(out/'model.json',dict(checkpoint=str(model.path),official_contextual_builder=str(official_path()),scope='Controlled transfer with rank8 and four updates, not the rank64 full BBH reproduction'))

if __name__=='__main__':
    p=cli('E2 language');p.add_argument('--model',default='Qwen/Qwen3-1.7B');main(p.parse_args())
