"""Persistent contextual adapters under independently signaled format/task switches."""
import copy,json,random
import numpy as np
import torch
from core import cli,config,run,seed,Writer,save
from models import AnswerModel,attach,detach
from e2_language import problem
from language import functions,official_path,mask,train_step
from native import gf2_rank

def main(a):
    with run(a.out,'E3_language',a.pilot) as out:
        model=AnswerModel('Qwen/Qwen3-1.7B',a.gpu);records=Writer(out/'records.jsonl.gz');logs=Writer(out/'updates.jsonl')
        f=functions(official_path(),['create_ttt_dataset','build_inference_prompt'],dict(json=json,random=random))
        for s in ([6101] if a.pilot else config()['stream_seeds']):
            for dc in ([True] if a.pilot else [False,True]):
                for tc in ([True] if a.pilot else [False,True]):
                    for strategy in config()['E3']['strategies']:
                        seed(s);rep,params=attach(model.model,4);initial=[p.detach().clone() for p in params];bank={}
                        for phase,state in enumerate([0,1,1,0]):
                            task=state if tc else 0;domain=state if dc else 0
                            with torch.no_grad():
                                if strategy=='reset':
                                    for p,v in zip(params,initial):p.copy_(v)
                                elif strategy=='selective':
                                    for p,v in zip(params,bank.get(task,initial)):p.copy_(v)
                                elif strategy=='decay' and phase:
                                    # LoRA B is zero at initialization. Decay B
                                    # only; multiplying A and B would square decay.
                                    for *_,wrapper in rep:wrapper.b.mul_(.5)
                            bits,original_support,q,y_support,y,meta=problem(5+task,0,'identifying',a.pilot)
                            rng=np.random.default_rng(s+phase*100)
                            for attempt in range(10000):
                                support=rng.choice(np.setdiff1d(np.arange(128),q),10,replace=False)
                                if gf2_rank(np.column_stack([bits[support],np.ones(10)]))==8:break
                            else:raise RuntimeError('Support construction failed')
                            y_support=y[support]
                            def question(i,task_id=task):
                                digits=''.join(map(str,bits[i]))
                                return f'Task {task_id}. '+('Bits in reverse order '+digits[::-1] if domain else 'Bits in forward order '+digits)
                            prefix='Apply the unknown affine XOR rule for the named task. Reverse-order strings are least-significant-bit first relative to forward-order strings. Labels A=0 and B=1.\n\n'
                            examples=[(question(i),['A','B'][label]) for i,label in zip(support,y_support)]
                            context=prefix+f['build_inference_prompt'](examples,leave_one_out=False,shuffle_examples=False)
                            prompts=[context+'Q: '+question(i)+'\nA:' for i in q]
                            def evaluate(when):
                                for probe_task in sorted(set([0,task])):
                                    _,_,probe_ids,_,probe_labels,_=problem(5+probe_task,0,'identifying',a.pilot)
                                    for access in (['context','state_only'] if probe_task==task else ['state_only']):
                                        pp=prompts if access=='context' else [prefix+'Q: '+question(i,probe_task)+'\nA:' for i in probe_ids]
                                        saved=None
                                        if strategy=='selective' and probe_task!=task:
                                            saved=[p.detach().clone() for p in params]
                                            with torch.no_grad():
                                                for p,v in zip(params,bank.get(probe_task,initial)):p.copy_(v)
                                        for start in range(0,len(probe_ids),4):
                                            with torch.no_grad():probs=model.scores(pp[start:start+4]).softmax(-1)
                                            for j,prob in enumerate(probs):
                                                idx=int(probe_ids[start+j]);target=int(probe_labels[idx])
                                                records.add(block='E3_language',seed=s,unit=idx,strategy=strategy,domain_change=dc,task_change=tc,phase=phase,task=task,probe_task=probe_task,access=access,when=when,correct=int(prob.argmax())==target,nll=-float(prob[target].clamp_min(1e-30).log()),state_bytes=2*sum(p.numel()*p.element_size() for p in params),capacity='two rank4 slots; retained and reset use one active slot')
                                        if saved is not None:
                                            with torch.no_grad():
                                                for p,v in zip(params,saved):p.copy_(v)
                            evaluate('before');optimizer=torch.optim.AdamW(params,lr=.001,weight_decay=0)
                            path=out/f'train_{s}_{dc}_{tc}_{strategy}_{phase}.json'
                            f['create_ttt_dataset'](prefix,examples,4,str(path),True)
                            for step,row in enumerate(json.loads(path.read_text())):
                                ids,labels,_=mask(model.tokenizer,row['text']);value,norm=train_step(model.model,torch.tensor([ids],device=model.device),torch.tensor([labels],device=model.device),params,optimizer)
                                logs.add(seed=s,strategy=strategy,dc=dc,tc=tc,phase=phase,step=step,loss=value,gradient_norm=norm)
                            bank[task]=[p.detach().clone() for p in params];evaluate('after');model.unchanged()
                        detach(rep);model.unchanged();del rep,params,optimizer;torch.cuda.empty_cache()
                        print(s,dc,tc,strategy,flush=True)
        records.close();logs.close();save(out/'scope.json',dict(schedule='ABBA',task_change='different affine parity functions with common explicit task IDs',domain_change='explicitly declared forward versus reversed serialization',capacity='two rank4 adapter slots for every strategy; optimizer reset each phase',scope='before/after phase and task-return endpoints; not a sample-resolution recovery curve'))

if __name__=='__main__':main(cli('E3 language').parse_args())
