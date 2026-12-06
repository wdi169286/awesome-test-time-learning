"""Feedback x frozen selection / experience replay / actual policy update.

Constrained single-answer policies isolate learning from extra reasoning tokens.
This deliberately transfers the GRPO idea; it is not the official TTRL recipe.
"""
from pathlib import Path
import copy,hashlib,math,time
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.nn import functional as F
from core import cli,config,run,seed,Writer,save,digest
from models import AnswerModel,attach,detach

def tasks(vision,split,n,pilot=False):
    offset={'adapt':0,'same':0,'fresh':100000,'shift':200000}[split]+(900000 if pilot else 0)+config()['E4'].get('cohort_offset',0)
    items=[]
    for i in range(n):
        rng=np.random.default_rng(880000+offset+i);idx=offset+i
        if vision:
            image=Image.new('RGB',(224,224),'white');draw=ImageDraw.Draw(image)
            red=int(rng.integers(0,8));blue=int(rng.integers(1,5))
            colors=['red']*red+['blue']*blue;rng.shuffle(colors)
            positions=rng.permutation(16)[:len(colors)]
            for pos,color in zip(positions,colors):
                x=20+(pos%4)*52;y=20+(pos//4)*52;r=int(rng.integers(10,17))
                if split=='shift':draw.rectangle((x-r,y-r,x+r,y+r),fill=color)
                else:draw.ellipse((x-r,y-r,x+r,y+r),fill=color)
            prompt='Count the red objects. Return the remainder after dividing their count by four. A means 0, B means 1, C means 2, D means 3. Answer with only one letter.'
            target=red%4;key=hashlib.sha256(image.tobytes()).hexdigest()
        else:
            limit=1000 if split=='shift' else 100
            x,y,z=map(int,rng.integers(1,limit,3));target=(x*y+z)%4
            prompt=f'Compute ({x} * {y} + {z}) modulo 4. A means 0, B means 1, C means 2, D means 3. Output exactly one letter.\nAnswer:'
            image=None;key=f'{x},{y},{z}'
        items.append(dict(identity=idx,prompt=prompt,image=image,target=target,key=key))
    if len({x['key'] for x in items})!=len(items):raise ValueError('Duplicate identities')
    return items

def reward(actions,targets,kind,ids):
    if kind=='agreement':
        counts=F.one_hot(actions,4).sum(1);truth=counts.argmax(-1)
    else:
        truth=targets.clone()
        if kind=='corrupted_verifier':
            corrupt=torch.tensor([i%4==0 for i in ids],device=truth.device)
            truth=torch.where(corrupt,(truth+1)%4,truth)
    return (actions==truth[:,None]).float()

def main(a):
    cfg=config()['E4'];vision=a.modality=='vision';name=cfg['vision_model' if vision else 'text_model']
    with run(a.out,'E4_'+a.modality,a.pilot) as out:
        model=AnswerModel(name,a.gpu,vision,chat=not vision);records=Writer(out/'records.jsonl.gz');updates=Writer(out/'updates.jsonl')
        n=8 if a.pilot else cfg['adaptation_instances'];m=8 if a.pilot else cfg['evaluation_instances']
        cohorts={k:tasks(vision,k,n if k=='adapt' else m,a.pilot) for k in ['adapt','fresh','shift']}
        assert not set(x['key'] for x in cohorts['adapt'])&set(x['key'] for k in ['fresh','shift'] for x in cohorts[k])
        def score(items):return model.scores([x['prompt'] for x in items],cfg['answers'],[x['image'] for x in items] if vision else None)
        frozen={}
        for k,items in cohorts.items():
            all_logits=[]
            for start in range(0,len(items),cfg['batch']):
                with torch.no_grad():all_logits.append(score(items[start:start+cfg['batch']]).cpu())
            frozen[k]=torch.cat(all_logits)
        for s in ([6101] if a.pilot else config()['seeds']):
            for feedback in cfg['feedback']:
                seed(s);rep,params=attach(model.model,cfg['rank']);opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=0)
                generator=torch.Generator(device=model.device).manual_seed(s)
                order=np.random.default_rng(s).permutation(n)
                # Frozen feedback memory uses exactly one group per adaptation
                # instance. It has the same 128*8 feedback budget as 32*4*8 RL.
                memory_answers=[]
                for i,item in enumerate(cohorts['adapt']):
                    rg=torch.Generator().manual_seed(s*100000+i)
                    candidates=torch.multinomial((frozen['adapt'][i]/cfg['temperature']).softmax(-1),cfg['group_size'],True,generator=rg)[None]
                    rr=reward(candidates,torch.tensor([item['target']]),feedback,[item['identity']])[0]
                    memory_answers.append(int(candidates[0,rr.argmax()]))
                started=time.monotonic();sampling=0;calls=0
                for step in range(2 if a.pilot else cfg['updates']):
                    ix=order[(step*cfg['batch'])%n:((step*cfg['batch'])%n)+cfg['batch']];items=[cohorts['adapt'][i] for i in ix]
                    targets=torch.tensor([x['target'] for x in items],device=model.device)
                    with torch.no_grad():old=F.log_softmax(score(items)/cfg['temperature'],-1)
                    actions=torch.multinomial(old.exp(),cfg['group_size'],replacement=True,generator=generator)
                    r=reward(actions,targets,feedback,[x['identity'] for x in items]);adv=(r-r.mean(1,keepdim=True))/(r.std(1,keepdim=True,unbiased=False)+1e-4)
                    ref=F.log_softmax(frozen['adapt'][ix].to(model.device)/cfg['temperature'],-1)
                    for epoch in range(cfg['epochs_per_batch']):
                        opt.zero_grad(set_to_none=True);new=F.log_softmax(score(items)/cfg['temperature'],-1)
                        ratio=(new.gather(1,actions)-old.gather(1,actions)).exp()
                        policy=-torch.minimum(ratio*adv,ratio.clamp(1-cfg['clip'],1+cfg['clip'])*adv).mean()
                        kl=(new.exp()*(new-ref)).sum(-1).mean();loss=policy+cfg['kl']*kl
                        assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
                    sampling+=actions.numel();calls+=r.numel()
                    updates.add(seed=s,feedback=feedback,step=step,identities=[x['identity'] for x in items],actions=actions.cpu().tolist(),rewards=r.cpu().tolist(),advantages=adv.cpu().tolist(),policy_loss=float(policy.detach()),kl=float(kl.detach()),gradient_norm=float(norm),zero_advantage_groups=int((adv.abs().sum(1)==0).sum()),sampling=sampling,feedback_calls=calls)
                training_seconds=time.monotonic()-started
                adapter_delta_l2=float(torch.sqrt(sum(wrapper.b.detach().square().sum() for *_,wrapper in rep)))
                save(out/f'update_check_{s}_{feedback}.json',dict(adapter_delta_l2=adapter_delta_l2,effective_update=adapter_delta_l2>1e-8,chat_interface=not vision))
                if a.pilot and feedback=='verifier' and adapter_delta_l2<=1e-8:
                    raise RuntimeError('Verifier pilot has no effective parameter update; do not launch main')
                for split,items in cohorts.items():
                    for start in range(0,len(items),cfg['batch']):
                        batch=items[start:start+cfg['batch']]
                        with torch.no_grad():updated=score(batch).cpu()
                        for j,item in enumerate(batch):
                            index=start+j;f=frozen[split][index];u=updated[j];target=item['target']
                            rng=torch.Generator().manual_seed(s*100000+item['identity'])
                            samples=torch.multinomial((f/cfg['temperature']).softmax(-1),8,True,generator=rng)[None]
                            rewards=reward(samples,torch.tensor([target]),feedback,[item['identity']])[0]
                            selected=int(samples[0,rewards.argmax()]);majority=int(torch.bincount(samples[0],minlength=4).argmax())
                            affinity=F.cosine_similarity(f[None],frozen['adapt'],dim=-1)
                            memory_pred=memory_answers[int(affinity.argmax())]
                            for method,pred,logits in [('frozen_single',int(f.argmax()),f),('frozen_select8',selected,None),('frozen_majority8',majority,None),('frozen_feedback_memory',memory_pred,None),('updated_single',int(u.argmax()),u)]:
                                records.add(block='E4',modality=a.modality,seed=s,feedback=feedback,split=split,unit=item['identity'],method=method,target=target,prediction=pred,correct=pred==target,nll=-float(logits.log_softmax(-1)[target]) if logits is not None else None,logits=logits.tolist() if logits is not None else None,candidates=samples.tolist(),feedback_at_evaluation=method=='frozen_select8',training_seconds=training_seconds,adaptation_sampling=sampling,adaptation_feedback_calls=calls)
                torch.save({f'{i}.{k}':v.detach().cpu() for i,(*_,wrapper) in enumerate(rep) for k,v in [('a',wrapper.a),('b',wrapper.b)]},out/f'adapter_{s}_{feedback}.pt')
                model.unchanged();detach(rep);model.unchanged();del rep,params,opt;torch.cuda.empty_cache()
                print(a.modality,s,feedback,'seconds',round(training_seconds,1),flush=True)
        records.close();updates.close();save(out/'cohorts.json',{k:[{n:v for n,v in x.items() if n!='image'} for x in items] for k,items in cohorts.items()})
        save(out/'scope.json',dict(model=name,checkpoint=str(model.path),answer_space=cfg['answers'],chain_of_thought=False,scope=cfg['scope'],feedback='Exact program/scene-count reward is privileged and compared within feedback strata; corrupted verifier changes one quarter of adaptation IDs',cost='Equal group size and feedback accounting; backward compute is additional. No wall-time equality claim.',peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))

if __name__=='__main__':
    p=cli('E4');p.add_argument('--modality',choices=['text','vision'],default='text');main(p.parse_args())
