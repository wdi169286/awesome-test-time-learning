"""Source preparation x deployment computation x query family.

The explicit Walsh dictionary is an inductive prior, not an architectural
reproduction. Both source branches receive identical supports and task queries;
the conventional branch trains through attention rather than a fast-weight write.
"""
import copy, itertools, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core import cli,config,run,seed,Writer,save,metric

def banks(bits):
    pairs=list(itertools.combinations(range(bits),2))
    return pairs[::3], [x for i,x in enumerate(pairs) if i%3], list(itertools.combinations(range(bits),3))

def episodes(random_seed,n,bits=8,support=32,queries=16,family='source',visual=False):
    rng=np.random.default_rng(random_seed)
    held,source,composed=banks(bits)
    patterns=((np.arange(2**bits)[:,None]>>np.arange(bits))&1)*2-1
    xs=[];xq=[];ys=[];yq=[];ids=[]
    for j in range(n):
        indices=rng.choice(len(patterns),support+queries,replace=False)
        s,q=indices[:support],indices[support:]
        bank=composed if family=='composition' else held if family=='heldout' else source
        relation=bank[int(rng.integers(len(bank)))];polarity=rng.choice([-1,1])
        y=np.prod(patterns[:,relation],axis=1)*polarity
        if family=='recall':q=s[rng.integers(support,size=queries)]
        def encode(x):
            if not visual:return x.astype('float32')
            # Render each binary symbol as a 2x2 light/dark tile. Per-tile noise
            # is independent of the rule, labels and evaluation split.
            a=np.repeat(x[...,None],4,axis=-1)*.7+rng.normal(0,.08,(*x.shape,4))
            return a.reshape(*x.shape[:-1],bits*4).astype('float32')
        xs.append(encode(patterns[s]));xq.append(encode(patterns[q]))
        ys.append(y[s]);yq.append(y[q]);ids.append(dict(episode=j,relation=list(relation),polarity=int(polarity),support=s.tolist(),query=q.tolist()))
    return [torch.tensor(np.asarray(v),dtype=torch.float32) for v in [xs,xq,ys,yq]],ids

class Learner(nn.Module):
    def __init__(self,bits=8,visual=False):
        super().__init__();self.bits,self.visual=bits,visual
        self.dictionary=[()] + [c for k in [1,2,3] for c in itertools.combinations(range(bits),k)]
        d=len(self.dictionary)
        self.log_importance=nn.Parameter(torch.zeros(d))
        self.log_rate=nn.Parameter(torch.tensor(1.0))
        self.log_temperature=nn.Parameter(torch.tensor(1.0))
        self.log_scale=nn.Parameter(torch.tensor(1.0))
    def features(self,x):
        if self.visual:x=x.reshape(*x.shape[:-1],self.bits,4).mean(-1)/.7
        values=[torch.ones_like(x[...,0]) if not c else x[...,list(c)].prod(-1) for c in self.dictionary]
        z=torch.stack(values,-1)*self.log_importance.clamp(-3,3).exp()
        return F.normalize(z,dim=-1)
    def forward(self,xs,ys,xq,update=True):
        k,q=self.features(xs),self.features(xq)
        w=k.new_zeros((*k.shape[:-2],k.shape[-1]))
        # The exact same four write operations are executed by both branches.
        for _ in range(4):
            residual=(k@w[...,None]).squeeze(-1)-ys
            grad=(k.transpose(-1,-2)@residual[...,None]).squeeze(-1)/k.shape[-2]
            w=w-self.log_rate.clamp(-2,3).exp()*grad
        if update:pred=(q@w[...,None]).squeeze(-1)
        else:
            attn=(q@k.transpose(-1,-2)*self.log_temperature.clamp(-2,4).exp()).softmax(-1)
            pred=(attn@ys[...,None]).squeeze(-1)
        pred=pred*self.log_scale.clamp(-2,4).exp()
        return torch.stack([-pred,pred],-1)

def loss(logits,y):return F.cross_entropy(logits.reshape(-1,2),(y.reshape(-1)>0).long())

def main(a):
    cfg=config()['E1'];device='cuda:'+str(a.gpu) if torch.cuda.is_available() else 'cpu'
    with run(a.out,'E1',a.pilot) as out:
        rec=Writer(out/'records.jsonl.gz');trainlog=Writer(out/'training.jsonl')
        seeds=[6101] if a.pilot else config()['seeds']
        modes=['conventional','joint'] if a.pilot else cfg['source_modes']
        for input_name in cfg['inputs']:
            visual=input_name=='rendered_symbols'
            for s in seeds:
                for mode in modes:
                    seed(s);model=Learner(cfg['bits'],visual).to(device)
                    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
                    val,_=episodes(11001,100,visual=visual)
                    val=[x.to(device) for x in val]
                    best=float('inf');state=None
                    for step in range(80 if a.pilot else cfg['steps']):
                        batch,_=episodes(200000+s*10000+step,cfg['batch'],visual=visual)
                        xs,xq,ys,yq=[x.to(device) for x in batch]
                        optimizer.zero_grad(set_to_none=True)
                        task=loss(model(xs,ys,xq,mode!='conventional'),yq)
                        recall=loss(model(xs,ys,xs,mode!='conventional'),ys)
                        objective=recall if mode=='recall' else .5*(recall+task) if mode=='joint' else task
                        objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                        if (step+1)%200==0 or step==0 or a.pilot and step==79:
                            with torch.no_grad():v=float(loss(model(val[0],val[2],val[1],mode!='conventional'),val[3]))
                            trainlog.add(input=input_name,seed=s,mode=mode,step=step+1,validation_loss=v)
                            if v<best:best=v;state=copy.deepcopy(model.state_dict())
                    model.load_state_dict(state)
                    torch.save(model.state_dict(),out/f'{input_name}_{s}_{mode}.pt')
                    with torch.no_grad():
                        competence=float((model(val[0],val[2],val[1],True).argmax(-1)==(val[3]>0)).float().mean())
                    save(out/f'gate_{input_name}_{s}_{mode}.json',dict(validation_accuracy=competence,threshold=cfg['competence_threshold'],passed=competence>=cfg['competence_threshold'],interpretation='Failed competence gates restrict generalization claims; test cohort is not used to select parameters'))
                    for family in ['recall','source','heldout','composition']:
                        data,ids=episodes(49001 if a.pilot else 99001,8 if a.pilot else cfg['episodes'],family=family,visual=visual)
                        for start in range(0,len(ids),32):
                            xs,xq,ys,yq=[x[start:start+32].to(device) for x in data]
                            for update in [False,True]:
                                with torch.no_grad():result=metric(model(xs,ys,xq,update),yq>0)
                                for j,meta in enumerate(ids[start:start+32]):
                                    rec.add(block='E1',seed=s,input=input_name,source=mode,updated=update,family=family,unit=meta['episode'],**meta,**{k:v[j] for k,v in result.items()})
                    print(input_name,s,mode,'validation',round(competence,4),flush=True)
        rec.close();trainlog.close()

if __name__=='__main__':main(cli('E1').parse_args())
