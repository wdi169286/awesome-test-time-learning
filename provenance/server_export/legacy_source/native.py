"""A source-trained TTT-Linear, paired source/deployment writes and valid state tests."""
from itertools import combinations
from pathlib import Path
import argparse
import copy
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import Records, save, seed, sha, status

def rule_banks(bits=10):
    singles = [1 << i for i in range(bits)]
    pairs = [sum(1 << i for i in pair) for pair in combinations(range(bits), 2)]
    # A deterministic structural split, independent of outcomes or random seeds.
    held = [m for i, m in enumerate(pairs) if i % 3 == 0]
    source = singles + [m for m in pairs if m not in held]
    triples = [sum(1 << i for i in t) for t in combinations(range(bits), 3)]
    assert not set(source) & set(held) and not set(source + held) & set(triples)
    return source, held, triples

def gf2_rank(matrix):
    a = np.array(matrix, dtype=np.uint8, copy=True) % 2
    rank = 0
    for column in range(a.shape[1]):
        candidates = np.flatnonzero(a[rank:, column])
        if not len(candidates): continue
        pivot = rank + int(candidates[0])
        a[[rank, pivot]] = a[[pivot, rank]]
        for row in range(a.shape[0]):
            if row != rank and a[row, column]: a[row] ^= a[rank]
        rank += 1
        if rank == a.shape[0]: break
    return rank

class Episodes:
    def __init__(self, random_seed, bits=10, support=16, queries=16):
        self.rng = np.random.default_rng(random_seed)
        self.bits, self.support, self.queries = bits, support, queries
        self.patterns = ((np.arange(2**bits)[:, None] >> np.arange(bits)) & 1).astype(np.float32)
        self.source, self.held, self.triples = rule_banks(bits)
        self.counter = 0
    def draw(self, batch, family, device='cpu', dtype=torch.float32, retain=False):
        rng, n = self.rng, len(self.patterns)
        supports, queries, sy, qy, metadata = [], [], [], [], []
        bank = {'source': self.source, 'rule': self.held, 'composition': self.triples}.get(family)
        for _ in range(batch):
            while True:
                permutation = rng.permutation(n)
                si, qi = permutation[:self.support], permutation[self.support:self.support+self.queries]
                if bank is None or gf2_rank(np.column_stack([self.patterns[si], np.ones(len(si))])) == self.bits + 1: break
            polarity = int(rng.integers(2))
            if family in ['association', 'random_table']:
                labels = rng.integers(2, size=n)
                rule = None
                if family == 'association': qi = si[rng.choice(len(si), self.queries, replace=True)]
            else:
                rule = int(rng.choice(bank))
                mask = np.array([(rule >> i) & 1 for i in range(self.bits)])
                labels = ((self.patterns.astype(np.int64) @ mask) % 2) ^ polarity
            supports.append(self.patterns[si] * 2 - 1)
            queries.append(self.patterns[qi] * 2 - 1)
            sy.append(labels[si]); qy.append(labels[qi])
            metadata.append(dict(episode=self.counter, family=family, rule=rule, polarity=polarity, support_ids=si.tolist(), query_ids=qi.tolist(), cluster='rule_'+str(rule)+'_'+str(polarity) if rule is not None else 'episode_'+str(self.counter)))
            self.counter += 1
        tensors = [torch.as_tensor(np.asarray(x), device=device, dtype=dtype if i < 2 else torch.long) for i, x in enumerate([supports,queries,sy,qy])]
        return (*tensors, metadata)

class NativeTTT(nn.Module):
    def __init__(self, bits=10, key_dimension=32, value_dimension=8):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(bits,64), nn.Tanh(), nn.Linear(64,key_dimension))
        self.query = nn.Sequential(nn.Linear(bits,64), nn.Tanh(), nn.Linear(64,key_dimension))
        self.value = nn.Embedding(2,value_dimension)
        self.initial = nn.Parameter(torch.zeros(key_dimension,value_dimension))
        self.log_rate = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.readout = nn.Sequential(nn.Linear(value_dimension+bits,32),nn.Tanh(),nn.Linear(32,2))
    def keys(self,x): return F.normalize(self.key(x),dim=-1,eps=1e-6)
    def queries(self,x): return F.normalize(self.query(x),dim=-1,eps=1e-6)
    def write(self,xs,ys,update='gradient',multiplier=1.0,steps=4):
        # No query input or query label is available to this routine.
        k, v = self.keys(xs), self.value(ys)
        w = self.initial.unsqueeze(0).expand(xs.shape[0],-1,-1)
        losses = []
        for _ in range(steps):
            residual = k @ w - v
            losses.append(0.5 * residual.square().sum(-1).mean(-1))
            gradient = k.transpose(-1,-2) @ residual / xs.shape[1]
            if update == 'diagonal':
                gradient = gradient * (k.square().mean(1)+0.01).rsqrt().unsqueeze(-1)
            elif update != 'gradient': raise ValueError(update)
            w = w - F.softplus(self.log_rate) * multiplier * gradient
        return w, torch.stack(losses,dim=1) if losses else xs.new_zeros(xs.shape[0],0)
    def predict(self,w,xq):
        read = self.queries(xq) @ w
        return self.readout(torch.cat([read,xq],dim=-1))
    def attention(self,xs,ys,xq):
        attention = (self.queries(xq) @ self.keys(xs).transpose(-1,-2) * 8).softmax(-1)
        read = attention @ self.value(ys)
        return self.readout(torch.cat([read,xq],dim=-1))

def query_loss(logits, target):
    return F.cross_entropy(logits.flatten(0,1),target.flatten())

def source_train(config, source_update, source_seed, out, device, pilot=False):
    cfg = config['A']
    seed(source_seed)
    model = NativeTTT(cfg['input_bits'],cfg['key_dimension'],cfg['value_dimension']).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg['outer_learning_rate'])
    train = Episodes(source_seed+10000,cfg['input_bits'],cfg['support'],cfg['queries'])
    validation = []
    for family in ['association','source']:
        validation.append(Episodes(42001,cfg['input_bits'],cfg['support'],cfg['queries']).draw(128,family,device))
    steps = 750 if pilot else cfg['outer_steps']
    records = Records(out / 'training.jsonl')
    best, best_state = float('inf'), None
    began = time.monotonic()
    for step in range(steps):
        xs,xq,ys,yq,_ = train.draw(cfg['outer_batch'],'association' if step%2==0 else 'source',device)
        optimizer.zero_grad(set_to_none=True)
        w, inner = model.write(xs,ys,source_update,steps=cfg['inner_steps'])
        logits = model.predict(w,xq)
        loss = query_loss(logits,yq)
        assert torch.isfinite(loss), (step,'nonfinite outer loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        assert torch.isfinite(norm)
        optimizer.step()
        if (step+1)%250==0 or step==0:
            with torch.no_grad():
                values=[]
                for a,b,c,d,_ in validation:
                    state,_=model.write(a,c,source_update,steps=cfg['inner_steps'])
                    values.append(float(query_loss(model.predict(state,b),d)))
            val = float(np.mean(values))
            records.add(step=step+1,outer_loss=float(loss),inner_loss=float(inner.mean()),gradient_norm=float(norm),validation_loss=val,validation_families=['association','source'])
            if val < best:
                best, best_state = val, copy.deepcopy(model.state_dict())
            status(out,'training',source_seed=source_seed,source_update=source_update,step=step+1,budget=steps,validation_loss=val)
    records.close()
    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(dict(model=model.state_dict(),source_seed=source_seed,source_update=source_update,steps=steps,validation_loss=best),out/'checkpoint.pt')
    save(out/'training_summary.json',dict(seconds=time.monotonic()-began,selected_validation_loss=best,total_outer_steps=steps,parameter_count=sum(p.numel() for p in model.parameters()),fast_state_parameters=model.initial.numel(),source_rule_ids=train.source,heldout_rule_ids=train.held,heldout_compositions=train.triples))
    return model

def source_calibrate(model, update, cfg, device):
    seed(43001)
    episodes=[]
    for family in ['association','source']:
        episodes.append(Episodes(43001,cfg['input_bits'],cfg['support'],cfg['queries']).draw(128,family,device))
    grid=[]
    with torch.no_grad():
        for multiplier in [0.25,0.5,1.0,2.0,4.0]:
            score=0.0
            for xs,xq,ys,yq,_ in episodes:
                w,_=model.write(xs,ys,update,multiplier,cfg['inner_steps'])
                score+=float(query_loss(model.predict(w,xq),yq))
            grid.append((score,multiplier))
        multiplier=min(grid)[1]
        all_logits=[]; all_targets=[]; reads=[]
        for xs,xq,ys,yq,_ in episodes:
            w,_=model.write(xs,ys,update,multiplier,cfg['inner_steps'])
            all_logits.append(model.predict(w,xq).detach().flatten(0,1))
            all_targets.append(yq.flatten())
            reads.append((model.keys(xq)@w).detach().flatten(0,1))
    logits=torch.cat(all_logits); targets=torch.cat(all_targets); features=torch.cat(reads)
    log_scale=nn.Parameter(torch.zeros((),device=device))
    optimizer=torch.optim.LBFGS([log_scale],max_iter=40,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss=F.cross_entropy(logits*log_scale.clamp(-4,4).exp(),targets)
        loss.backward(); return loss
    optimizer.step(closure)
    # A low-capacity readout fitted only to source-validation states.
    probe=nn.Linear(features.shape[-1],2).to(device)
    probe_optimizer=torch.optim.LBFGS(probe.parameters(),max_iter=60,line_search_fn='strong_wolfe')
    def probe_closure():
        probe_optimizer.zero_grad()
        loss=F.cross_entropy(probe(features),targets)+1e-3*probe.weight.square().sum()
        loss.backward(); return loss
    probe_optimizer.step(probe_closure)
    return multiplier,float(log_scale.detach().clamp(-4,4).exp()),probe,grid

def evaluate(model,cfg,source_update,source_seed,out,device,pilot=False):
    records=Records(out/'predictions.jsonl.gz')
    count=100 if pilot else cfg['episodes_per_family']
    start=time.monotonic()
    for update in ['gradient','diagonal']:
        mult,scale,probe,grid=source_calibrate(model,update,cfg,device)
        save(out/('calibration_'+update+'.json'),dict(multiplier=mult,scale=scale,grid=grid,source_validation_only=True,probe_parameters=sum(p.numel() for p in probe.parameters())))
        torch.save(probe.state_dict(),out/('probe_'+update+'.pt'))
        for family in ['association','rule','composition','random_table']:
            data=Episodes(44001 if pilot else 96001,cfg['input_bits'],cfg['support'],cfg['queries'])
            for offset in range(0,count,32):
                xs,xq,ys,yq,meta=data.draw(min(32,count-offset),family,device)
                with torch.no_grad():
                    w,inner=model.write(xs,ys,update,steps=cfg['inner_steps'])
                    calibrated,cal_inner=model.write(xs,ys,update,mult,steps=cfg['inner_steps'])
                    wrong,_=model.write(xs,1-ys,update,mult,steps=cfg['inner_steps'])
                    shuffled,_=model.write(xs.flip(1),ys.flip(1),update,mult,steps=cfg['inner_steps'])
                    torch.testing.assert_close(calibrated,shuffled,rtol=2e-5,atol=2e-5)
                    logits={'raw':model.predict(w,xq),'calibrated':model.predict(calibrated,xq)*scale,'valid_complement_state':model.predict(wrong,xq)*scale,'zero_write':model.predict(model.initial.unsqueeze(0).expand(xs.shape[0],-1,-1),xq),'frozen_attention':model.attention(xs,ys,xq),'key_probe':probe(model.keys(xq)@calibrated)}
                    support_probe=probe(model.keys(xs)@calibrated)
                for i,m in enumerate(meta):
                    records.add(source_seed=source_seed,source_update=source_update,deployment_update=update,**m,support_labels=ys[i].tolist(),targets=yq[i].tolist(),logits={k:v[i].float().cpu().tolist() for k,v in logits.items()},local_loss=inner[i].tolist(),calibrated_local_loss=cal_inner[i].tolist(),support_probe_accuracy=float((support_probe[i].argmax(-1)==ys[i]).float().mean()),calibration_multiplier=mult,calibration_scale=scale,development=pilot)
            status(out,'evaluating',source_seed=source_seed,source_update=source_update,deployment_update=update,family=family)
    records.close()
    save(out/'evaluation_summary.json',dict(records=records.count,seconds=time.monotonic()-start,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))
    status(out,'complete',source_seed=source_seed,source_update=source_update,records=records.count)

def preflight(out):
    seed(123)
    model=NativeTTT(bits=4,key_dimension=6,value_dimension=3).double()
    xs=torch.randn(2,5,4,dtype=torch.float64)
    ys=torch.tensor([[0,1,0,1,1],[1,1,0,0,1]])
    k=model.keys(xs); v=model.value(ys)
    w=model.initial.detach().clone().requires_grad_(True).unsqueeze(0).expand(2,-1,-1)
    loss=.5*(k@w-v).square().sum(-1).mean(1).sum()
    gradient=torch.autograd.grad(loss,w,create_graph=True)[0]
    actual,_=model.write(xs,ys,steps=1)
    torch.testing.assert_close(actual,w-F.softplus(model.log_rate)*gradient,atol=1e-12,rtol=1e-12)
    # Finite differences check the outer path through key features and values.
    target=torch.tensor([[0,1,1],[1,0,0]])
    xq=torch.randn(2,3,4,dtype=torch.float64)
    for name,parameter,index in [('key',model.key[0].weight,(0,0)),('value',model.value.weight,(0,0)),('initial',model.initial,(0,0))]:
        model.zero_grad()
        state,_=model.write(xs,ys,'diagonal',steps=2)
        outer=query_loss(model.predict(state,xq),target)
        outer.backward()
        analytical=float(parameter.grad[index])
        original=float(parameter[index]); epsilon=1e-5
        with torch.no_grad():
            parameter[index]=original+epsilon
            plus=float(query_loss(model.predict(model.write(xs,ys,'diagonal',steps=2)[0],xq),target))
            parameter[index]=original-epsilon
            minus=float(query_loss(model.predict(model.write(xs,ys,'diagonal',steps=2)[0],xq),target))
            parameter[index]=original
        assert abs(analytical-(plus-minus)/(2*epsilon)) < 1e-7,(name,analytical,(plus-minus)/(2*epsilon))
    data=Episodes(1)
    for family in ['source','rule','composition','random_table','association']:
        a,b,c,d,metadata=data.draw(20,family)
        for row in metadata:
            overlap=set(row['support_ids'])&set(row['query_ids'])
            assert bool(overlap)==(family=='association')
        if family not in ['association','random_table']:
            for row in metadata:
                design=np.column_stack([data.patterns[row['support_ids']],np.ones(16)])
                assert gf2_rank(design)==11
    save(out,dict(status='passed',source_hashes={name:sha(Path(__file__).parent/name) for name in ['native.py','common.py','PROTOCOL.json']},checks=['exact_squared_loss_gradient','outer_key_finite_difference','outer_value_finite_difference','outer_initialization_finite_difference','structural_rule_split','GF2_support_identifiability','query_access_boundary','support_query_identity_checks']))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(args.config).read_text())
    if args.preflight:
        preflight(out/'preflight.json')
        print(json.dumps(dict(status='passed',phase='preflight')))
    else:
        assert (Path(__file__).parent/'preflight.json').exists(),'Run and freeze preflight before training'
        assert json.loads((Path(__file__).parent/'preflight.json').read_text())['status']=='passed'
        device='cuda:'+str(args.gpu)
        for source_seed in ([3100] if args.pilot else config['A']['source_seeds']):
            for update in ['gradient','diagonal']:
                run=out/(str(source_seed)+'_'+update);run.mkdir(exist_ok=False)
                try:
                    model=source_train(config,update,source_seed,run,device,args.pilot)
                    evaluate(model,config['A'],update,source_seed,run,device,args.pilot)
                    del model;torch.cuda.empty_cache()
                except Exception as error:
                    status(run,'failed',error_type=type(error).__name__,message=str(error))
                    raise
        status(out,'complete',development=args.pilot)
