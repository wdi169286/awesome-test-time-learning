"""Natural-image cache applicability with matched budgets and disjoint probes.

CIFAR-10.1 is an independent collection, not an adversarially strong domain shift.
The observed router uses unlabeled source-development features only. True domain
identity is available solely to an explicitly extra-information oracle reference.
"""
from pathlib import Path
import argparse,copy,json,math,operator,time,urllib.request
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from common import Records,save,seed,sha,status
from language import functions,OLD
from vision import load,tpt_root

CLASSES=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
DATA=Path('/home/featurize/work/ttt_mechanism_20261203/natural_data')

def source():return OLD/'extensions_20261129_v3/official_sources/TDA'

def official():
    funcs=functions(source()/'tda_runner.py',['update_cache','compute_cache_logits'],dict(torch=torch,F=F,operator=operator))
    import yaml
    return funcs,yaml.safe_load((source()/'configs/imagenet.yaml').read_text())

def partition(labels,random_seed,counts=(10,80,30),excluded=None):
    result={'development':[],'stream':[],'probe':[]}
    for c in range(10):
        eligible=np.setdiff1d(np.flatnonzero(np.array(labels)==c),list(excluded or []))
        indices=np.random.default_rng(random_seed+c).permutation(eligible)
        assert len(indices)>=sum(counts)
        offset=0
        for key,count in zip(['development','stream','probe'],counts):
            result[key].extend(indices[offset:offset+count].tolist());offset+=count
    assert not set(result['probe'])&set(result['stream']+result['development'])
    return result

def feature_bank(out,gpu,pilot):
    from torchvision.datasets import CIFAR10
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode
    DATA.mkdir(parents=True,exist_ok=True)
    olddata=OLD/'extensions_20261129_v1/results/mechanism_extension_v1/data'
    cifar=CIFAR10(str(olddata),train=False,download=True)
    arrays=[]
    for suffix in ['data','labels']:
        path=DATA/f'cifar10.1_v6_{suffix}.npy'
        if not path.exists():urllib.request.urlretrieve('https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/'+path.name,path)
        arrays.append(np.load(path,allow_pickle=False))
    datasets=[(cifar.data,np.array(cifar.targets)),tuple(arrays)]
    # Remove every image used by the earlier CIFAR mechanism transfers. Selection
    # is independent of correctness and does not remove CIFAR-10.1 identities.
    previous=set()
    for extension in ['v1','v2','v3']:
        root=OLD/f'extensions_20261129_{extension}/results'
        for path in root.glob('*/image_partition.json'):
            for values in json.loads(path.read_text()).values():previous.update(values)
    pilot_path=Path('/home/featurize/work/ttt_mechanism_20261203/server_0/results/C_development_v1/partition.json')
    heldout=json.loads(pilot_path.read_text())['domains'] if not pilot else [dict(),dict()]
    parts=[]
    for domain,(_,labels) in enumerate(datasets):
        excluded=(previous if domain==0 else set())|set(sum(heldout[domain].values(),[]))
        parts.append(partition(labels,63100 if pilot else 99100,(10,80,30) if pilot else (10,40,20),excluded))
        assert not excluded&set(sum(parts[-1].values(),[]))
    assert not previous&set(sum(parts[0].values(),[]))
    model,_,checkpoint=load(gpu,CLASSES);model.requires_grad_(False)
    transform=T.Compose([T.Resize(224,interpolation=InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor(),T.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    banks=[]
    for domain,((images,labels),part) in enumerate(zip(datasets,parts)):
        ids=sum([part[k] for k in ['development','stream','probe']],[]);features=[]
        for offset in range(0,len(ids),32):
            x=torch.stack([transform(Image.fromarray(images[i])) for i in ids[offset:offset+32]]).to('cuda:'+str(gpu))
            with torch.no_grad(),torch.cuda.amp.autocast():z=F.normalize(model.image_encoder(x.type(model.dtype)),dim=-1)
            features.append(z.detach().cpu().half())
        banks.append(dict(ids=ids,features=torch.cat(features),labels=[int(labels[i]) for i in ids],partition=part))
    with torch.no_grad(),torch.cuda.amp.autocast():text=model.get_text_features().detach().cpu().half()
    save(out/'partition.json',dict(domains=parts,excluded_earlier_CIFAR_ids=sorted(previous),CIFAR101_hashes={p.name:sha(p) for p in DATA.glob('*.npy')}))
    torch.save(dict(banks=banks,text=text),out/'features.pt')
    del model;torch.cuda.empty_cache()
    return banks,text

def router_fit(banks):
    # Two deterministic k-means centers, with no domain labels in fitting.
    values=torch.cat([b['features'][:100].float() for b in banks])
    center=values.mean(0);_,_,v=torch.pca_lowrank(values-center,q=4,center=False)
    z=(values-center)@v
    centers=torch.stack([z[0],z[(z-z[0]).square().sum(-1).argmax()]])
    for _ in range(25):
        assignment=torch.cdist(z,centers).argmin(-1)
        updated=torch.stack([z[assignment==k].mean(0) if (assignment==k).any() else centers[k] for k in range(2)])
        if torch.allclose(updated,centers):break
        centers=updated
    def route(x):return int(torch.cdist(((x.float().cpu()-center)@v).reshape(1,-1),centers).argmin())
    return route,dict(center=center.tolist(),projection=v.tolist(),centers=centers.tolist(),fit='unlabeled source-development features, independent from stream and probes')

class Cache:
    def __init__(self,funcs,params,weights,mode):
        self.f,self.p,self.weights,self.mode=funcs,params,weights,mode
        self.banks={};self.provenance={};self.time=0;self.next_id=0
        self.capacity=10*(params['positive']['shot_capacity']+params['negative']['shot_capacity'])
    def count(self):return sum(len(items) for pair in self.banks.values() for cache in pair for items in cache.values())
    def clear(self):self.banks={};self.provenance={}
    def write(self,z,domain,cluster,identity):
        self.time+=1
        bank=cluster if self.mode=='observed_route' else domain if self.mode=='oracle_route' else 0
        pos,neg=self.banks.setdefault(bank,({},{}))
        logits=100*z@self.weights;p=logits.softmax(-1);entropy=-(p*logits.log_softmax(-1)).sum()
        predicted=int(logits.argmax(-1));feature=z.detach().clone()
        self.provenance[id(feature)]=dict(domain=domain,cluster=cluster,identity=identity,time=self.time,pseudo_label=predicted)
        self.f['update_cache'](pos,predicted,[feature,entropy.detach().clone()],self.p['positive']['shot_capacity'])
        n=self.p['negative'];normalized=float(entropy)/math.log(10)
        if n['entropy_threshold']['lower']<normalized<n['entropy_threshold']['upper']:
            self.f['update_cache'](neg,predicted,[feature,entropy.detach().clone(),p.detach().clone()],n['shot_capacity'],True)
        # Routing has the same global budget as retention, including both caches.
        while self.count()>self.capacity:
            choices=[(float(item[1]),self.provenance[id(item[0])]['time'],cache,c,i) for pair in self.banks.values() for cache in pair for c,items in cache.items() for i,item in enumerate(items)]
            _,_,cache,c,i=max(choices,key=lambda row:(row[0],-row[1]))
            del cache[c][i]
            if not cache[c]:del cache[c]
        assert self.count()<=self.capacity
        admitted=any(item[0] is feature for pair in self.banks.values() for cache in pair for items in cache.values() for item in items)
        return dict(pseudo_label=predicted,entropy=float(entropy),admitted=admitted,bank=bank,occupancy=self.count(),capacity=self.capacity)
    def read(self,z,domain,cluster,fixed_filter=None):
        output=100*z@self.weights
        bank=cluster if self.mode=='observed_route' else domain if self.mode=='oracle_route' else 0
        pair=self.banks.get(bank,({},{}))
        for negative,cache in enumerate(pair):
            if fixed_filter:
                cache={c:[item for item in items if self.provenance[id(item[0])][fixed_filter]==(domain if fixed_filter=='domain' else cluster)] for c,items in cache.items()}
                cache={c:items for c,items in cache.items() if items}
            if not cache:continue
            params=self.p['negative' if negative else 'positive'];threshold=params.get('mask_threshold')
            thresholds=(threshold['lower'],threshold['upper']) if threshold else None
            if self.mode!='decay':value=self.f['compute_cache_logits'](z,cache,params['alpha'],params['beta'],self.weights,thresholds)
            else:
                # Exact same cache kernel with an explicit recency multiplier.
                entries=[(c,item) for c in sorted(cache) for item in cache[c]]
                keys=torch.cat([item[0] for c,item in entries]).t()
                ages=torch.tensor([self.time-self.provenance[id(item[0])]['time'] for c,item in entries],device=z.device,dtype=z.dtype)
                if negative:
                    p=torch.cat([item[2] for c,item in entries]);values=((p>thresholds[0])&(p<thresholds[1])).to(z.dtype)
                else:values=F.one_hot(torch.tensor([c for c,item in entries],device=z.device),10).to(z.dtype)
                affinity=z@keys
                value=params['alpha']*((-params['beta']+params['beta']*affinity).exp()*(-ages/200).exp())@values
            output=output-value if negative else output+value
        return output

def preflight(out,gpu):
    funcs,params=official();weights=F.normalize(torch.randn(512,10,device='cuda:'+str(gpu)),dim=0).half()
    cache=Cache(funcs,params,weights,'retain')
    for i in range(200):cache.write(F.normalize(torch.randn(1,512,device=weights.device),dim=-1).half(),i%2,i%2,i)
    z=F.normalize(torch.randn(1,512,device=weights.device),dim=-1).half();actual=cache.read(z,0,0)
    expected=100*z@weights
    pos,neg=cache.banks[0]
    if pos:expected+=funcs['compute_cache_logits'](z,pos,params['positive']['alpha'],params['positive']['beta'],weights)
    if neg:
        n=params['negative'];m=n['mask_threshold'];expected-=funcs['compute_cache_logits'](z,neg,n['alpha'],n['beta'],weights,(m['lower'],m['upper']))
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    cache.mode='decay'
    aged=cache.read(z,0,0);reference=100*z.float()@weights.float()
    for negative,bank in enumerate(cache.banks[0]):
        params_for_cache=params['negative' if negative else 'positive']
        for c,entries in bank.items():
            for item in entries:
                age=cache.time-cache.provenance[id(item[0])]['time']
                affinity=z.float()@item[0].float().t()
                if negative:
                    m=params_for_cache['mask_threshold'];v=((item[2]>m['lower'])&(item[2]<m['upper'])).float()
                else:v=F.one_hot(torch.tensor([c],device=z.device),10).float()
                term=params_for_cache['alpha']*torch.exp(-params_for_cache['beta']+params_for_cache['beta']*affinity-age/200)@v
                reference=reference-term if negative else reference+term
    torch.testing.assert_close(aged.float(),reference,atol=.05,rtol=.003)
    old=cache.count();cache.read(z,1,0,fixed_filter='domain');assert old==cache.count()
    for mode in ['observed_route','oracle_route']:
        test=Cache(funcs,params,weights,mode)
        for i in range(200):test.write(F.normalize(torch.randn(1,512,device=weights.device),dim=-1).half(),i%2,i%2,i)
        assert test.count()<=cache.capacity
    labels=np.repeat(np.arange(10),200);excluded=sum([list(range(c*200,c*200+120)) for c in range(10)],[])
    p=partition(labels,99,(10,40,20),excluded)
    assert [len(p[k]) for k in ['development','stream','probe']]==[100,400,200]
    assert not set(sum(p.values(),[]))&set(excluded)
    save(out/'preflight.json',dict(status='passed',source_hashes={n:sha(Path(__file__).parent/n) for n in ['history.py','vision.py','language.py','native.py','common.py','PROTOCOL.json']},checks=['official_positive_and_negative_cache_logit_parity','recency_kernel_FP32_reference','routing_global_budget','read_only_probe','cache_provenance','domain_and_label_separation','development_and_main_identity_exclusion']))

def run(out,gpu,pilot):
    banks,text=feature_bank(out,gpu,pilot);route,router=router_fit(banks)
    save(out/'router.json',router)
    weights=text.to('cuda:'+str(gpu)).t();funcs,params=official();save(out/'TDA_parameters.json',params)
    records=Records(out/'probes.jsonl.gz');writes=Records(out/'writes.jsonl.gz');start=time.monotonic()
    lookup=[{identity:i for i,identity in enumerate(b['ids'])} for b in banks]
    def item(domain,identity):
        b=banks[domain];i=lookup[domain][identity]
        z=b['features'][i:i+1].to(weights.device)
        return z,b['labels'][i],route(z)
    for stream_seed in ([64000] if pilot else [5101,5102,5103,5104,5105]):
        for correlation in ['iid','class_runs']:
            for schedule in ['AAAA','AABB','ABBA','ABAB']:
                streams=[];used=[0,0]
                orders=[]
                for d in range(2):
                    ids=banks[d]['partition']['stream'];rng=np.random.default_rng(stream_seed+d)
                    # Each block is class-balanced; correlation changes order only.
                    per_class=len(ids)//10;per_block=per_class//4
                    groups=[rng.permutation(ids[c*per_class:(c+1)*per_class]).tolist() for c in range(10)]
                    blocks=[sum([g[j*per_block:(j+1)*per_block] for g in groups],[]) for j in range(4)]
                    orders.append([rng.permutation(block).tolist() if correlation=='iid' else block for block in blocks])
                for block,letter in enumerate(schedule):
                    domain=int(letter=='B');streams.append((domain,orders[domain][used[domain]]));used[domain]+=1
                methods={name:Cache(funcs,params,weights,name) for name in ['reset','retain','decay','observed_route','oracle_route']}
                for block,(domain,ids) in enumerate(streams):
                    methods['reset'].clear()
                    for identity in ids:
                        z,target,cluster=item(domain,identity)
                        for name,cache in methods.items():
                            event=cache.write(z,domain,cluster,identity)
                            writes.add(seed=stream_seed,correlation=correlation,schedule=schedule,block=block,domain=domain,identity=identity,cluster=cluster,method=name,target=target,**event)
                    for probe_domain in [0,1]:
                        for identity in banks[probe_domain]['partition']['probe']:
                            z,target,cluster=item(probe_domain,identity)
                            outputs={name:cache.read(z,probe_domain,cluster).float().cpu().flatten().tolist() for name,cache in methods.items()}
                            outputs['frozen']=(100*z@weights).float().cpu().flatten().tolist()
                            # Fixed contents isolate addressing from altered admission.
                            for field in ['domain','cluster']:
                                outputs['fixed_history_filter_'+field]=methods['retain'].read(z,probe_domain,cluster,fixed_filter=field).float().cpu().flatten().tolist()
                            records.add(seed=stream_seed,correlation=correlation,schedule=schedule,block=block,current_domain=domain,probe_domain=probe_domain,identity=identity,cluster=cluster,target=target,logits=outputs,development=pilot)
                status(out,'running',seed=stream_seed,correlation=correlation,schedule=schedule,records=records.count,seconds=time.monotonic()-start)
    records.close();writes.close();status(out,'complete',records=records.count,seconds=time.monotonic()-start,development=pilot)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--pilot',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    seed(63000);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.cuda.set_device(a.gpu)
    try:
        if a.preflight:preflight(out,a.gpu)
        else:run(out,a.gpu,a.pilot)
    except Exception as e:status(out,'failed',error_type=type(e).__name__,message=str(e));raise
