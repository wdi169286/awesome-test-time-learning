"""Auditable records, independent units and fail-closed result publication."""
from pathlib import Path
import contextlib, gzip, hashlib, json, os, random, time
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get('CH8_BASE', '/home/featurize/work/ttl_ch8_20261204'))

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def config(): return json.loads((ROOT/'protocol.json').read_text())

def seed(value):
    import torch
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    torch.cuda.manual_seed_all(value); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

class Writer:
    def __init__(self, path):
        path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        self.f=gzip.open(path,'xt',encoding='utf-8') if path.suffix=='.gz' else path.open('x',encoding='utf-8')
        self.count=0
    def add(self, **row):
        self.f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        self.count+=1
        if self.count%20==0:self.f.flush()
    def close(self):self.f.close()

def rows(path):
    path=Path(path)
    with (gzip.open(path,'rt',encoding='utf-8') if path.suffix=='.gz' else path.open(encoding='utf-8')) as f:
        for line in f:
            if line.strip(): yield json.loads(line)

@contextlib.contextmanager
def run(out, block, pilot):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    began=time.time()
    save(out/'status.json',dict(state='running',block=block,pilot=pilot,started=began))
    save(out/'binding.json',dict(protocol=config(),source_hashes={p.name:digest(p) for p in ROOT.glob('*.py')},protocol_sha256=digest(ROOT/'protocol.json')))
    try:
        yield out
    except BaseException as e:
        save(out/'status.json',dict(state='failed',block=block,pilot=pilot,error=type(e).__name__,message=str(e),seconds=time.time()-began))
        raise
    else:
        save(out/'status.json',dict(state='complete',block=block,pilot=pilot,seconds=time.time()-began))

def metric(logits, targets):
    import torch
    p=logits.float().softmax(-1)
    t=torch.as_tensor(targets,device=p.device,dtype=torch.long)
    return dict(correct=(p.argmax(-1)==t).cpu().tolist(), nll=(-p.gather(-1,t[...,None]).squeeze(-1).clamp_min(1e-30).log()).cpu().tolist(), probabilities=p.cpu().tolist())

def crossed_interval(matrix, seed_value=9271, draws=3000):
    """Resample independent run seeds AND common paired task identities."""
    a=np.asarray(matrix,dtype=float)
    if a.ndim!=2 or min(a.shape)<2:raise ValueError('Need at least two seeds and two paired units')
    rng=np.random.default_rng(seed_value)
    values=[]
    for start in range(0,draws,256):
        count=min(256,draws-start)
        si=rng.integers(a.shape[0],size=(count,a.shape[0]))
        ui=rng.integers(a.shape[1],size=(count,a.shape[1]))
        values.extend(a[si[:,:,None],ui[:,None,:]].mean((1,2)).tolist())
    return dict(mean=float(a.mean()),seed_sd=float(a.mean(1).std(ddof=1)),ci95=np.quantile(values,[.025,.975]).tolist(),seeds=a.shape[0],units=a.shape[1])

def cli(block):
    import argparse
    p=argparse.ArgumentParser(description=block)
    p.add_argument('--out',required=True);p.add_argument('--pilot',action='store_true')
    p.add_argument('--gpu',type=int,default=0)
    return p
