"""Small recording utilities shared by the new mechanism studies."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import random
import time

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Records:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        assert not self.path.exists(), self.path
        self.file = gzip.open(self.path, 'wt', encoding='utf-8') if self.path.suffix == '.gz' else self.path.open('w', encoding='utf-8')
        self.count = 0
    def add(self, **record):
        self.file.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
        self.count += 1
        if self.count % 100 == 0: self.file.flush()
    def close(self):
        self.file.close()

def seed(value):
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)

def status(out, state, **fields):
    save(Path(out) / 'status.json', dict(state=state, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), **fields))
