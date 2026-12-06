"""Engineering cohort readout only, never read unfinished final-cohort outcomes."""
from pathlib import Path
import gzip,json,sys
import numpy as np
root=Path(sys.argv[1]);assert 'development' in root.name
rows=[json.loads(line) for line in gzip.open(root/'predictions.jsonl.gz','rt')]
assert all(r['development'] for r in rows)
if 'probabilities' in rows[0]:
    for condition in ['preserved','erased','counterfactual']:
        for step in [0,4]:
            part=[r for r in rows if r['condition']==condition and r['updates']==step]
            print(condition,step,{k:float(np.mean([np.argmax(r['probabilities'][k])==r['target'] for r in part])) for k in part[0]['probabilities']})
else:
    for condition in ['frozen_icl','correct_support','shuffled_labels']:
        part=[r for r in rows if r['condition']==condition]
        print(condition,'n',len(part),'parsed',np.mean([r['generated_class'] is not None for r in part]))
