"""Small descriptive development report. No development scores enter the article."""
import gzip,json
from pathlib import Path
import numpy as np
import sys
for path in Path(sys.argv[1]).glob('*/predictions.jsonl.gz'):
    rows=[json.loads(line) for line in gzip.open(path,'rt')]
    for update in ['gradient','diagonal']:
        for family in ['association','rule','composition','random_table']:
            part=[r for r in rows if r['deployment_update']==update and r['family']==family]
            scores={key:round(float(np.mean([np.mean(np.argmax(r['logits'][key],axis=-1)==r['targets']) for r in part])),4) for key in part[0]['logits']}
            print(path.parent.name,update,family,scores)
