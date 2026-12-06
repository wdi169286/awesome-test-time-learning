"""Validate main/pilot identity exclusion before the long stream queue reaches E3."""
import json
from core import cli,run,save
from history import feature_bank

if __name__=='__main__':
    a=cli('Stream cohort integrity').parse_args()
    with run(a.out,'stream_integrity',True) as out:
        banks,text=feature_bank(out,a.gpu,False);checks=[]
        for p in out.parent.glob('*pilot*/partition.json'):
            domains=json.loads(p.read_text())['domains']
            for i,(bank,part) in enumerate(zip(banks,domains)):
                overlap=set(bank['ids'])&set(sum(part.values(),[]))
                checks.append(dict(pilot=p.parent.name,domain=i,overlap=len(overlap)))
                assert not overlap,(p,i,sorted(overlap)[:10])
        save(out/'identity_check.json',dict(passed=True,checks=checks,main_sizes=[len(b['ids']) for b in banks]))
