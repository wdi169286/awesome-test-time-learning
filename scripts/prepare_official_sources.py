"""Fetch exact official source commits; never copy private server configuration."""
from pathlib import Path
import argparse,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args()
lock=json.loads((ROOT/'experiments/official_sources.lock.json').read_text())
base=a.base.resolve()/'legacy/extensions_20261129_v3/official_sources';base.mkdir(parents=True,exist_ok=True)
for name,item in lock.items():
 target=base/name
 if not target.exists():subprocess.run(['git','clone',item['origin'],str(target)],check=True)
 dirty=subprocess.run(['git','-C',str(target),'status','--porcelain'],capture_output=True,text=True,check=True).stdout.strip()
 if dirty:raise SystemExit('Official source has local changes: '+name)
 origin=subprocess.run(['git','-C',str(target),'remote','get-url','origin'],capture_output=True,text=True,check=True).stdout.strip()
 if origin!=item['origin']:raise SystemExit('Unexpected origin: '+name)
 subprocess.run(['git','-C',str(target),'fetch','origin',item['commit']],check=True)
 subprocess.run(['git','-C',str(target),'checkout','--detach',item['commit']],check=True)
 head=subprocess.run(['git','-C',str(target),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
 assert head==item['commit']
print(json.dumps({'status':'passed','components':list(lock)}))
