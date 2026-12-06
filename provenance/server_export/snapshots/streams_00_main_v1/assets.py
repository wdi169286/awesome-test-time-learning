"""Stage existing public weights on the shared research volume."""
from pathlib import Path
import shutil,json,subprocess,sys
from core import cli,run,BASE,save,digest

def main(a):
    with run(a.out,'assets',a.pilot) as out:
        source=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots'
        for snap in source.iterdir() if source.exists() else []:
            dest=BASE/'models/Qwen--Qwen3-1.7B';dest.mkdir(parents=True,exist_ok=True)
            for p in snap.iterdir():
                if not p.is_file() or p.suffix=='.bin':continue
                target=dest/p.name
                if not target.exists() or target.stat().st_size!=p.stat().st_size:shutil.copy2(p,target)
            save(dest/'READY.json',dict(source=str(snap),files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in dest.iterdir() if p.is_file() and p.name!='READY.json'}))
            print('staged',str(dest),flush=True);break
        # Preserve pinned repository commits for every reused author component.
        official=Path('/home/featurize/work/ttt_survey_20261128/extensions_20261129_v3/official_sources')
        records={}
        for name in ['Fewshot-TTT','TPT','TDA']:
            root=official/name
            command=subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True)
            records[name]=dict(root=str(root),commit=command.stdout.strip(),returncode=command.returncode)
        save(out/'official_components.json',records)
        (BASE/'cache/torch/kernels').mkdir(parents=True,exist_ok=True)
        save(out/'environment.json',dict(python=sys.executable,pip_freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True).stdout.splitlines()))

if __name__=='__main__':main(cli('assets').parse_args())
