"""Serve the original released robot policy in its official JAX environment."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--robot-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--port',type=int,default=18444);a=p.parse_args()
root=a.robot_root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
source=R/'code/ttt_mechanism_study/robot_server.py';text=source.read_text(encoding='utf-8')
old='/home/featurize/work/ttt_mechanism_20261203/robot_environment';assert text.count(old)==1
target=out/'portable_robot_server.py';target.write_text(text.replace(old,str(root).replace('\\','/')),encoding='utf-8')
(out/'path_binding.json').write_text(json.dumps({'original_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'portable_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'path_substitution_only':{old:str(root)}},indent=2),encoding='utf-8')
paths=[R/'code/ttt_mechanism_study',root/'policy/src',root/'policy/packages/openpi-client/src']
env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)))
subprocess.run([sys.executable,str(target),'--out',str(out),'--port',str(a.port)],env=env,check=True)
