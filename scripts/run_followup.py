"""Run one declared follow-up command under an immutable protocol."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True)
p.add_argument('--implementation',choices=['followup','followup_v2'],default='followup_v2')
p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args()
args=a.arguments[1:]if a.arguments[:1]==['--']else a.arguments
if not args:raise SystemExit('Provide a command after --, for example: -- tests')
root=a.root.resolve();source=a.protocol.resolve();target=root/'protocol/followup_protocol.json';target.parent.mkdir(parents=True,exist_ok=True)
if target.exists()and target.read_bytes()!=source.read_bytes():raise SystemExit('Existing root has a different immutable protocol.')
if not target.exists():shutil.copy2(source,target)
env=dict(os.environ,PYTHONPATH=str(ROOT/'code/ch8_study'))
subprocess.run([sys.executable,'-m',a.implementation,'--root',str(root),*args],env=env,check=True)
