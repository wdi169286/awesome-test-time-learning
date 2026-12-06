"""Launch the frozen E1--E4 grid with explicit, portable asset paths."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--base',type=Path,required=True)
 p.add_argument('--study',choices=['all','e1','e2-language','e2-vision','e3-language','e3-vision','e3-read','e4-text','e4-vision','e4-robot'],required=True)
 p.add_argument('--gpu',type=int,default=0);p.add_argument('--pilot',action='store_true');p.add_argument('--plan',action='store_true')
 p.add_argument('--clip-checkpoint',type=Path);p.add_argument('--robot-root',type=Path);p.add_argument('--robot-port',type=int,default=18444)
 p.add_argument('--source-run',type=Path);p.add_argument('--read-mechanism',choices=['tda','prototype'],default='tda')
 a=p.parse_args();base=a.base.resolve();jobs=[]
 def add(study,script,extra=()):
  if a.study in ['all',study]:jobs.append((study,script,list(extra)))
 add('e1','e1.py')
 for m in ['Qwen/Qwen3-1.7B','Qwen/Qwen3-0.6B']:add('e2-language','e2_language.py',['--model',m])
 add('e3-language','e3_language.py')
 for b in ['ViT-B/32','RN50']:
  for d in ['rendered','pets']:add('e2-vision','e2_vision.py',['--backbone',b,'--dataset',d])
 for m in ['tda','prototype','prompt']:add('e3-vision','e3.py',['--mechanism',m])
 for m in ['tda','prototype']if a.study=='all'else[a.read_mechanism]:
  if a.study=='all':
   idx=next(i for i,(study,script,extra)in enumerate(jobs)if study=='e3-vision'and extra==['--mechanism',m])
   source=base/'results'/f'replay_{idx:02d}_e3-vision'
  else:source=a.source_run.resolve()if a.source_run else None
  if a.study=='e3-read'and source is None:raise SystemExit('e3-read requires --source-run pointing to the completed original stream.')
  if source is not None:add('e3-read','e3_read_control.py',['--source-run',str(source)])
 add('e4-text','e4.py',['--modality','text']);add('e4-vision','e4.py',['--modality','vision'])
 add('e4-robot','e4_robot.py',['--port',str(a.robot_port)])
 plan=[{'study':x,'script':y,'arguments':z,'pilot':a.pilot}for x,y,z in jobs]
 if a.plan:print(json.dumps(plan,indent=2));return
 code=base/'portable_code';code.mkdir(parents=True,exist_ok=True)
 if any(study=='e3-vision'for study,_,_ in jobs):
  # Reconstruct the original prior/pilot exclusion sets before the frozen
  # partition function runs. This is identity-only staging, not model fitting.
  cohort=ROOT/'experiments/cohorts'
  for source,target in[(cohort/'excluded_development.json',base/'excluded_development/partition.json'),(cohort/'prior_image_exclusions.json',base/'legacy/extensions_20261129_v1/results/prior_recorded_exclusions/image_partition.json')]:
   target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists()and target.read_bytes()!=source.read_bytes():raise SystemExit('Existing cohort exclusion binding differs')
   if not target.exists():shutil.copy2(source,target)
 edits=[]
 path_map={
 '/home/featurize/work/ttt_survey_20261128':str(base/'legacy'),
 '/home/featurize/work/ttt_mechanism_20261203/natural_data':str(base/'natural_data'),
 '/home/featurize/work/normality_survey_20261128/full_mvtec_v1/weights/ViT-B-32.pt':str(a.clip_checkpoint.resolve()if a.clip_checkpoint else base/'weights/ViT-B-32.pt'),
 '/home/featurize/work/ttt_mechanism_20261203/robot_environment':str(a.robot_root.resolve()if a.robot_root else base/'robot_environment'),
 '/home/featurize/work/ttt_mechanism_20261203/server_0/results/C_development_v1/partition.json':str(base/'excluded_development/partition.json'),
 '/home/featurize/work/ttt_mechanism_20261203/server_1/results/A_main_v1':str(ROOT/'results/raw/archived/A_main_v1'),
 }
 for package in ['ch8_study','ttt_mechanism_study']:
  for src in (ROOT/'code'/package).glob('*'):
   if not src.is_file()or src.suffix not in['.py','.json']:continue
   target=code/package/src.name;target.parent.mkdir(parents=True,exist_ok=True)
   text=src.read_text(encoding='utf-8')
   for old,new in path_map.items():text=text.replace(old,new.replace('\\','/'))
   target.write_text(text,encoding='utf-8')
   edits.append({'file':str(target.relative_to(base)),'original_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'portable_sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
 (base/'path_adaptations.json').write_text(json.dumps({'path_replacements_only':path_map,'source_bindings':edits},indent=2),encoding='utf-8')
 env=dict(os.environ,CH8_BASE=str(base),PYTHONPATH=os.pathsep.join([str(code/'ch8_study'),str(code/'ttt_mechanism_study')]),USE_TF='0',USE_FLAX='0',PYTHONUNBUFFERED='1')
 (base/'logs').mkdir(exist_ok=True)
 for i,(study,script,extra)in enumerate(jobs):
  out=base/'results'/f'replay_{i:02d}_{study}';out.parent.mkdir(exist_ok=True)
  if out.exists():raise SystemExit('Refusing to overwrite '+str(out))
  command=[sys.executable,str(code/'ch8_study'/script),'--out',str(out),'--gpu',str(a.gpu),*extra]
  if a.pilot:command+=['--pilot']
  subprocess.run(command,env=env,cwd=code/'ch8_study',check=True)

if __name__=='__main__':main()
