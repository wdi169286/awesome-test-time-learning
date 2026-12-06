"""Persistent sequential GPU queues, with implementation pilots before each main run."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
from core import cli,config,run,save,BASE,ROOT,digest

def plan(lane):
    if lane=='language':return [('e2_language.py',['--model','Qwen/Qwen3-1.7B']),('e3_language.py',[]),('e2_language.py',['--model','Qwen/Qwen3-0.6B'])]
    if lane=='vision':return [('e2_vision.py',['--backbone',b,'--dataset',d]) for b in ['ViT-B/32','RN50'] for d in ['rendered','pets']]+[('e3.py',['--mechanism',m]) for m in ['tda','prototype','prompt']]
    if lane=='feedback':return [('e4.py',['--modality','text']),('e4.py',['--modality','vision'])]
    if lane=='feedback_vision':return [('e4.py',['--modality','vision'])]
    if lane=='streams':return [('e3.py',['--mechanism',m]) for m in ['tda','prototype','prompt']]
    if lane=='robot':return [('e4_robot.py',[])]
    raise ValueError(lane)

def main(a):
    with run(a.out,'pipeline_'+a.lane,False) as out:
        queue=[]
        for index,(script,extra) in enumerate(plan(a.lane)):
            if index<a.start_index or a.end_index is not None and index>=a.end_index:continue
            stages=['pilot','main']
            for stage in stages:
                job=f'{a.lane}_{index:02d}_{stage}_{a.version}'
                target=BASE/'results'/job;snapshot=BASE/'snapshots'/job
                if target.exists():raise RuntimeError('Refuse to overwrite '+str(target))
                shutil.copytree(ROOT,snapshot,ignore=shutil.ignore_patterns('__pycache__','server_reports'))
                env=dict(os.environ,PYTHONPATH=str(snapshot)+':'+str(BASE/'legacy_source'),PYTHONUNBUFFERED='1',USE_TF='0',USE_FLAX='0')
                args=[sys.executable,'-u',str(snapshot/script),'--out',str(target),'--gpu','0',*extra]
                if stage=='pilot':args+=['--pilot']
                if a.lane=='robot' and a.robot_resume_from:
                    args+=['--pilot-task','PickHighlight'] if stage=='pilot' else ['--resume-from',a.robot_resume_from]
                log=BASE/'logs'/(job+'.log')
                save(out/'progress.json',dict(state='starting',job=job,index=index,stage=stage,completed=queue))
                with log.open('xb') as f:
                    child=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=snapshot)
                save(BASE/'launches'/(job+'.json'),dict(job=job,pid=child.pid,arguments=args,pipeline=str(out),snapshot=str(snapshot),hashes={p.name:digest(p) for p in snapshot.glob('*.py')}))
                code=child.wait()
                status=json.loads((target/'status.json').read_text()) if (target/'status.json').exists() else {'state':'failed','error':'exit before status creation'}
                queue.append(dict(job=job,returncode=code,status=status))
                save(out/'progress.json',dict(state='finished_stage',completed=queue))
                if code or status['state']!='complete':
                    save(out/'failure.json',dict(job=job,returncode=code,status=status,log=str(log)))
                    raise RuntimeError('Stage failed; dependent main experiments were not launched: '+job)
        save(out/'queue.json',queue)

if __name__=='__main__':
    p=cli('Persistent experiment queue');p.add_argument('--lane',choices=['language','vision','feedback','feedback_vision','streams','robot'],required=True);p.add_argument('--version',default='v1');p.add_argument('--start-index',type=int,default=0);p.add_argument('--end-index',type=int);p.add_argument('--robot-resume-from');main(p.parse_args())
