"""Collect complete main cohorts while the explicitly launched queues run."""
from pathlib import Path
import fcntl,json,subprocess,sys,time
from core import cli,run,save,BASE,ROOT

def main(a):
    with run(a.out,'collector',False) as out:
        previous=None
        for iteration in range(17280):
            states={str(p.parent.name):p.read_text() for p in (BASE/'results').glob('*/status.json') if p.parent!=out}
            signature=json.dumps(states,sort_keys=True)
            if signature!=previous:
                with (BASE/'analysis.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    for name,raw in states.items():
                        state=json.loads(raw);source=BASE/'results'/name
                        if state.get('block')!='E3' or state['state']!='complete' or state.get('pilot') or name.endswith('_read_control'):continue
                        mechanism=next(__import__('core').rows(source/'records.jsonl.gz'))['mechanism']
                        if mechanism not in ['tda','prototype']:continue
                        destination=BASE/'results'/(name+'_read_control')
                        if not destination.exists():
                            command=[sys.executable,str(ROOT/'e3_read_control.py'),'--source-run',str(source),'--out',str(destination),'--gpu',str(a.gpu)]
                            with (BASE/'logs'/(name+'_read_control.log')).open('xb') as log:
                                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
                            if result.returncode:raise RuntimeError('Fixed-pool read control failed: '+name)
                    command=[sys.executable,str(ROOT/'analyze.py'),'--results',str(BASE/'results'),'--out',str(BASE/'analysis')]
                    result=subprocess.run(command,capture_output=True,text=True)
                    save(out/'last_analysis.json',dict(returncode=result.returncode,output=result.stdout[-4000:],error=result.stderr[-4000:],time=time.time()))
                    if result.returncode:raise RuntimeError('Completed-result analysis failed: '+result.stderr[-2000:])
                previous=signature
            queues=[json.loads(v) for k,v in states.items() if k.startswith('queue_')]
            if queues and all(x['state'] in ['complete','failed','superseded'] for x in queues):break
            time.sleep(15)
        save(out/'collected.json',dict(iterations=iteration+1,analysis=str(BASE/'analysis')))

if __name__=='__main__':main(cli('Experiment result collector').parse_args())
