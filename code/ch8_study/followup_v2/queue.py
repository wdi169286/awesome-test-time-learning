"""Persistent, serial-per-GPU, admission-gated execution of the entire core matrix."""
import argparse
import fcntl
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .runtime import ProtocolError, file_hash, fingerprint, protocol, read, write


def release_check(release):
    manifest=read(release/'release.json')
    for name,digest in manifest['files'].items():
        if file_hash(release/name)!=digest:raise ProtocolError('Immutable release changed: '+name)
    return manifest


def recover_owned_locks(root):
    for path in (root/'runs').glob('*/ACTIVE.lock'):
        owner=read(path)
        if owner['host']!=platform.node():raise ProtocolError('Lock belongs to another host')
        try:os.kill(owner['pid'],0)
        except ProcessLookupError:path.unlink()
        else:raise ProtocolError('Existing live owner; refusing duplicate training')


def execute_queue(base,modality,device,release):
    base=Path(base);release=Path(release)
    release_check(release)
    spec=read(base/'queue_spec.json')
    candidates=spec['candidates'][modality]
    for candidate in candidates:
        root=base/candidate['name']
        if file_hash(root/'protocol/followup_protocol.json')!=candidate['protocol_sha256']:
            raise ProtocolError('Candidate protocol changed after queue freeze')
    tests=read(base/'validation/unit_tests.json')
    if tests['status']!='passed' or tests['release_sha256']!=read(release/'release.json')['sha256']:
        raise ProtocolError('Exact immutable release has not passed its full invariant suite')
    directory=base/'queues'/modality;directory.mkdir(parents=True,exist_ok=True)
    status={'state':'running','modality':modality,'host':platform.node(),'pid':os.getpid(),
            'release':str(release),'spec_sha256':file_hash(base/'queue_spec.json'),
            'started':time.time(),'total_lineages':6,'total_transfer_fits':1344,'stages':[]}
    def update(**kwargs):
        status.update(kwargs);status['updated']=time.time();write(directory/'status.json',status)
    def stage(root,command,*extra):
        args=[sys.executable,'-m','followup_v2','--root',str(root),command,*extra]
        for attempt in range(3):
            if shutil.disk_usage(base).free<64*2**30:raise ProtocolError('Less than 64 GiB disk reserve; pause without deleting checkpoints')
            recover_owned_locks(root)
            log=directory/(str(time.time_ns())+'_'+command+'.log')
            event={'candidate':root.name,'command':command,'arguments':list(extra),'attempt':attempt+1,
                   'log':str(log),'started':time.time(),'state':'running'}
            status['stages'].append(event);update(current=event)
            env=dict(os.environ,PYTHONPATH=str(release),PYTHONUNBUFFERED='1',
                     HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
            with log.open('xb') as out:
                child=subprocess.Popen(args,cwd=release,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
                event['child_pid']=child.pid;update(current=event)
                while child.poll() is None:
                    time.sleep(15)
                    event['elapsed_seconds']=time.time()-event['started'];update(current=event)
            event.update(returncode=child.returncode,finished=time.time(),state='complete' if child.returncode==0 else 'failed')
            update(current=event)
            if child.returncode==0:return
            tail=log.read_text(errors='replace')[-16000:]
            transient=any(x in tail for x in ['CUDA out of memory','CUDA error: out of memory','ConnectionResetError','ConnectionError','TimeoutError','temporarily unavailable'])
            if not transient or attempt==2:raise ProtocolError('Stage failed; preserved log: '+str(log))
            time.sleep(30)
        raise AssertionError('Unreachable retry loop')
    try:
        selected=None
        for candidate in candidates:
            root=base/candidate['name'];update(candidate=root.name)
            stage(root,'audit-data','--modality',modality)
            smoke=root/'validation'/('smoke_'+modality+'.json')
            if not smoke.exists():stage(root,'smoke','--modality',modality,'--device',device)
            stage(root,'qualify','--modality',modality,'--device',device)
            result=read(root/'runs'/('qualification_'+modality)/'qualification.json')
            if result['status']=='passed':selected=root;break
        if selected is None:
            update(state='source_qualification_failed_all_declared_candidates',protected_predictions=0,finished=time.time());return
        update(selected_candidate=selected.name)
        components=selected/'runs'/('component_validation_'+modality)/'validation.json'
        component_status=components.parent/'status.json'
        if not components.exists() or not component_status.exists() or read(component_status)['state']!='complete':
            stage(selected,'validate-components','--modality',modality,'--device',device)
        stage(selected,'calibrate','--modality',modality,'--device',device)
        admission=read(selected/'runs'/('admission_'+modality)/'admission.json')
        if admission['status']!='passed':
            raise ProtocolError('Full source admission did not confirm qualification; no protected inference permitted')
        update(admission='passed',level=admission['level'],student_steps=protocol(selected)[0]['transfer']['steps'])
        cfg,_=protocol(selected)
        for seed in cfg['evolution_seeds']:
            for feedback in cfg['evolution']['feedback']:
                stage(selected,'e5a','--modality',modality,'--device',device,'--seed',str(seed),'--feedback',feedback)
        stage(selected,'audit')
        integrity=read(selected/'analysis/integrity_audit.json')
        if not integrity['formal_complete']:raise ProtocolError('Complete cohort audit did not pass')
        stage(selected,'analyze')
        update(state='complete',finished=time.time(),results=str(selected/'analysis'))
    except BaseException as error:
        update(state='failed',error_type=type(error).__name__,error=str(error),finished=time.time())
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--modality',choices=['language','vision'],required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--release',type=Path,required=True);a=p.parse_args()
    folder=a.base/'queues'/a.modality;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'WORKER.lock').open('a+') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ProtocolError('This modality queue already has a worker')
        execute_queue(a.base,a.modality,a.device,a.release)


if __name__=='__main__':main()
