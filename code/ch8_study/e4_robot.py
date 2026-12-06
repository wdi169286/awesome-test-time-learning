"""Real closed-loop feedback optimization of a bounded residual VLA policy.

Official RoboMME simulator, checkpoint, observations and joint action executor.
ES follows the antithetic Gaussian estimator (Salimans et al., 2017); its small
residual actor and budgets are a new controlled study, not TT-VLA reproduction.
"""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
import numpy as np
from core import cli,config,run,Writer,save,ROOT,digest,rows
from robot_rollouts import run_episode,BASE as ROBOT_BASE

class ResidualClient:
    def __init__(self,client,theta,scale):self.client,self.theta,self.scale=client,theta,scale
    def reset(self):return self.client.reset()
    def add_buffer(self,obs):return self.client.add_buffer(obs)
    def infer(self,obs):
        response=self.client.infer(obs);plan=np.asarray(response['actions']).copy()
        basehash=hashlib.sha256(plan.tobytes()).hexdigest()
        state=np.asarray(obs['observation/state'])[:7]
        delta=self.scale*np.tanh(self.theta[0]+self.theta[1]*(plan[:,:7]-state))
        plan[:,:7]+=delta
        assert np.max(np.abs(delta))<=self.scale+1e-7
        response['actions']=plan
        response['mechanism_audit'].update(base_action_sha256=basehash,residual_theta_sha256=hashlib.sha256(self.theta.tobytes()).hexdigest(),residual_max=float(np.abs(delta).max()))
        return response

def es_step(theta,noise,returns,lr,sigma):
    """Antithetic score-function estimator, with no query/test reward access."""
    differences=returns[0::2]-returns[1::2]
    gradient=(differences[:,None,None]*noise[0::2]).mean(0)/(2*sigma)
    return np.clip(theta+lr*gradient,-2.,2.),gradient

def rollout_key(task,seed,stage,arm,iteration,identity):return (task,seed,stage,arm,iteration,identity)

def validate_cached(record,task,identity,dataset,theta,stage,seed,arm,iteration):
    expected=dict(task=task,unit=identity,dataset=dataset,stage=stage,seed=seed,arm=arm,iteration=iteration)
    if any(record.get(k)!=v for k,v in expected.items()):raise ValueError('Cached rollout identity or condition differs')
    np.testing.assert_array_equal(np.asarray(record['theta']),theta)
    return record

def compatible_robot_protocol(previous,current,source_sha256):
    previous=dict(previous)
    # The first immutable implementation hard-coded sigma=.1; later metadata
    # made that existing value explicit. Accept only that audited source version.
    if 'sigma' not in previous and source_sha256=='20d5cd1c97c56e1ea37f56aa81f0832bddcdd63387cb244f4cfed0ce67fd6713':previous['sigma']=.1
    if previous!=current:raise ValueError('Resume protocol differs from the original executed algorithm')

def main(a):
    cfg=config()['E4']['robot']
    sys.path.insert(0,str(ROBOT_BASE/'policy/packages/openpi-client/src'))
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    with run(a.out,'E4_robot',a.pilot) as out:
        client=MMEVLAWebsocketClientPolicy(host='127.0.0.1',port=a.port)
        records=Writer(out/'records.jsonl');actions=Writer(out/'actions.jsonl.gz');logs=Writer(out/'updates.jsonl')
        cached={};reused=set();resume=None
        if a.resume_from:
            if a.pilot:raise ValueError('Engineering pilots cannot reuse formal rollouts')
            parent=Path(a.resume_from);binding=json.loads((parent/'binding.json').read_text());state=json.loads((parent/'status.json').read_text())
            assert state['block']=='E4_robot' and state['state']=='failed' and not state['pilot']
            parent_source=parent.parent.parent/'snapshots'/parent.name/'e4_robot.py'
            parent_sha=digest(parent_source);assert parent_sha==binding['source_hashes']['e4_robot.py']
            compatible_robot_protocol(binding['protocol']['E4']['robot'],cfg,parent_sha)
            assert binding['protocol']['seeds']==config()['seeds']
            for r in rows(parent/'records.jsonl'):
                key=rollout_key(r['task'],r['seed'],r['stage'],r['arm'],r['iteration'],r['unit'])
                if key in cached:raise ValueError('Duplicate cached rollout')
                cached[key]=r
            resume=dict(parent=str(parent),completed_rollouts=len(cached),records_sha256=digest(parent/'records.jsonl'),binding_sha256=digest(parent/'binding.json'),parent_source_sha256=parent_sha,legacy_metadata_normalization='Original audited source hard-coded sigma=.1; current protocol records the identical value explicitly',inherited_actions=str(parent/'actions.jsonl.gz'),inherited_actions_sha256=digest(parent/'actions.jsonl.gz'),reason='Resume identical actors and episode identities after simulator GIL exception; no reward-based exclusion')
            save(out/'resume_provenance.json',resume)
        initial_hashes={}
        def rollout(task,identity,dataset,theta,stage,s,arm,iteration):
            cache_key=rollout_key(task,s,stage,arm,iteration,identity)
            if cache_key in cached:
                result=dict(validate_cached(cached[cache_key],task,identity,dataset,theta,stage,s,arm,iteration))
                result['reused_from']=resume['parent'];reused.add(cache_key)
            else:
                # Each official simulator episode gets a fresh interpreter, so
                # C++ planning objects cannot accumulate across hundreds of resets.
                folder=out/f'{task}_{s}_{arm}_{stage}_{iteration}_{identity}';folder.mkdir()
                request=folder/'request.json';save(request,dict(task=task,identity=identity,dataset=dataset,theta=theta.tolist(),scale=cfg['residual_scale']))
                result=None
                for attempt in range(3):
                    destination=folder/f'attempt_{attempt}';log=folder/f'attempt_{attempt}.log'
                    with log.open('x') as f:
                        child=subprocess.run([sys.executable,'-u',str(ROOT/'e4_robot_worker.py'),'--request',str(request),'--out',str(destination),'--port',str(a.port)],stdout=f,stderr=subprocess.STDOUT,timeout=1200)
                    if child.returncode==0:
                        result=json.loads((destination/'result.json').read_text())
                        for action in rows(destination/'actions.jsonl.gz'):
                            actions.add(trial_seed=s,trial_arm=arm,trial_stage=stage,trial_iteration=iteration,**action)
                        result['worker_directory']=str(destination);result['worker_attempts']=attempt+1
                        break
                    error=log.read_text(errors='replace')
                    if not ('pybind11::handle::' in error and 'PyGILState_Check' in error):
                        raise RuntimeError('Rollout worker failed; see '+str(log))
                    save(folder/f'failed_attempt_{attempt}.json',dict(returncode=child.returncode,reason='Simulator pybind11 GIL exception; retry identical episode and actor in a fresh process',log=str(log)))
                if result is None:raise RuntimeError('Repeated simulator GIL failure: '+str(folder))
            key=(task,dataset,identity)
            pair=(result['initial_rgb_sha256'],result['initial_state_sha256'])
            if key in initial_hashes:assert pair==initial_hashes[key], 'Initial histories do not match across policy conditions'
            initial_hashes[key]=pair
            result.update(block='E4_robot',unit=identity,seed=s,arm=arm,stage=stage,iteration=iteration,theta=theta.tolist())
            records.add(**result);records.f.flush();return float(result['success'])
        tasks=([a.pilot_task or cfg['tasks'][0]] if a.pilot else cfg['tasks'])
        for task in tasks:
            for s in ([6101] if a.pilot else config()['seeds']):
                rng=np.random.default_rng(s);theta=np.zeros((2,7));search_best=np.zeros((2,7));search_return=-1.
                # Development runs use val and are excluded from all formal rows.
                train_dataset='val' if a.pilot else cfg['train_dataset']
                for generation in range(1 if a.pilot else cfg['generations']):
                    pop=2 if a.pilot else cfg['population'];epsilon=rng.normal(size=(pop//2,2,7))
                    noise=np.stack([epsilon,-epsilon],axis=1).reshape(pop,2,7)
                    ids=[0] if a.pilot else cfg['train_identities'][2*generation:2*generation+2]
                    candidates=theta[None]+.1*noise;returns=[]
                    for i,candidate in enumerate(candidates):
                        returns.append(np.mean([rollout(task,j,train_dataset,candidate,'adapt',s,'es',generation*pop+i) for j in ids]))
                    new_theta,grad=es_step(theta,noise,np.asarray(returns),cfg['learning_rate'],.1)
                    logs.add(task=task,seed=s,generation=generation,arm='es',theta_before=theta.tolist(),theta_after=new_theta.tolist(),epsilon=noise.tolist(),returns=returns,gradient=grad.tolist(),train_ids=ids,dataset=train_dataset)
                    theta=new_theta
                    # Independent frozen-centered search with the same candidate
                    # count, initial states, simulator reward and action capacity.
                    candidates=.1*noise;search_returns=[]
                    for i,candidate in enumerate(candidates):
                        value=np.mean([rollout(task,j,train_dataset,candidate,'adapt',s,'search',generation*pop+i) for j in ids]);search_returns.append(float(value))
                        if value>search_return:search_return=value;search_best=candidate.copy()
                    logs.add(task=task,seed=s,generation=generation,arm='search',returns=search_returns,train_ids=ids,dataset=train_dataset)
                for arm,parameters in [('base',np.zeros((2,7))),('search',search_best),('es',theta)]:
                    for identity in range(1 if a.pilot else cfg['test_identities']):
                        rollout(task,identity,'val' if a.pilot else 'test',parameters,'heldout',s,arm,0)
                save(out/f'actor_{task}_{s}.json',dict(es=theta.tolist(),search=search_best.tolist(),base_parameters_unchanged=True))
                print(task,s,'complete',flush=True)
        assert len(reused)==len(cached),'Some cached rollouts were not reconciled with the exact protocol'
        assert records.count==(7 if a.pilot else 1668),'Incomplete rollout cohort'
        records.close();actions.close();logs.close()
        final=client.infer({'_mechanism_finalize':True});assert final['parameters_unchanged']
        save(out/'scope.json',dict(actual_updated_parameters='14 parameters in a bounded action residual actor',frozen='all released VLA checkpoint parameters',feedback='official completion reward, no privileged target identity in policy observations',train_test_split='official train versus test episodes; engineering pilot uses val only',no_claim='Not full-backbone TT-VLA, not a reproduction of its reported reward or optimization settings',formal_rollouts=1668,reused_rollouts=len(reused),execution='Fresh simulator subprocess per new episode; at most three identical-episode attempts for pybind11 GIL exceptions only',resume=resume,es_reference='Salimans et al. 2017, antithetic Gaussian estimator; study-specific actor and budgets'))

if __name__=='__main__':
    p=cli('E4 robot');p.add_argument('--port',type=int,default=18444);p.add_argument('--resume-from');p.add_argument('--pilot-task',choices=['VideoUnmaskSwap','PickHighlight']);main(p.parse_args())
