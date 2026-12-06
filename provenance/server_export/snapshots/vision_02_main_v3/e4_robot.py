"""Real closed-loop feedback optimization of a bounded residual VLA policy.

Official RoboMME simulator, checkpoint, observations and joint action executor.
ES follows the antithetic Gaussian estimator (Salimans et al., 2017); its small
residual actor and budgets are a new controlled study, not TT-VLA reproduction.
"""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
from core import cli,config,run,Writer,save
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

def main(a):
    cfg=config()['E4']['robot']
    sys.path.insert(0,str(ROBOT_BASE/'policy/packages/openpi-client/src'))
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    with run(a.out,'E4_robot',a.pilot) as out:
        client=MMEVLAWebsocketClientPolicy(host='127.0.0.1',port=a.port)
        records=Writer(out/'records.jsonl');actions=Writer(out/'actions.jsonl.gz');logs=Writer(out/'updates.jsonl')
        initial_hashes={}
        def rollout(task,identity,dataset,theta,stage,s,arm,iteration):
            folder=out/f'{task}_{s}_{arm}_{stage}_{iteration}_{identity}';folder.mkdir()
            proxy=ResidualClient(client,theta,cfg['residual_scale'])
            result=run_episode(task,identity,'full',dataset,proxy,folder,actions,first=True)
            key=(task,dataset,identity)
            pair=(result['initial_rgb_sha256'],result['initial_state_sha256'])
            if key in initial_hashes:assert pair==initial_hashes[key], 'Initial histories do not match across policy conditions'
            initial_hashes[key]=pair
            result.update(block='E4_robot',unit=identity,seed=s,arm=arm,stage=stage,iteration=iteration,theta=theta.tolist())
            records.add(**result);records.f.flush();return float(result['success'])
        for task in (cfg['tasks'][:1] if a.pilot else cfg['tasks']):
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
        records.close();actions.close();logs.close()
        final=client.infer({'_mechanism_finalize':True});assert final['parameters_unchanged']
        save(out/'scope.json',dict(actual_updated_parameters='14 parameters in a bounded action residual actor',frozen='all released VLA checkpoint parameters',feedback='official completion reward, no privileged target identity in policy observations',train_test_split='official train versus test episodes; engineering pilot uses val only',no_claim='Not full-backbone TT-VLA, not a reproduction of its reported reward or optimization settings',formal_rollouts=1668,es_reference='Salimans et al. 2017, antithetic Gaussian estimator; study-specific actor and budgets'))

if __name__=='__main__':
    p=cli('E4 robot');p.add_argument('--port',type=int,default=18444);main(p.parse_args())
