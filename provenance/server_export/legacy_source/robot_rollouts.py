"""Paired live RoboMME joint-action rollouts, with no oracle executor or subgoals."""
from pathlib import Path
import argparse,hashlib,json,random,sys,time
import numpy as np
from common import Records,save,status,sha

BASE=Path('/home/featurize/work/ttt_mechanism_20261203/robot_environment')
sys.path.insert(0,str(BASE/'benchmark/src'))
sys.path.insert(0,str(BASE/'policy/packages/openpi-client/src'))
TASKS=['VideoUnmaskSwap','PickHighlight']

def array(x):
    if hasattr(x,'detach'):return x.detach().cpu().numpy()
    return np.asarray(x)

def packed(obs):
    images=[array(x).astype(np.uint8) for x in obs['front_rgb_list']]
    wrist=[array(x).astype(np.uint8) for x in obs['wrist_rgb_list']]
    states=[np.concatenate([array(j),array(g)[:1]]).astype(np.float32) for j,g in zip(obs['joint_state_list'],obs['gripper_state_list'])]
    assert len(images)==len(wrist)==len(states)>0 and all(x.shape==(8,) for x in states)
    return images,wrist,states

def lifted_objects(environment,task):
    # These official predicates read poses/contact forces without advancing the
    # simulator. Privileged identities are used only for outcome measurement.
    from robomme.robomme_env.utils.subgoal_evaluate_func import is_obj_pickup,is_bin_pickup
    env=environment.unwrapped
    candidates=env.spawned_bins if task=='VideoUnmaskSwap' else env.all_cubes
    targets=[env.selected_bins[0]] if task=='VideoUnmaskSwap' else env.target_cubes
    predicate=is_bin_pickup if task=='VideoUnmaskSwap' else is_obj_pickup
    before=[array(x.pose.p).copy() for x in candidates]
    picked=[str(x.name) for x in candidates if bool(array(predicate(env,x)).reshape(-1)[0])]
    for x,original in zip(candidates,before):np.testing.assert_array_equal(array(x.pose.p),original)
    return picked,[str(x.name) for x in targets],int(getattr(env,'current_task_index',-1))

def run_episode(task,identity,mode,dataset,client,out,actions,first=False):
    import torch
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    seed=1729+identity;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    builder=BenchmarkEnvBuilder(env_id=task,dataset=dataset,action_space='joint_angle',gui_render=False,max_steps=1300)
    environment=builder.make_env_for_episode(identity)
    began=time.monotonic();steps=0;calls=0;peak_frames=0
    reset=client.reset();assert reset['reset_finished']
    try:
        obs,info=environment.reset();images,wrist,states=packed(obs)
        goal=info['task_goal'][0] if isinstance(info['task_goal'],list) else info['task_goal']
        initial_states=np.stack(states)
        ih=hashlib.sha256()
        for image in images:ih.update(image.tobytes())
        initial_hash=ih.hexdigest();exec_start=len(images)-1
        current=(images[-1],wrist[-1],states[-1]);first_manipulation=None;maximum_stage=-1
        # Only action predictions, not target annotations or privileged simulator
        # states, are sent to the policy. Official success remains an outcome.
        while steps<1300:
            peak_frames=max(peak_frames,len(images))
            response=client.add_buffer(dict(images=np.stack(images)[:,None],state=np.stack(states),exec_start_idx=exec_start,add_buffer=True))
            assert response['add_buffer_finished']
            image,wrist_image,state=current
            prediction=client.infer({'observation/image':image,'observation/wrist_image':wrist_image,'observation/state':state,'prompt':goal,'_mechanism_mode':mode,'_mechanism_preflight':first and calls==0})
            plan=np.asarray(prediction['actions']);assert plan.ndim==2 and plan.shape[1]==8 and np.isfinite(plan).all()
            audit=prediction['mechanism_audit'];assert audit['reads_blocked']==(mode=='blocked') and audit['writes_unchanged']
            actions.add(task=task,episode=identity,dataset=dataset,execution_step=steps,policy_call=calls,state=state.tolist(),action_chunk=plan.tolist(),action_sha256=hashlib.sha256(plan.tobytes()).hexdigest(),history_frames=len(images),exec_start_idx=exec_start,infer_time_ms=float(prediction.get('infer_time_ms',0)),**audit)
            calls+=1;images=[];wrist=[];states=[];exec_start=0
            done=False
            for action in plan[:16]:
                obs,_,terminated,truncated,info=environment.step(action)
                new_images,new_wrist,new_states=packed(obs)
                images+=new_images;wrist+=new_wrist;states+=new_states
                current=(images[-1],wrist[-1],states[-1]);steps+=1
                picked,targets,stage=lifted_objects(environment,task);maximum_stage=max(maximum_stage,stage)
                if picked and first_manipulation is None:
                    first_manipulation=dict(step=steps,objects=picked,targets=targets,unambiguous=len(picked)==1,target_correct=(picked[0] in targets) if len(picked)==1 else None,task_stage=stage)
                done=bool(array(terminated).reshape(-1)[0]) or bool(array(truncated).reshape(-1)[0]) or steps>=1300
                if done:break
            if done:break
        success=bool(array(info.get('success',False)).reshape(-1)[0])
        outcome=info.get('status','success' if success else 'timeout')
        if isinstance(outcome,list):outcome=outcome[-1]
        result=dict(task=task,episode=identity,dataset=dataset,mode=mode,success=success,outcome=str(outcome),execution_steps=steps,policy_calls=calls,seconds=time.monotonic()-began,initial_rgb_sha256=initial_hash,initial_state_sha256=hashlib.sha256(initial_states.tobytes()).hexdigest(),initial_frame_count=len(initial_states),peak_transmitted_history_frames=peak_frames,policy_seed=42,task_goal=str(goal),first_manipulation=first_manipulation,maximum_task_stage=maximum_stage)
        np.savez_compressed(out/f'{task}_{identity}_{mode}_initial.npz',states=initial_states)
        return result
    finally:environment.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=18432);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    records=Records(out/'episodes.jsonl');actions=Records(out/'actions.jsonl.gz')
    status(out,'connecting_policy_server',port=a.port,development=a.pilot)
    client=MMEVLAWebsocketClientPolicy(host='127.0.0.1',port=a.port)
    dataset='val' if a.pilot else 'test';began=time.monotonic();groups=0
    for task in TASKS:
        for identity in ([0] if a.pilot else range(50)):
            modes=['full','blocked']+(['replica'] if a.pilot or identity<10 else [])
            if not a.pilot:modes=np.random.default_rng(261203+identity).permutation(modes).tolist()
            completed=[]
            for mode in modes:
                status(out,'running',task=task,episode=identity,mode=mode,completed=records.count)
                result=run_episode(task,identity,mode,dataset,client,out,actions,first=a.pilot and records.count==0)
                result['development']=a.pilot;records.add(**result);completed.append(result)
                records.file.flush()
            initial=[np.load(out/f'{task}_{identity}_{m}_initial.npz')['states'] for m in modes]
            for x in initial[1:]:np.testing.assert_allclose(x,initial[0],atol=1e-6,rtol=1e-6)
            groups+=1;save(out/'pairing_check.json',dict(groups=groups,initial_states_matched=True,tolerance=1e-6,RGB_hashes_retained=True))
    if not a.pilot:
        check=client.infer({'_mechanism_finalize':True});assert check['parameters_unchanged'];save(out/'frozen_parameter_check.json',check)
    records.close();actions.close()
    save(out/'source_binding.json',dict(code_sha256=sha(__file__),tasks=TASKS,checkpoint='Yinpei/mme_vla_suite recurrent-ttt-context 79999',action_space='joint_angle',control='pd_joint_pos',sampling='released checkpoint with policy RNG seed42 reset per episode',execution_horizon=16,max_execution_steps=1300,no_oracle_executor=True,no_oracle_subgoal=True))
    status(out,'complete',episodes=records.count,groups=groups,seconds=time.monotonic()-began,development=a.pilot)

if __name__=='__main__':main()
