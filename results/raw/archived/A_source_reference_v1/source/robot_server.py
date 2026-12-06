"""Read intervention in one released MME-VLA TTT checkpoint, with original writes.

Only the memory-token attention mask is blocked after the original encoder.
No semantic meaning is assigned to arbitrary latent edits. This measures access
benefit and repeatability, not fact-specific use or source-objective superiority.
"""
from pathlib import Path
import argparse,hashlib,json,os,time
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','0.45')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true')
import numpy as np
from common import save,sha,status

BASE=Path('/home/featurize/work/ttt_mechanism_20261203/robot_environment')

def parameter_hash(model):
    import jax
    from flax import nnx
    h=hashlib.sha256()
    state=nnx.state(model,nnx.Param)
    for array in jax.tree.leaves(state):
        x=np.asarray(jax.device_get(array))
        h.update(str(x.shape).encode());h.update(str(x.dtype).encode());h.update(x.tobytes())
    return h.hexdigest()

class ControlledPolicy:
    def __init__(self,policy,out):
        self.policy,self.out=policy,out;self.installed=False
        self.original_hash=parameter_hash(policy._model)
        self.count=0
        save(out/'parameter_binding.json',dict(sha256=self.original_hash,scope='All nnx.Param leaves after checkpoint restoration'))
    def install(self):
        import jax.numpy as jnp
        from flax import nnx
        from openpi.shared import nnx_utils
        model=self.policy._model;cls=type(model);original=cls.embed_memory
        model.mechanism_read_block=nnx.Variable(jnp.asarray(False))
        def controlled(instance,observation):
            tokens,mask,ar,na,stats=original(instance,observation)
            return tokens,mask & ~instance.mechanism_read_block.value,ar,na,stats
        cls.embed_memory=controlled
        self.policy._sample_actions=nnx_utils.module_jit(model.sample_actions)
        self.installed=True
    def reset(self):
        self.policy.reset()
        if self.installed:
            import jax.numpy as jnp
            self.policy._model.mechanism_read_block.value=jnp.asarray(False)
    def add_buffer(self,obs):self.policy.add_buffer(obs)
    def infer(self,obs):
        import jax.numpy as jnp
        if obs.get('_mechanism_finalize'):
            current=parameter_hash(self.policy._model);assert current==self.original_hash
            save(self.out/'final_parameter_check.json',dict(status='passed',before=self.original_hash,after=current,inferences=self.count))
            return {'parameters_unchanged':True,'inferences':self.count}
        mode=obs.pop('_mechanism_mode','full');assert mode in ['full','blocked','replica']
        preflight=obs.pop('_mechanism_preflight',False)
        if not self.installed:
            assert preflight,'An original-versus-controlled preflight must precede evaluation'
            rng=self.policy._rng
            reference=self.policy.infer(dict(obs))
            self.policy._rng=rng
            self.install()
            actual=self.policy.infer(dict(obs))
            np.testing.assert_allclose(actual['actions'],reference['actions'],atol=1e-4,rtol=1e-4)
            save(self.out/'read_control_preflight.json',dict(status='passed',original_full_action_max_difference=float(np.max(np.abs(actual['actions']-reference['actions']))),control='Original embed_memory outputs and writes preserved; final token mask AND NOT dynamic nontrainable Boolean',parameter_hash=self.original_hash))
            self.policy._rng=rng
        self.policy._model.mechanism_read_block.value=jnp.asarray(mode=='blocked')
        actual=self.policy.infer(obs)
        self.count+=1
        actual['mechanism_audit']={'mode':mode,'reads_blocked':mode=='blocked','writes_unchanged':True,'rng_reset_seed':self.policy._seed}
        status(self.out,'serving',inferences=self.count,mode=mode)
        return actual

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=18432);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);status(out,'loading_checkpoint')
    from mme_vla_suite.training import config
    from mme_vla_suite.policies.policy_config import create_trained_policy
    from mme_vla_suite.serving.websocket_policy_server import WebsocketPolicyServer
    checkpoint=BASE/'checkpoints/recurrent-ttt-context/79999'
    assert (checkpoint/'params').exists(),str(checkpoint)
    policy=create_trained_policy(config.get_config('mme_vla_suite'),checkpoint,seed=42)
    assert policy.config.representation_type=='recurrent' and policy.config.recurrent_memory.type=='ttt'
    wrapped=ControlledPolicy(policy,out)
    save(out/'source_binding.json',dict(checkpoint=str(checkpoint),server_code_sha256=sha(__file__),slow_parameters='released checkpoint, no optimizer or fine-tuning',history='Official history sampling and vision encoding, without frame or token reduction',read_modes=['full','blocked','replica'],port=a.port))
    status(out,'ready_for_preflight')
    WebsocketPolicyServer(wrapped,host='127.0.0.1',port=a.port,metadata={'mechanism_checkpoint':'recurrent-ttt-context','read_intervention':True}).serve_forever()

if __name__=='__main__':main()
