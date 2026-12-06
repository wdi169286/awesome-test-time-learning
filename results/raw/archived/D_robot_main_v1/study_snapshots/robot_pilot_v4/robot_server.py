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
        self.mode='full'
        self.original_hash=parameter_hash(policy._model)
        self.count=0
        save(out/'parameter_binding.json',dict(sha256=self.original_hash,scope='All nnx.Param leaves after checkpoint restoration'))
    def install(self):
        import ast,copy,inspect,sys,textwrap
        import jax
        import jax.numpy as jnp
        from flax import nnx
        model=self.policy._model;cls=type(model)
        assert model.integration_type=='context'
        model.mechanism_read_block=nnx.Variable(jnp.asarray(False))
        def mask_reads(instance,mask):
            memory_columns=jnp.arange(mask.shape[-1])<int(instance.history_config.budget)
            return mask & ~(instance.mechanism_read_block.value & memory_columns)
        cls.mechanism_mask_reads=mask_reads
        original_tree=ast.parse(textwrap.dedent(inspect.getsource(cls.sample_actions)))
        class InsertReadMask(ast.NodeTransformer):
            def __init__(self):self.insertions=0
            def visit_Assign(self,node):
                self.generic_visit(node)
                if any(isinstance(t,ast.Name) and t.id=='prefix_attn_mask' for t in node.targets):
                    self.insertions+=1
                    extra=ast.parse('prefix_attn_mask = self.mechanism_mask_reads(prefix_attn_mask)').body[0]
                    extra._mechanism_inserted=True
                    return [node,extra]
                return node
        transformed=copy.deepcopy(original_tree);transformer=InsertReadMask();transformed=transformer.visit(transformed)
        assert 4<=transformer.insertions<=8
        class RemoveInserted(ast.NodeTransformer):
            def visit_Assign(self,node):return None if getattr(node,'_mechanism_inserted',False) else self.generic_visit(node)
        recovered=RemoveInserted().visit(copy.deepcopy(transformed))
        assert ast.dump(recovered,include_attributes=False)==ast.dump(original_tree,include_attributes=False)
        namespace=dict(vars(sys.modules[cls.__module__]))
        exec(compile(ast.fix_missing_locations(transformed),'<position_preserving_memory_read_control>','exec'),namespace)
        cls.sample_actions=namespace['sample_actions']
        self.mask_insertions=transformer.insertions
        self.original_sampler_ast_sha256=hashlib.sha256(ast.dump(original_tree,include_attributes=False).encode()).hexdigest()
        def dynamic_control_jit(method):
            # The official module_jit freezes its complete state. The read flag
            # must therefore be a separate JIT input, not a later state mutation.
            graphdef,state=nnx.split(method.__self__)
            def call(frozen_state,blocked,*args,**kwargs):
                module=nnx.merge(graphdef,frozen_state)
                module.mechanism_read_block.value=blocked
                return method.__func__(module,*args,**kwargs)
            compiled=jax.jit(call)
            return lambda blocked,*args,**kwargs:compiled(state,blocked,*args,**kwargs)
        self.controlled_sample=dynamic_control_jit(model.sample_actions)
        self.controlled_embed=dynamic_control_jit(model.embed_memory)
        self.controlled_mask=dynamic_control_jit(model.mechanism_mask_reads)
        self.controlled_prefix=dynamic_control_jit(model.embed_prefix)
        self.policy._sample_actions=lambda *args,**kwargs:self.controlled_sample(jnp.asarray(self.mode=='blocked'),*args,**kwargs)
        self.installed=True
    def reset(self):
        self.policy.reset()
        self.mode='full'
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
            from mme_vla_suite.models.integration.history_observation import HistAugObservation
            import jax
            inputs=self.policy._prepare_history(dict(obs))
            inputs=self.policy._input_transform(inputs)
            observation=HistAugObservation.from_dict(jax.tree.map(lambda x:jnp.asarray(x)[np.newaxis,...],inputs))
            full_memory=self.controlled_embed(jnp.asarray(False),observation)
            blocked_memory=self.controlled_embed(jnp.asarray(True),observation)
            full_tokens,full_mask=map(np.asarray,full_memory[:2])
            blocked_tokens,blocked_mask=map(np.asarray,blocked_memory[:2])
            assert np.count_nonzero(full_mask)>0 and np.array_equal(full_mask,blocked_mask)
            assert full_tokens.tobytes()==blocked_tokens.tobytes(),'Read control changed memory contents'
            assert np.isfinite(full_tokens.astype(np.float32)).all()
            from mme_vla_suite.models.integration.history_pi0 import make_attn_mask
            prefix=self.controlled_prefix(jnp.asarray(False),observation)
            prefix_tokens,prefix_mask,ar,na,_=prefix
            attention=make_attn_mask(prefix_mask,ar,na)
            suffix_attention=jnp.broadcast_to(prefix_mask[:,None,:],(1,self.policy._model.action_horizon,prefix_mask.shape[1]))
            budget=int(self.policy._model.history_config.budget)
            delivery=[]
            for label,mask in [('prefix',attention),('action_to_prefix',suffix_attention)]:
                unchanged=np.asarray(self.controlled_mask(jnp.asarray(False),mask))
                stopped=np.asarray(self.controlled_mask(jnp.asarray(True),mask))
                np.testing.assert_array_equal(unchanged,np.asarray(mask))
                assert not stopped[...,:budget].any()
                np.testing.assert_array_equal(stopped[...,budget:],unchanged[...,budget:])
                assert unchanged[...,:budget].any()
                delivery.append(dict(interface=label,original_memory_read_edges=int(unchanged[...,:budget].sum()),blocked_memory_read_edges=int(stopped[...,:budget].sum())))
            actual=self.policy.infer(dict(obs))
            np.testing.assert_allclose(actual['actions'],reference['actions'],atol=1e-4,rtol=1e-4)
            save(self.out/'read_control_preflight.json',dict(status='passed',original_full_action_max_difference=float(np.max(np.abs(actual['actions']-reference['actions']))),control='Explicit dynamic JIT input blocks attention to memory keys, preserving input masks, position indices, nonmemory attention and original writes',delivery=delivery,original_sampler_ast_sha256=self.original_sampler_ast_sha256,inserted_mask_operations=self.mask_insertions,removing_insertions_recovers_original_AST=True,positions_preserved=True,memory_tokens_bitwise_unchanged=True,input_masks_bitwise_unchanged=True,parameter_hash=self.original_hash))
            self.policy._rng=rng
        self.mode=mode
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
    import asyncio
    import websockets.asyncio.server as websocket_server
    checkpoint=BASE/'checkpoints/recurrent-ttt-context/79999'
    assert (checkpoint/'params').exists(),str(checkpoint)
    policy=create_trained_policy(config.get_config('mme_vla_suite'),checkpoint,seed=42)
    assert policy.config.representation_type=='recurrent' and policy.config.recurrent_memory.type=='ttt'
    wrapped=ControlledPolicy(policy,out)
    save(out/'source_binding.json',dict(checkpoint=str(checkpoint),server_code_sha256=sha(__file__),slow_parameters='released checkpoint, no optimizer or fine-tuning',history='Official history sampling and vision encoding, without frame or token reduction',read_modes=['full','blocked','replica'],port=a.port))
    status(out,'ready_for_preflight')
    class LocalPolicyServer(WebsocketPolicyServer):
        async def run(self):
            # A first JAX compilation can block the event loop beyond the
            # library's default 20-second ping window. Local transport requires
            # no keepalive watchdog; the experiment monitor checks progress.
            async with websocket_server.serve(self._handler,self._host,self._port,compression=None,max_size=None,ping_interval=None,ping_timeout=None):
                await asyncio.Future()
    LocalPolicyServer(wrapped,host='127.0.0.1',port=a.port,metadata={'mechanism_checkpoint':'recurrent-ttt-context','read_intervention':True}).serve_forever()

if __name__=='__main__':main()
