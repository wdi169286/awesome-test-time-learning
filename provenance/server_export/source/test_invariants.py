"""Scientific invariants: information access, paired units and actual updates."""
import math,unittest
import numpy as np
import torch
from torch import nn
from core import cli,run,save,crossed_interval
from e1 import episodes,banks,Learner
from e2_language import problem
from e4 import tasks,reward
from e4_robot import es_step,validate_cached,compatible_robot_protocol
from models import LowRank

class Invariants(unittest.TestCase):
    def test_legacy_resume_sigma_is_source_bound(self):
        known='20d5cd1c97c56e1ea37f56aa81f0832bddcdd63387cb244f4cfed0ce67fd6713'
        compatible_robot_protocol(dict(lr=.01),dict(lr=.01,sigma=.1),known)
        with self.assertRaises(ValueError):compatible_robot_protocol(dict(lr=.01),dict(lr=.02,sigma=.1),known)
        with self.assertRaises(ValueError):compatible_robot_protocol(dict(lr=.01),dict(lr=.01,sigma=.1),'unknown')
    def test_resume_preserves_actor_and_episode_not_reward(self):
        theta=np.zeros((2,7));record=dict(task='PickHighlight',unit=0,dataset='train',theta=theta.tolist(),stage='adapt',seed=6201,arm='es',iteration=0,success=False)
        self.assertIs(validate_cached(record,'PickHighlight',0,'train',theta,'adapt',6201,'es',0),record)
        with self.assertRaises(AssertionError):validate_cached(record,'PickHighlight',0,'train',theta+1,'adapt',6201,'es',0)
        with self.assertRaises(ValueError):validate_cached(record,'PickHighlight',0,'test',theta,'adapt',6201,'es',0)
    def test_prompt_arms_start_from_unadapted_context(self):
        from e3 import Memory
        model=nn.Module();model.prompt_learner=nn.Module()
        model.prompt_learner.ctx=nn.Parameter(torch.ones(4,8))
        canonical=model.prompt_learner.ctx.detach().clone()
        first=Memory('prompt','retain',None,{},None,model,canonical)
        with torch.no_grad():model.prompt_learner.ctx.add_(9)
        first.context[0]=model.prompt_learner.ctx.detach().clone()
        second=Memory('prompt','reset',None,{},None,model,canonical)
        torch.testing.assert_close(second.initial,canonical,atol=0,rtol=0)
        torch.testing.assert_close(model.prompt_learner.ctx,canonical,atol=0,rtol=0)
        self.assertEqual(second.context,{})
        self.assertFalse(torch.equal(first.context[0],second.initial))
        with self.assertRaises(ValueError):Memory('prompt','retain',None,{},None,model)
    def test_rule_and_instance_splits(self):
        held,source,composed=banks(8)
        self.assertFalse(set(held)&set(source));self.assertTrue(all(len(x)==3 for x in composed))
        for family in ['source','heldout','composition']:
            batch,metadata=episodes(10,20,family=family)
            for m in metadata:self.assertFalse(set(m['support'])&set(m['query']))
        _,metadata=episodes(10,5,family='recall')
        for m in metadata:self.assertTrue(set(m['query'])<=set(m['support']))
    def test_identifiability_without_query_leakage(self):
        for condition,rank in [('identifying',8),('ambiguous',7),('misleading',8)]:
            for index in range(10):
                bits,s,q,observed,y,m=problem(index,0,condition,True)
                self.assertEqual(m['rank'],rank);self.assertFalse(set(s)&set(q))
                if condition=='identifying':self.assertEqual(m['consistent_hypotheses'],1)
                if condition=='ambiguous':self.assertGreaterEqual(m['consistent_hypotheses'],2)
                if condition=='misleading':self.assertEqual(int((observed!=y[s]).sum()),3)
    def test_adapter_identity_and_real_gradient(self):
        base=nn.Linear(5,3);base.requires_grad_(False);x=torch.randn(8,5)
        wrapper=LowRank(base,2);torch.testing.assert_close(base(x),wrapper(x),atol=0,rtol=0)
        original=base.weight.detach().clone();loss=wrapper(x).square().sum();loss.backward()
        self.assertGreater(float(wrapper.b.grad.norm()),0)
        opt=torch.optim.SGD([wrapper.a,wrapper.b],lr=.01);opt.step()
        self.assertFalse(torch.equal(base(x),wrapper(x)));torch.testing.assert_close(base.weight,original,atol=0,rtol=0)
    def test_feedback_separation_and_es(self):
        actions=torch.tensor([[0,0,1,2],[3,3,2,1]])
        true=torch.tensor([1,0])
        self.assertFalse(torch.equal(reward(actions,true,'agreement',[1,2]),reward(actions,true,'verifier',[1,2])))
        theta=np.ones((2,7));basis=np.eye(14).reshape(14,2,7)
        noise=np.stack([basis,-basis],1).reshape(28,2,7);sigma=.1
        returns=-((theta+sigma*noise)**2).sum((1,2))
        updated,g=es_step(theta,noise,returns,.01,sigma)
        self.assertTrue((updated<theta).all());self.assertGreater(float(np.linalg.norm(g)),0)
    def test_static_cohorts(self):
        for vision in [False,True]:
            a=tasks(vision,'adapt',128);b=tasks(vision,'fresh',128);c=tasks(vision,'shift',128)
            self.assertFalse(set(x['key'] for x in a)&set(x['key'] for x in b+c))
            self.assertTrue(all(0<=x['target']<4 for x in a+b+c))
    def test_crossed_units(self):
        x=np.zeros((3,20));m=crossed_interval(x,draws=100)
        self.assertEqual(m['ci95'],[0.,0.]);self.assertEqual(m['seeds'],3);self.assertEqual(m['units'],20)
        with self.assertRaises(ValueError):crossed_interval(np.zeros((1,20)))
    def test_support_permutation(self):
        model=Learner();(xs,xq,ys,yq),_=episodes(1,4)
        with torch.no_grad():
            a=model(xs,ys,xq,True);b=model(xs.flip(1),ys.flip(1),xq,True)
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
    def test_last_position_projection_value_and_gradient(self):
        head=nn.Linear(5,11,bias=False,dtype=torch.float64).requires_grad_(False)
        hidden=torch.randn(2,7,5,dtype=torch.float64,requires_grad=True)
        reference=head(hidden)[:,-1].square().sum()
        g1=torch.autograd.grad(reference,hidden)[0]
        handle=head.register_forward_pre_hook(lambda module,args:(args[0][:,-1:,:],))
        try:actual=head(hidden)[:,-1].square().sum()
        finally:handle.remove()
        g2=torch.autograd.grad(actual,hidden)[0]
        # GEMM shapes may choose different accumulation orders; check the
        # mathematical equivalence in float64 and exact zero unused positions.
        torch.testing.assert_close(reference,actual,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(g1,g2,atol=1e-12,rtol=1e-12)
        self.assertEqual(int(torch.count_nonzero(g1[:,:-1])),0)
        self.assertEqual(int(torch.count_nonzero(g2[:,:-1])),0)

if __name__=='__main__':
    a=cli('Invariant tests').parse_args()
    with run(a.out,'invariants',True) as out:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Invariants))
        save(out/'checks.json',dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful()))
        if not result.wasSuccessful():raise RuntimeError('Scientific invariant tests failed')
