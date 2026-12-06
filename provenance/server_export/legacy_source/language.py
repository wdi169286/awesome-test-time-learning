"""Fresh support-defined Boolean relations, official contextual construction, Qwen3.

This is a mechanism transfer, not a reproduction of Fewshot-TTT benchmark scores.
The correct demonstrations remain in the prediction prompt in every condition.
"""
from pathlib import Path
import argparse,ast,json,math,random,re,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import Records,save,seed,sha,status
from native import gf2_rank

OLD=Path('/home/featurize/work/ttt_survey_20261128')

def functions(path,names,namespace):
    tree=ast.parse(path.read_text())
    nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    assert {x.name for x in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

def official_path():
    path=OLD/'extensions_20261129_v3/official_sources/Fewshot-TTT/src/methods/ttt.py'
    assert path.exists(),'Pinned Fewshot-TTT source not present'
    return path

def mask(tokenizer,text):
    e=tokenizer(text,return_offsets_mapping=True,add_special_tokens=True)
    spans=[m.span(1) for m in re.finditer(r'\nA: ([^\n]+)\n\n',text)]
    labels=[token if any(b>l and a<r and b>a for l,r in spans) else -100 for token,(a,b) in zip(e['input_ids'],e['offset_mapping'])]
    assert spans and all(any(y!=-100 and b>l and a<r for y,(a,b) in zip(labels,e['offset_mapping'])) for l,r in spans)
    return e['input_ids'],labels,len(spans)

def tasks(development=False):
    from itertools import combinations
    masks=[sum(1<<i for i in pair) for pair in combinations(range(7),2)]
    triples=[sum(1<<i for i in t) for t in combinations(range(7),3)]
    # Development masks are excluded as exact functions, including polarity.
    development_masks={masks[0],triples[0]}
    bank=[('pair',m) for m in masks[1:21]]+[('composition',m) for m in triples[1:21]]
    if development: bank=[('pair',masks[0]),('composition',triples[0])]
    assert development or not {m for _,m in bank}&development_masks
    return bank

def episode(task_id,rule,draw,development=False):
    rng=np.random.default_rng((51000 if development else 97100)+task_id*100+draw)
    bits=((np.arange(128)[:,None]>>np.arange(7))&1).astype(int)
    polarity=int(rng.integers(2));labels=((bits@np.array([(rule>>i)&1 for i in range(7)]))%2)^polarity
    while True:
        order=rng.permutation(128); support=order[:10];query=order[10:26]
        if gf2_rank(np.column_stack([bits[support],np.ones(10)]))==8 and 3<=labels[support].sum()<=7:break
    # A nontrivial permutation preserves label counts while damaging correspondence.
    permutation=np.arange(10)
    for _ in range(1000):
        permutation=rng.permutation(10)
        if np.mean(labels[support][permutation]!=labels[support])>=.4:break
    assert np.mean(labels[support][permutation]!=labels[support])>=.4
    return bits,support,query,labels,permutation,polarity

def final_episode(task_id,rule,draw):
    # Exclude every input reserved by the superseded, unstated-family protocol,
    # and keep the two replacement draws disjoint from each other as well.
    excluded=set()
    for old_draw in [0,1]:
        _,s,q,*_=episode(task_id,rule,old_draw,False)
        excluded.update(s);excluded.update(q)
    if draw==1:
        _,s,q,*_=final_episode(task_id,rule,0)
        excluded.update(s);excluded.update(q)
    rng=np.random.default_rng(97300+task_id*100+draw)
    bits=((np.arange(128)[:,None]>>np.arange(7))&1).astype(int)
    polarity=int(rng.integers(2));labels=((bits@np.array([(rule>>i)&1 for i in range(7)]))%2)^polarity
    candidates=np.array(sorted(set(range(128))-excluded))
    assert len(candidates)>=26
    while True:
        order=rng.permutation(candidates);s,q=order[:10],order[10:26]
        if gf2_rank(np.column_stack([bits[s],np.ones(10)]))==8 and 3<=labels[s].sum()<=7:break
    for _ in range(1000):
        permutation=rng.permutation(10)
        if np.mean(labels[s][permutation]!=labels[s])>=.4:break
    assert np.mean(labels[s][permutation]!=labels[s])>=.4
    return bits,s,q,labels,permutation,polarity

def load(gpu):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    checkpoint=next(Path('/home/featurize/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots').iterdir())
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,use_fast=True)
    tokenizer.padding_side='left';tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:'+str(gpu)).eval()
    model.requires_grad_(False)
    assert not any(isinstance(x,nn.Dropout) and x.p for x in model.modules())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    return tokenizer,model,checkpoint

def first(model,tokenizer,text):
    t=tokenizer(text,return_tensors='pt').to(model.device)
    with torch.no_grad():return model.lm_head(model.model(**t,use_cache=False).last_hidden_state[:,-1]).float().cpu()

def candidates(model,tokenizer,prompts,words):
    result=[]
    for prompt in prompts:
        values=[]
        for word in words:
            text=prompt+' '+word
            enc=tokenizer(text,return_offsets_mapping=True)
            positions=[i for i,(a,b) in enumerate(enc['offset_mapping']) if b>len(prompt) and b>a]
            assert positions and positions[0]>0
            ids=torch.tensor([enc['input_ids']],device=model.device)
            with torch.no_grad():
                h=model.model(input_ids=ids,use_cache=False).last_hidden_state
                l=model.lm_head(h[0,torch.tensor(positions,device=model.device)-1]).float().log_softmax(-1)
                value=l[torch.arange(len(positions),device=model.device),ids[0,positions]].sum()
            values.append(float(value))
        result.append(values)
    return result

def generated(model,tokenizer,prompts,words):
    results=[]
    for offset in range(0,len(prompts),4):
        e=tokenizer(prompts[offset:offset+4],return_tensors='pt',padding=True).to(model.device)
        with torch.no_grad():
            out=model.generate(**e,max_new_tokens=8,do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id,logits_to_keep=1)
        for seq in out[:,e.input_ids.shape[1]:]:
            raw=tokenizer.decode(seq,skip_special_tokens=True)
            # Frozen before final evaluation. No task-dependent prefix repair.
            line=raw.strip().split('\n')[0].strip()
            prediction=next((i for i,w in enumerate(words) if line==w),None)
            results.append((raw,prediction))
    return results

def adapters(model,rank=8):
    base_path=OLD/'backbones.py'
    LowRank=functions(base_path,['LowRankLinear'],dict(torch=torch,math=math))['LowRankLinear']
    replaced=[]
    for layer in model.model.layers:
        for name in ['q_proj','v_proj']:
            base=getattr(layer.self_attn,name);wrapped=LowRank(base,rank)
            setattr(layer.self_attn,name,wrapped);replaced.append((layer.self_attn,name,base,wrapped))
    return replaced,[p for *_,m in replaced for p in [m.left,m.right]]

def restore(replaced):
    for parent,name,base,_ in replaced:setattr(parent,name,base)

def train_step(model,ids,labels,parameters,optimizer):
    optimizer.zero_grad(set_to_none=True)
    h=model.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
    shifted=labels[:,1:];selected=shifted!=-100
    logits=model.lm_head(h[:,:-1][selected]).float()
    loss=F.cross_entropy(logits,shifted[selected]);assert torch.isfinite(loss)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    assert float(norm)>0
    optimizer.step();return float(loss.detach()),float(norm)

def preflight(out,gpu):
    ns=functions(official_path(),['create_ttt_dataset','build_inference_prompt'],dict(json=json,random=random))
    assert ns['build_inference_prompt']([('x','dax')])=='Q: x\nA: dax\n\n'
    seed(51000);tokenizer,model,checkpoint=load(gpu)
    text='Rule from examples.\n\nQ: 0000000\nA: dax\n\nQ: 1000000\nA: wug\n\n'
    ids,labels,n=mask(tokenizer,text);assert n==2
    ids=torch.tensor([ids],device=model.device);labels=torch.tensor([labels],device=model.device)
    original=first(model,tokenizer,text)
    frozen={n:p._version for n,p in model.named_parameters()}
    rep,params=adapters(model);torch.testing.assert_close(first(model,tokenizer,text),original,atol=0,rtol=0)
    # Exact masked projection matches the full head on a small sequence, including gradients.
    hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state.detach().float().requires_grad_()
    weight=model.lm_head.weight.detach().float();sh=labels[:,1:];sel=sh!=-100
    full=F.cross_entropy(F.linear(hidden[:,:-1],weight).flatten(0,1),sh.flatten(),ignore_index=-100)
    selective=F.cross_entropy(F.linear(hidden[:,:-1][sel],weight),sh[sel])
    torch.testing.assert_close(full,selective,atol=1e-5,rtol=1e-5)
    g1=torch.autograd.grad(full,hidden,retain_graph=True)[0];g2=torch.autograd.grad(selective,hidden)[0]
    torch.testing.assert_close(g1,g2,atol=1e-6,rtol=1e-5)
    opt=torch.optim.AdamW(params,lr=1e-3,weight_decay=0)
    train_step(model,ids,labels,params,opt)
    assert not torch.equal(first(model,tokenizer,text),original)
    restore(rep);torch.testing.assert_close(first(model,tokenizer,text),original,atol=0,rtol=0)
    assert frozen=={n:p._version for n,p in model.named_parameters()}
    # Full multi-token answer scoring is compared with a direct complete-sequence score.
    prompt='Q: Choose a label.\nA:';word=' dax'
    enc=tokenizer(prompt+word,return_offsets_mapping=True)
    pos=[i for i,(a,b) in enumerate(enc['offset_mapping']) if b>len(prompt) and b>a]
    with torch.no_grad():
        t=torch.tensor([enc['input_ids']],device=model.device)
        logits=model(input_ids=t,use_cache=False).logits.float().log_softmax(-1)
        direct=sum(float(logits[0,i-1,t[0,i]]) for i in pos)
    assert abs(candidates(model,tokenizer,[prompt],['dax'])[0][0]-direct)<1e-4
    generated(model,tokenizer,[prompt],['A','B'])
    for tid,(_,rule) in enumerate(tasks()):
        for draw in [0,1]:
            bits,s,q,y,permutation,_=final_episode(tid,rule,draw)
            assert not set(s)&set(q) and gf2_rank(np.column_stack([bits[s],np.ones(10)]))==8
            for old_draw in [0,1]:
                _,old_s,old_q,*_=episode(tid,rule,old_draw)
                assert not set(s.tolist()+q.tolist())&set(old_s.tolist()+old_q.tolist())
    save(out/'preflight.json',dict(status='passed',source_hashes={n:sha(Path(__file__).parent/n) for n in ['language.py','native.py','common.py','PROTOCOL.json']},checkpoint=str(checkpoint),checks=['official_builder_AST','multi_token_answer_mask','masked_projection_loss_and_gradient_parity','multi_token_likelihood_parity','zero_adapter_exact','restored_logits_exact','frozen_parameters_unchanged','generation_smoke','GF2_identifiability','structural_development_exclusion','identity_disjointness']))

def run(out,gpu,pilot):
    tokenizer,model,checkpoint=load(gpu)
    ns=functions(official_path(),['create_ttt_dataset','build_inference_prompt'],dict(json=json,random=random))
    frozen={n:p._version for n,p in model.named_parameters()}
    records=Records(out/'predictions.jsonl.gz');losses=Records(out/'updates.jsonl')
    partitions=[];began=time.monotonic()
    for tid,(family,rule) in enumerate(tasks(pilot)):
        for draw in ([0] if pilot else [0,1]):
            bits,s,q,y,permutation,polarity=episode(tid,rule,draw,True) if pilot else final_episode(tid,rule,draw)
            partitions.append(dict(task=tid,family=family,rule=rule,polarity=polarity,draw=draw,support_ids=s.tolist(),query_ids=q.tolist(),shuffled_permutation=permutation.tolist()))
            for verbalizer,words in [('AB',['A','B']),('nonce',['dax','wug'])]:
                question=lambda i:'Input bits '+''.join(map(str,bits[i]))+'. What is the output label?'
                support=[(question(i),words[y[i]]) for i in s]
                prefix='The binary rule is an affine parity: XOR of an unknown subset of the seven input bits, possibly inverted. Infer that same rule from the demonstrations. The two binary outputs are named '+words[0]+' and '+words[1]+'. Output exactly one label.\n\n'
                context=prefix+ns['build_inference_prompt'](support,leave_one_out=False,shuffle_examples=False)
                prompts=[context+'Q: '+question(i)+'\nA:' for i in q]
                assert max(len(tokenizer(p).input_ids) for p in prompts)<2048
                original=first(model,tokenizer,prompts[0])
                def evaluate(condition,step):
                    scores=candidates(model,tokenizer,prompts,words);responses=generated(model,tokenizer,prompts,words)
                    for i,score,(raw,pred) in zip(q,scores,responses):
                        records.add(task=tid,family=family,rule=rule,polarity=polarity,draw=draw,verbalizer=verbalizer,words=words,query_id=int(i),support_ids=s.tolist(),target=int(y[i]),condition=condition,updates=step,candidate_log_likelihoods=score,raw_response=raw,generated_class=pred,development=pilot)
                evaluate('frozen_icl',0)
                for condition in ['correct_support','shuffled_labels']:
                    seed(52000+tid*10+draw)
                    rep,params=adapters(model)
                    torch.testing.assert_close(first(model,tokenizer,prompts[0]),original,atol=0,rtol=0)
                    optimizer=torch.optim.AdamW(params,lr=1e-3,weight_decay=0)
                    training_support=support if condition=='correct_support' else [(question(i),words[label]) for i,label in zip(s,y[s][permutation])]
                    sequence_file=out/f'train_{tid}_{draw}_{verbalizer}_{condition}.json'
                    ns['create_ttt_dataset'](prefix,training_support,4,str(sequence_file),True)
                    for step,row in enumerate(json.loads(sequence_file.read_text())):
                        ids,labels,n=mask(tokenizer,row['text']);assert n==10
                        value,norm=train_step(model,torch.tensor([ids],device=model.device),torch.tensor([labels],device=model.device),params,optimizer)
                        losses.add(task=tid,draw=draw,verbalizer=verbalizer,condition=condition,step=step+1,loss=value,gradient_norm=norm,context_tokens=len(ids))
                    evaluate(condition,4)
                    restore(rep)
                    torch.testing.assert_close(first(model,tokenizer,prompts[0]),original,atol=0,rtol=0)
                    assert frozen=={n:p._version for n,p in model.named_parameters()}
                    del rep,params,optimizer;torch.cuda.empty_cache()
                save(out/'partitions.json',partitions)
                status(out,'running',task=tid,draw=draw,verbalizer=verbalizer,records=records.count,seconds=time.monotonic()-began)
    records.close();losses.close()
    save(out/'provenance.json',dict(checkpoint=str(checkpoint),official_builder_sha256=sha(official_path()),adapter_sha256=sha(OLD/'backbones.py'),precision='BF16',prediction_context='identical correct support in every condition',zero_and_reset_exact=True,frozen_versions_unchanged=True,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))
    status(out,'complete',records=records.count,seconds=time.monotonic()-began,development=pilot)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--pilot',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    seed(51000);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    try:
        if a.preflight:preflight(out,a.gpu)
        else:run(out,a.gpu,a.pilot)
    except Exception as e:
        status(out,'failed',error_type=type(e).__name__,message=str(e));raise
