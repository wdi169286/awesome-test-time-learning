"""Public pretrained models and a zero-initialized, reversible LoRA adapter."""
from pathlib import Path
import math,os
import inspect
import torch
from torch import nn
from torch.nn import functional as F
from core import BASE

def checkpoint(name):
    from huggingface_hub import snapshot_download
    staged=BASE/'models'/name.replace('/','--')
    if (staged/'config.json').exists() and (staged/'READY.json').exists():return staged
    local=Path.home()/'.cache/huggingface/hub'/('models--'+name.replace('/','--'))/'snapshots'
    if local.exists():
        for p in local.iterdir():
            if (p/'config.json').exists() and any(p.glob('*.safetensors')):return p
    return Path(snapshot_download(name,cache_dir=BASE/'hf_cache/hub',ignore_patterns=['*.bin','*.msgpack','*.h5','*.ot']))

class LowRank(nn.Module):
    def __init__(self,base,rank):
        super().__init__();self.base=base;self.rank=rank
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    @property
    def weight(self):return self.base.weight
    @property
    def bias(self):return self.base.bias
    def forward(self,x):return self.base(x)+(F.linear(F.linear(x.float(),self.a),self.b)).to(x.dtype)

def attach(model,rank=8):
    replacements=[]
    for name,module in list(model.named_modules()):
        if name.split('.')[-1] not in ['q_proj','v_proj'] or not isinstance(module,nn.Linear):continue
        # Exclude vision tower attention: these experiments adapt the text policy.
        if 'visual.' in name:continue
        parent_name,child=name.rsplit('.',1);parent=model.get_submodule(parent_name)
        wrapper=LowRank(module,rank);setattr(parent,child,wrapper)
        replacements.append((parent,child,module,wrapper))
    if not replacements:raise RuntimeError('No language attention q/v projections found')
    return replacements,[p for *_,w in replacements for p in [w.a,w.b]]

def detach(replacements):
    for parent,child,base,_ in replacements:setattr(parent,child,base)

class AnswerModel:
    def __init__(self,name,gpu=0,vision=False,chat=False):
        from transformers import AutoTokenizer,AutoModelForCausalLM,AutoProcessor,Qwen2_5_VLForConditionalGeneration
        self.path=checkpoint(name);self.vision=vision;self.chat=chat;self.device='cuda:'+str(gpu)
        if vision:
            self.processor=AutoProcessor.from_pretrained(self.path,min_pixels=224*224,max_pixels=224*224)
            self.tokenizer=self.processor.tokenizer
            self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(self.path,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(self.device)
        else:
            self.tokenizer=AutoTokenizer.from_pretrained(self.path,use_fast=True)
            self.model=AutoModelForCausalLM.from_pretrained(self.path,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(self.device)
        self.tokenizer.padding_side='left';self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model.eval().requires_grad_(False)
        self.supports_logits_to_keep='logits_to_keep' in inspect.signature(self.model.forward).parameters
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model.enable_input_require_grads()
        self.versions={n:p._version for n,p in self.model.named_parameters()}
    def inputs(self,prompts,images=None):
        if self.vision:
            chats=[self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':p}]}],tokenize=False,add_generation_prompt=True) for p in prompts]
            return self.processor(text=chats,images=images,padding=True,return_tensors='pt').to(self.device)
        if self.chat:
            prompts=[self.tokenizer.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p in prompts]
        return self.tokenizer(prompts,padding=True,return_tensors='pt').to(self.device)
    def scores(self,prompts,words=('A','B'),images=None):
        # Answer candidates are single tokens, verified at the exact boundary.
        tokens=[]
        for w in words:
            token=self.tokenizer.encode(('' if self.vision or self.chat else ' ')+w,add_special_tokens=False)
            if len(token)!=1:raise ValueError('Candidate requires complete-sequence scoring: '+w)
            tokens.append(token[0])
        inputs=self.inputs(prompts,images)
        if not self.vision and not self.chat:
            for prompt in prompts:
                prefix=self.tokenizer.encode(prompt)
                for w,t in zip(words,tokens):
                    assert self.tokenizer.encode(prompt+' '+w)==prefix+[t], 'Boundary tokenization differs'
        # logits_to_keep prevents a full sequence x vocabulary allocation.
        if self.supports_logits_to_keep:output=self.model(**inputs,use_cache=False,logits_to_keep=1)
        else:
            # transformers 4.51 Qwen2.5-VL lacks logits_to_keep. Restrict the
            # position-independent LM projection only; all multimodal hidden
            # states and causal attention still use the official forward path.
            handle=self.model.lm_head.register_forward_pre_hook(lambda module,args:(args[0][:,-1:,:],*args[1:]))
            try:output=self.model(**inputs,use_cache=False)
            finally:handle.remove()
        return output.logits[:,-1,tokens].float()
    def unchanged(self):
        actual={n:p._version for n,p in self.model.named_parameters() if not p.requires_grad}
        # Adapter wrappers temporarily rename the frozen base leaves.
        actual={n.replace('.base.','.'):v for n,v in actual.items()}
        assert actual==self.versions,'Frozen backbone was modified'
