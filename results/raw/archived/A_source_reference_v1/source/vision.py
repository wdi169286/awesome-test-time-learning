"""TPT with paired, renderer-annotated semantic evidence and matched readouts."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw
from common import Records,save,seed,sha,status
from language import functions,OLD

CLASSES=['a red ball to the left of a blue box','a red ball to the right of a blue box']

def tpt_root():
    path=OLD/'extensions_20261129_v3/official_sources/TPT'
    assert (path/'tpt_classification.py').exists(),'Pinned official TPT source unavailable'
    return path

def load(gpu,classes=CLASSES):
    root=tpt_root();sys.path.insert(0,str(root))
    from clip.custom_clip import ClipTestTimeTuning
    checkpoint=Path('/home/featurize/work/normality_survey_20261128/full_mvtec_v1/weights/ViT-B-32.pt')
    model=ClipTestTimeTuning('cuda:'+str(gpu),classes,None,arch=str(checkpoint),n_ctx=4,ctx_init='a_photo_of_a').eval()
    model.requires_grad_(False);model.prompt_learner.ctx.requires_grad_(True)
    funcs=functions(root/'tpt_classification.py',['select_confident_samples','avg_entropy','test_time_tuning'],dict(torch=torch,np=np))
    return model,funcs,checkpoint

def scene(identity,condition,development=False):
    rng=np.random.default_rng((61000 if development else 98100)+identity)
    target=int(identity%2)
    if condition=='counterfactual':target=1-target
    background=tuple(rng.integers(205,245,3).tolist())
    image=Image.new('RGB',(224,224),background);draw=ImageDraw.Draw(image)
    y=int(rng.integers(92,132));left=int(rng.integers(48,75));right=int(rng.integers(152,177))
    # Blue position is independent of the hidden relation. Erasing red must not
    # leak its side through the remaining object's position.
    bluex=int(rng.integers(109,116));left=int(rng.integers(45,60));right=int(rng.integers(165,180))
    redx=left if target==0 else right
    radius=int(rng.integers(19,26));critical=(redx-radius,y-radius,redx+radius,y+radius)
    if condition!='erased':
        draw.ellipse(critical,fill=(215,30,25),outline=(150,15,10),width=2)
        draw.ellipse((redx-10,y-12,redx-2,y-4),fill=(255,130,115))
    draw.rectangle((bluex-23,y-22,bluex+23,y+22),fill=(25,60,215),outline=(10,25,145),width=2)
    # Scene graph and target bounding box determine evidence; model confidence is never used.
    meta=dict(scene=identity,target=target,condition=condition,critical_box=critical,red_center=[redx,y],blue_center=[bluex,y],critical_visible=condition!='erased',background=background)
    return image,meta

def views(identity,condition,development=False):
    image,meta=scene(identity,condition,development)
    rng=np.random.default_rng((62000 if development else 98200)+identity)
    result=[];bounds=[]
    # Every controlled crop retains both object positions. The erased arm removes
    # only the critical object before the exact same crops and brightness factors.
    for i in range(64):
        margin=0 if i==0 else int(rng.integers(0,13))
        box=(margin,margin,224-margin,224-margin)
        a=np.asarray(image.crop(box).resize((224,224),Image.Resampling.BICUBIC)).astype(np.float32)/255
        factor=1.0 if i==0 else float(rng.uniform(.8,1.1))
        a=np.clip(a*factor,0,1)
        result.append(torch.from_numpy(a.copy()).permute(2,0,1));bounds.append(box)
    tensors=torch.stack(result)
    mean=torch.tensor([.48145466,.4578275,.40821073])[None,:,None,None]
    sd=torch.tensor([.26862954,.26130258,.27577711])[None,:,None,None]
    meta['crop_bounds']=bounds
    return (tensors-mean)/sd,meta

def scores(model,features):
    return model.logit_scale.exp()*features@model.get_text_features().t()

@torch.no_grad()
def reset(model):model.reset()

def encode(model,tensors):
    device=model.prompt_learner.ctx.device
    with torch.no_grad(),torch.cuda.amp.autocast():
        return F.normalize(model.image_encoder(tensors.to(device).type(model.dtype)),dim=-1).detach()

def update(model,features,indices,funcs,optimizer,scaler):
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast():loss=funcs['avg_entropy'](scores(model,features)[indices])
    assert torch.isfinite(loss)
    scaler.scale(loss).backward();assert torch.isfinite(model.prompt_learner.ctx.grad).all()
    scaler.step(optimizer);scaler.update();return float(loss.detach())

def readouts(logits,indices):
    p=logits.double().softmax(-1)
    vote=F.one_hot(logits[indices].argmax(-1),num_classes=logits.shape[-1]).double().mean(0)
    return {'original':p[0],'all_probability':p.mean(0),'selected_probability':p[indices].mean(0),'selected_hard_vote':vote}

def preflight(out,gpu):
    seed(61000);model,funcs,checkpoint=load(gpu)
    tensors,meta=views(0,'preserved',True);features=encode(model,tensors)
    with torch.no_grad(),torch.cuda.amp.autocast():
        uncached=model(tensors.to(model.prompt_learner.ctx.device));cached=scores(model,features)
    torch.testing.assert_close(cached,uncached,atol=.02,rtol=.002)
    initial=model.prompt_learner.ctx.detach().clone()
    _,indices=funcs['select_confident_samples'](cached,.1);assert len(indices)==6
    from types import SimpleNamespace
    def step_cached(use_cache):
        reset(model);opt=torch.optim.AdamW([model.prompt_learner.ctx],lr=.005)
        scaler=torch.cuda.amp.GradScaler(init_scale=1000)
        if use_cache:update(model,features,indices,funcs,opt,scaler)
        else:funcs['test_time_tuning'](model,tensors.to(model.prompt_learner.ctx.device),opt,scaler,SimpleNamespace(cocoop=False,tta_steps=1,selection_p=.1))
        return model.prompt_learner.ctx.detach().clone()
    reference=step_cached(False);actual=step_cached(True)
    torch.testing.assert_close(actual,reference,atol=2e-4,rtol=.002)
    reset(model);torch.testing.assert_close(model.prompt_learner.ctx,initial,atol=0,rtol=0)
    for identity in range(100):
        a,m=scene(identity,'preserved',True);b,n=scene(identity,'erased',True);c,k=scene(identity,'counterfactual',True)
        assert m['target']==n['target']==1-k['target'] and m['critical_visible'] and not n['critical_visible']
        assert m['blue_center']==n['blue_center']==k['blue_center']
        for x,y in [m['red_center'],m['blue_center']]:assert 12<x-26<x+26<212 and 12<y-26<y+26<212
        if identity<3:
            a,m=views(identity,'preserved',True);b,n=views(identity,'erased',True);c,k=views(identity,'counterfactual',True)
            assert m['crop_bounds']==n['crop_bounds']==k['crop_bounds']
    save(out/'preflight.json',dict(status='passed',source_hashes={n:sha(Path(__file__).parent/n) for n in ['vision.py','language.py','native.py','common.py','PROTOCOL.json']},checks=['cached_uncached_logit_parity','official_prompt_update_parity','exact_reset','renderer_semantics','counterfactual_label_flip','all_views_preserve_both_object_positions','same_crop_and_brightness_seeds'],checkpoint_sha256=sha(checkpoint)))

def run(out,gpu,pilot):
    model,funcs,checkpoint=load(gpu)
    frozen={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
    records=Records(out/'predictions.jsonl.gz');start=time.monotonic()
    count=12 if pilot else 500
    for identity in range(count):
        for condition in ['preserved','erased','counterfactual']:
            seed(62000+identity)
            tensors,meta=views(identity,condition,pilot)
            features=encode(model,tensors);reset(model)
            optimizer=torch.optim.AdamW([model.prompt_learner.ctx],lr=.005)
            scaler=torch.cuda.amp.GradScaler(init_scale=1000)
            with torch.no_grad(),torch.cuda.amp.autocast():initial=scores(model,features)
            _,indices=funcs['select_confident_samples'](initial,.1)
            assert len(indices)==6
            for step in range(5):
                if step in [0,4]:
                    with torch.no_grad(),torch.cuda.amp.autocast():logits=scores(model,features)
                    probabilities=readouts(logits,indices)
                    records.add(**meta,updates=step,selected=indices.tolist(),probabilities={k:v.cpu().tolist() for k,v in probabilities.items()},marginal_entropy=float(funcs['avg_entropy'](logits[indices])),all_view_logits=logits.float().cpu().tolist(),development=pilot)
                if step<4:update(model,features,indices,funcs,optimizer,scaler)
            reset(model)
            with torch.no_grad(),torch.cuda.amp.autocast():restored_scores=scores(model,features)
            torch.testing.assert_close(restored_scores,initial,atol=0,rtol=0)
        if (identity+1)%10==0:status(out,'running',scene=identity+1,budget=count,seconds=time.monotonic()-start)
    assert frozen=={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
    records.close();save(out/'provenance.json',dict(checkpoint_sha256=sha(checkpoint),official_tpt_sha256=sha(tpt_root()/'tpt_classification.py'),classes=CLASSES,view_protocol='64 controlled semantic crops, not the published AugMix distribution',frozen_unchanged=True,reset_exact=True,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))
    status(out,'complete',records=records.count,seconds=time.monotonic()-start,development=pilot)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--pilot',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    seed(61000);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.cuda.set_device(a.gpu)
    try:
        if a.preflight:preflight(out,a.gpu)
        else:run(out,a.gpu,a.pilot)
    except Exception as e:status(out,'failed',error_type=type(e).__name__,message=str(e));raise
