"""Independently cross adaptation evidence and query evidence.

Official TPT prompt construction/objective/selection; frozen probabilities and
ZERO-style votes use the SAME initial selected views. Selection never changes
after an update. Oxford-IIIT Pet trimaps supply a real-image evidence intervention.
"""
from pathlib import Path
import sys,types
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from core import cli,config,run,seed,Writer,save,BASE,digest
from vision import functions,tpt_root,encode,scores,reset
from vision_objects import scene

def load(backbone,gpu,classes):
    sys.path.insert(0,str(tpt_root()))
    from clip.custom_clip import ClipTestTimeTuning
    import clip.clip as clip
    if backbone=='ViT-B/32':path=Path('/home/featurize/work/normality_survey_20261128/full_mvtec_v1/weights/ViT-B-32.pt')
    else:
        folder=BASE/'weights';folder.mkdir(exist_ok=True,parents=True)
        path=Path(clip._download(clip._MODELS[backbone],str(folder)))
    model=ClipTestTimeTuning('cuda:'+str(gpu),classes,None,arch=str(path),n_ctx=4,ctx_init='a_photo_of_a').eval()
    model.requires_grad_(False);model.prompt_learner.ctx.requires_grad_(True)
    funcs=functions(tpt_root()/'tpt_classification.py',['select_confident_samples','avg_entropy','test_time_tuning'],dict(torch=torch,np=np))
    return model,funcs,path

def normalized(image):
    a=np.array(image.resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255
    x=torch.from_numpy(a.copy()).permute(2,0,1)
    return (x-torch.tensor([.48145466,.4578275,.40821073])[:,None,None])/torch.tensor([.26862954,.26130258,.27577711])[:,None,None]

def augment(image,random_seed,n=64):
    rng=np.random.default_rng(random_seed);image=image.resize((224,224),Image.Resampling.BICUBIC)
    views=[]
    for j in range(n):
        margin=int(rng.integers(0,12)) if j else 0
        v=image.crop((margin,margin,224-margin,224-margin)).resize((224,224),Image.Resampling.BICUBIC)
        if j:v=Image.fromarray(np.uint8(np.clip(np.asarray(v)*rng.uniform(.85,1.1),0,255)))
        views.append(normalized(v))
    return torch.stack(views)

def stable_update(model,features,indices,funcs,optimizer,scaler):
    # AMP overflow must lower the loss scale rather than be mistaken for a bad
    # learning signal. Retry the identical objective until one finite update;
    # neither the views, selection nor the successful-update budget changes.
    for attempt in range(16):
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():loss=funcs['avg_entropy'](scores(model,features)[indices])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite TPT entropy')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        gradient=model.prompt_learner.ctx.grad
        finite=gradient is not None and bool(torch.isfinite(gradient).all())
        norm=float(gradient.float().norm()) if finite else None
        before=float(scaler.get_scale());scaler.step(optimizer);scaler.update()
        if finite:return float(loss.detach()),attempt,before,norm
    raise FloatingPointError('TPT gradient remains nonfinite after loss-scale retries')

def pets(pilot=False,audit_path=None):
    from torchvision.datasets import OxfordIIITPet
    d=OxfordIIITPet(str(BASE/'data'),split='test',target_types=('category','segmentation'),download=True)
    rng=np.random.default_rng(73001);order=rng.permutation(len(d))
    eligible=[];excluded=[]
    # Validate annotations before choosing identities, independently of model
    # predictions. Some official trimaps contain background only and cannot
    # instantiate the declared foreground-erasure intervention.
    for candidate in order:
        try:
            image,(_,trimap)=d[int(candidate)];image.load();m=np.asarray(trimap)
        except (OSError,ValueError) as error:
            excluded.append(dict(identity=int(candidate),reason='unreadable_image_or_trimap',error_type=type(error).__name__))
            continue
        reason=None
        if m.ndim!=2 or m.shape!=(image.height,image.width):reason='trimap_geometry'
        elif not set(np.unique(m)).issubset({1,2,3}):reason='trimap_values'
        elif not np.any(m!=2):reason='no_annotated_foreground'
        if reason:
            excluded.append(dict(identity=int(candidate),reason=reason,mask_sha256=__import__('hashlib').sha256(m.tobytes()).hexdigest()))
        else:eligible.append(int(candidate))
        if len(eligible)>=600:break
    if len(eligible)<600:raise RuntimeError('Insufficient annotation-valid independent identities')
    ids=eligible[:16] if pilot else eligible[100:600]
    if audit_path:save(audit_path,dict(version=2,seed=73001,identities=ids,development_reserved=eligible[:100],excluded_annotations=excluded,selection='first eligible identities in the fixed random order; no model outcomes used'))
    for i in ids:
        image,(label,trimap)=d[int(i)];a=np.asarray(image.convert('RGB')).copy();mask=np.asarray(trimap)!=2
        if mask.ndim!=2 or not mask.any():raise ValueError('Invalid trimap')
        b=a.copy();background=a[~mask]
        fill=np.median(background,axis=0).astype('uint8') if len(background) else np.array([127,127,127],dtype='uint8')
        b[mask]=fill
        yield int(i),image.convert('RGB'),Image.fromarray(b),int(label),{'foreground_pixels':int(mask.sum()),'mask_sha256':__import__('hashlib').sha256(mask.tobytes()).hexdigest(),'background_may_retain_class_information':True}

def data(kind,pilot,audit_path=None):
    if kind=='pets':yield from pets(pilot,audit_path);return
    for i in range(8 if pilot else config()['E2_vision']['scenes']):
        image,meta=scene((i+20000) if pilot else (i+10000),'preserved',development=pilot)
        erased,_=scene((i+20000) if pilot else (i+10000),'erased',development=pilot)
        yield i,image,erased,meta['target'],meta

def main(a):
    cfg=config()['E2_vision'];device='cuda:'+str(a.gpu)
    with run(a.out,'E2_vision',a.pilot) as out:
        if a.dataset=='pets':
            from torchvision.datasets import OxfordIIITPet
            d=OxfordIIITPet(str(BASE/'data'),split='test',download=True);classes=d.classes
        else:classes=['red ball','blue box']
        model,funcs,path=load(a.backbone,a.gpu,classes)
        frozen={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
        rec=Writer(out/'records.jsonl.gz');logs=Writer(out/'updates.jsonl')
        for identity,complete,incomplete,target,meta in data(a.dataset,a.pilot,out/'image_cohort.json'):
            for s in ([6101] if a.pilot else config()['seeds']):
                seed(s);reset(model)
                features={k:encode(model,augment(v,s*100000+identity,cfg['views'])) for k,v in [('valid',complete),('invalid',incomplete)]}
                query={k:encode(model,normalized(v)[None]) for k,v in [('complete',complete),('incomplete',incomplete)]}
                for evidence in ['valid','invalid']:
                    reset(model)
                    with torch.no_grad(),torch.cuda.amp.autocast():
                        initial=scores(model,features[evidence]);_,indices=funcs['select_confident_samples'](initial,cfg['selection'])
                        probabilities=initial[indices].float().softmax(-1).mean(0)
                        votes=F.one_hot(initial[indices].argmax(-1),len(classes)).float().mean(0)
                        before_entropy=float(funcs['avg_entropy'](initial[indices]))
                    initial_queries={}
                    for q in query:
                        with torch.no_grad(),torch.cuda.amp.autocast():initial_queries[q]=scores(model,query[q]).float().softmax(-1)[0]
                    opt=torch.optim.AdamW([model.prompt_learner.ctx],lr=cfg['lr']);scaler=torch.cuda.amp.GradScaler(init_scale=1000)
                    for step in range(cfg['updates']):
                        value,retries,scale,norm=stable_update(model,features[evidence],indices,funcs,opt,scaler)
                        logs.add(seed=s,unit=identity,evidence=evidence,step=step,entropy=value,amp_retries=retries,successful_loss_scale=scale,gradient_norm=norm)
                    with torch.no_grad(),torch.cuda.amp.autocast():after_entropy=float(funcs['avg_entropy'](scores(model,features[evidence])[indices]))
                    for q in query:
                        with torch.no_grad(),torch.cuda.amp.autocast():updated=scores(model,query[q]).float().softmax(-1)[0]
                        for method,p in [('frozen_query',initial_queries[q]),('tpt_query',updated),('frozen_view_average',probabilities),('zero_vote',votes)]:
                            rec.add(block='E2_vision',dataset=a.dataset,backbone=a.backbone,seed=s,unit=identity,update_evidence=evidence,query_evidence=q,method=method,target=target,correct=int(p.argmax())==target,nll=-float(p[target].clamp_min(1e-30).log()),probabilities=p.cpu().tolist(),entropy_before=before_entropy,entropy_after=after_entropy,selected_indices=indices.cpu().tolist(),metadata=meta)
                    assert frozen=={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
            if identity%20==0:print('image',identity,flush=True)
        rec.close();logs.close();save(out/'backbone.json',dict(path=str(path),sha256=digest(path),classes=classes,official_tpt=str(tpt_root()),selection='fixed from initial logits, separately per evidence condition',seeds='augmentation seeds; no independent source training',peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))

if __name__=='__main__':
    p=cli('E2 vision');p.add_argument('--backbone',default='ViT-B/32');p.add_argument('--dataset',choices=['rendered','pets'],default='rendered');main(p.parse_args())
