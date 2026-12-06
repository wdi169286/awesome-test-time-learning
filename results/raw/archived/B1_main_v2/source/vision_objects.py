"""Object-recognition positive control for the relational semantic diagnostic.

The relation experiment is retained separately. This arm asks the same matched-
readout question when CLIP can recognize the critical object itself.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image,ImageDraw
import torch
import vision
from common import seed,save,sha,status

CLASSES=['a photo of a red ball','a photo of a blue box']
original_load=vision.load

def scene(identity,condition,development=False):
    rng=np.random.default_rng((71100 if development else 98300)+identity)
    target=identity%2
    if condition=='counterfactual':target=1-target
    background=tuple(rng.integers(205,245,3).tolist())
    image=Image.new('RGB',(224,224),background);draw=ImageDraw.Draw(image)
    x=int(rng.integers(85,140));y=int(rng.integers(85,140));radius=int(rng.integers(18,29))
    box=(x-radius,y-radius,x+radius,y+radius)
    if condition!='erased':
        if target==0:
            draw.ellipse(box,fill=(215,30,25),outline=(150,15,10),width=2)
            draw.ellipse((x-10,y-12,x-2,y-4),fill=(255,130,115))
        else:draw.rectangle(box,fill=(25,60,215),outline=(10,25,145),width=2)
    meta=dict(scene=identity,target=int(target),condition=condition,critical_box=box,red_center=[x,y],blue_center=[x,y],critical_visible=condition!='erased',background=background,task='object_identity',scene_graph=dict(object_type='ball' if target==0 else 'box',object_color='red' if target==0 else 'blue',target_object_present=condition!='erased'))
    return image,meta

def configure():
    vision.CLASSES=CLASSES;vision.scene=scene
    vision.load=lambda gpu:original_load(gpu,CLASSES)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--pilot',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    seed(71100);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.cuda.set_device(a.gpu);configure()
    try:
        if a.preflight:
            vision.preflight(out,a.gpu)
            import json
            report=json.loads((out/'preflight.json').read_text());report['source_hashes']['vision_objects.py']=sha(Path(__file__))
            report['checks'].append('object_scene_graph_and_label_flip');save(out/'preflight.json',report)
        else:vision.run(out,a.gpu,a.pilot)
    except Exception as e:status(out,'failed',error_type=type(e).__name__,message=str(e));raise
