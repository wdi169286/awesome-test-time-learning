"""Post-hoc source-family floor check and an explicit parity-prior reference.

Frozen native checkpoints and their saved source calibration are reused. There
is no model revision, refitting, or selection on this added evaluation cohort.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from common import Records,save,seed,sha,status
from native import NativeTTT,Episodes,gf2_rank

def parity_fit(bits,labels):
    a=np.column_stack([np.asarray(bits,dtype=np.uint8),np.ones(len(bits),dtype=np.uint8)])
    b=np.asarray(labels,dtype=np.uint8)
    augmented=np.column_stack([a,b]);row=0;locations=[]
    for col in range(a.shape[1]):
        candidates=np.flatnonzero(augmented[row:,col])
        if not len(candidates):continue
        pivot=row+int(candidates[0]);augmented[[row,pivot]]=augmented[[pivot,row]]
        for r in range(len(a)):
            if r!=row and augmented[r,col]:augmented[r]^=augmented[row]
        locations.append(col);row+=1
    assert len(locations)==a.shape[1] and not np.any((augmented[:,:-1].sum(1)==0)&(augmented[:,-1]!=0))
    coefficient=np.zeros(a.shape[1],dtype=np.uint8)
    for r,col in enumerate(locations):coefficient[col]=augmented[r,-1]
    assert np.array_equal(a@coefficient%2,b)
    return coefficient

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--preflight',action='store_true');p.add_argument('--pilot',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);seed(97001)
    if a.preflight:
        data=Episodes(97000)
        for family in ['source','rule','composition']:
            xs,xq,ys,yq,_=data.draw(20,family)
            for i in range(len(xs)):
                coefficients=parity_fit(((xs[i].numpy()+1)/2).astype(int),ys[i].numpy())
                prediction=np.column_stack([((xq[i].numpy()+1)/2).astype(int),np.ones(len(xq[i]))])@coefficients%2
                assert np.array_equal(prediction,yq[i].numpy())
        save(out/'preflight.json',dict(status='passed',source_hashes={n:sha(Path(__file__).parent/n) for n in ['source_reference.py','native.py','common.py','PROTOCOL.json']},checks=['independent_GF2_solver','support_only_fit','source_and_heldout_rule_positive_controls']))
        return
    root=Path('/home/featurize/work/ttt_mechanism_20261203/server_1/results/A_main_v1')
    config=json.loads(Path(a.config).read_text())['A'];device='cuda:'+str(a.gpu)
    records=Records(out/'predictions.jsonl.gz');budgets=[]
    for model_dir in sorted(root.glob('*_*')):
        if not (model_dir/'checkpoint.pt').exists():continue
        checkpoint=torch.load(model_dir/'checkpoint.pt',map_location=device,weights_only=True)
        model=NativeTTT(config['input_bits'],config['key_dimension'],config['value_dimension']).to(device)
        model.load_state_dict(checkpoint['model']);model.eval()
        training=[json.loads(line) for line in (model_dir/'training.jsonl').read_text().splitlines()]
        selected=min(training,key=lambda r:r['validation_loss'])
        budgets.append(dict(model=model_dir.name,total_steps=checkpoint['steps'],selected_checkpoint_step=selected['step'],checkpoint_sha256=sha(model_dir/'checkpoint.pt')))
        for update in ['gradient','diagonal']:
            calibration=json.loads((model_dir/('calibration_'+update+'.json')).read_text())
            data=Episodes(97001,config['input_bits'],config['support'],config['queries'])
            for offset in range(0,500,32):
                xs,xq,ys,yq,meta=data.draw(min(32,500-offset),'source',device)
                with torch.no_grad():
                    w,_=model.write(xs,ys,update,calibration['multiplier'],steps=config['inner_steps'])
                    logits=model.predict(w,xq)*calibration['scale']
                for i,m in enumerate(meta):
                    coefficients=parity_fit(((xs[i].cpu().numpy()+1)/2).astype(int),ys[i].cpu().numpy())
                    reference=np.column_stack([((xq[i].cpu().numpy()+1)/2).astype(int),np.ones(len(xq[i]))])@coefficients%2
                    assert np.array_equal(reference,yq[i].cpu().numpy())
                    records.add(model=model_dir.name,source_seed=checkpoint['source_seed'],source_update=checkpoint['source_update'],deployment_update=update,**m,targets=yq[i].tolist(),logits=logits[i].float().cpu().tolist(),parity_prior_prediction=reference.astype(int).tolist(),kind='posthoc_source_family_floor_check',development=False)
        del model;torch.cuda.empty_cache()
    records.close();save(out/'checkpoint_selection_audit.json',budgets)
    status(out,'complete',records=records.count,checkpoint_retrained=False,kind='posthoc_source_family_floor_check')

if __name__=='__main__':main()
