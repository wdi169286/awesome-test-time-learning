"""Download the exact official checkpoints recorded by the completed studies."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--model',action='append');p.add_argument('--clip',action='store_true');p.add_argument('--plan',action='store_true');a=p.parse_args()
base=a.base.resolve();lock=json.loads((R/'experiments/model_assets.lock.json').read_text())
names=a.model or['Qwen/Qwen3-1.7B','Qwen/Qwen3-0.6B','Qwen/Qwen2.5-VL-3B-Instruct']
plan=[]
for name in names:
 rows=lock['cache_revisions']['models--'+name.replace('/','--')]
 assert len(rows)==1,'Choose a single recorded revision'
 plan.append({'model':name,**rows[0]})
if a.plan:print(json.dumps({'models':plan,'CLIP_ViT_B32':a.clip},indent=2));raise SystemExit(0)
from huggingface_hub import snapshot_download
for item in plan:
 folder=base/'models'/item['model'].replace('/','--');ready=folder/'READY.json'
 if ready.exists():
  known=json.loads(ready.read_text());assert known.get('revision')==item['revision'],'Existing staged model has a different binding'
  continue
 if folder.exists()and any(folder.iterdir()):raise SystemExit('Refuse an unbound nonempty model directory: '+str(folder))
 source=Path(snapshot_download(item['model'],revision=item['revision'],cache_dir=base/'hf_cache/hub',ignore_patterns=['*.bin','*.msgpack','*.h5','*.ot']))
 assert hashlib.file_digest((source/'config.json').open('rb'),'sha256').hexdigest()==item['config_sha256']
 folder.mkdir(parents=True,exist_ok=True);files={}
 original=lock['staged'].get(item['model'].replace('/','--'),{}).get('files',{})
 for f in sorted(source.iterdir()):
  if not f.is_file():continue
  resolved=f.resolve();digest=hashlib.file_digest(resolved.open('rb'),'sha256').hexdigest()
  if f.name in original:assert digest==original[f.name]['sha256'],f.name
  dest=folder/f.name
  try:os.link(resolved,dest)
  except OSError:shutil.copy2(resolved,dest)
  files[f.name]={'sha256':digest,'bytes':dest.stat().st_size}
 assert any(x.endswith('.safetensors')for x in files)
 ready.write_text(json.dumps({'model':item['model'],'revision':item['revision'],'files':files},indent=2),encoding='utf-8')
if a.clip:
 tpt=base/'legacy/extensions_20261129_v3/official_sources/TPT'
 assert (tpt/'clip').is_dir(),'Run prepare_official_sources.py first'
 sys.path.insert(0,str(tpt));import clip.clip as clip
 clip._download(clip._MODELS['ViT-B/32'],str(base/'weights'))
print(json.dumps({'status':'passed','models':[x['model']for x in plan]}))
