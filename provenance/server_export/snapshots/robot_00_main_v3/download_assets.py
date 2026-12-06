"""Prefetch remaining official public datasets and weights on shared storage."""
from core import cli,run,BASE,save
if __name__=='__main__':
    a=cli('Public research assets').parse_args()
    with run(a.out,'asset_download',True) as out:
        from torchvision.datasets import OxfordIIITPet
        d=OxfordIIITPet(str(BASE/'data'),split='test',target_types=('category','segmentation'),download=True)
        print('Oxford-IIIT Pet',len(d),flush=True)
        from models import checkpoint
        p=checkpoint('Qwen/Qwen3-0.6B');print('Qwen3-0.6B',p,flush=True)
        save(out/'assets.json',dict(pet_images=len(d),qwen06=str(p)))
