"""One official simulator episode in a fresh process, with an unchanged policy."""
from pathlib import Path
import argparse,json,sys
import numpy as np
from core import Writer,save
from e4_robot import ResidualClient
from robot_rollouts import run_episode,BASE

def main(a):
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0,str(BASE/'policy/packages/openpi-client/src'))
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    request=json.loads(Path(a.request).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    client=MMEVLAWebsocketClientPolicy(host='127.0.0.1',port=a.port)
    proxy=ResidualClient(client,np.asarray(request['theta']),request['scale']);actions=Writer(out/'actions.jsonl.gz')
    try:
        result=run_episode(request['task'],request['identity'],'full',request['dataset'],proxy,out,actions,first=True)
        save(out/'result.json',result)
    finally:actions.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=18444);main(p.parse_args())
