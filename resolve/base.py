from pathlib import Path
import numpy as np,fcntl,os
R=Path(__file__).resolve().parent
C=R.parent/'confirm'
E=('reacher','cartpole','contact')
S=(101,202,303,404,505)
def items():
    for arm,src in [('velrate','scale'),('direct','scaleAR'),('vel','scale'),('res','scaleAR'),('res','scale'),('direct','scale'),('diffres','scalecross'),('rawvel','scalecross')]:
        for s in S:
            for e in E:
                tag='scalecontact' if e=='contact' and src=='scale' else src
                yield (tag,e,arm,s),f'{tag}-{e}-{arm}-{s}'
def jobs(root,itr,ext='npz'):
    root.mkdir(parents=True,exist_ok=True)
    for opts,key in itr:
        path=root/(key+'.'+ext)
        if path.exists():continue
        with path.with_suffix('.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if not path.exists():yield opts,path
def put(path,**d):
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**d)
    tmp.replace(path)
def gpu(slot):
    import torch
    torch.cuda.set_device(int(slot))
    return torch.device('cuda:'+str(slot))
def load(path):
    with np.load(path,allow_pickle=False) as ar:return dict(ar)

