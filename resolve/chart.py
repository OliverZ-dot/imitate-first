"""Infer coordinates in units of integrated controls. No position or image annotations."""
import sys,time
import numpy as np
import torch
from torch import nn
from resolve.base import *
from confirm.probe import partition
def make(z,a,t):
    i,j=np.triu_indices(len(t)-1,1)
    i=i+1;j=j+1
    acc=np.cumsum(a,axis=1)
    Y=acc[:,t[j]-1]-acc[:,t[i]-1]
    V=a[:,t[i]-1]-a[:,t[j]-1]
    return i,j,Y,V

def linear(X,Y,V,ridge):
    x=X.reshape(-1,X.shape[-1])
    y,v=[t.reshape(-1,2) for t in (Y,V)]
    inv=np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T)
    tmp=x@(inv@v)-v
    delta=(tmp*(y-x@(inv@y))).sum()/np.square(tmp).sum()
    return inv@(y+v*delta),delta

class Chart(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(192,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,2))
        self.register_buffer('mu',torch.zeros(192))
        self.register_buffer('sd',torch.ones(192))
        self.lag=nn.Parameter(torch.tensor(.25))
    def forward(self,z):return self.f((z-self.mu)/self.sd)

def train(seed,env='pusht',folder='push'):
    torch.manual_seed(seed)
    d=load(C/'official'/(env+'.npz'))
    tr,va,te=partition(d)
    z=d['emb'].astype(np.float32)
    i,j,Y,V=make(z,d['actions'],d['time'])
    model=Chart()
    Z,Y,V=[torch.from_numpy(x).float() for x in (z,Y,V)]
    model.mu.copy_(Z[tr].mean((0,1)))
    model.sd.copy_(Z[tr].std((0,1)).clamp(min=.005))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=1.e8
    path=R/folder/f'chart-{seed}.pt'
    rng=np.random.default_rng(seed)
    def error(ix):
        x=model(Z[ix])
        return x[:,j]-x[:,i]-Y[ix]-model.lag*V[ix]
    for k in range(4000):
        ix=rng.choice(tr,128,replace=False)
        opt.param_groups[0]['lr']=.002*(.02+.98*np.cos(np.pi*k/8000)**2)
        loss=torch.sqrt(.005+error(ix).square()).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if k%200==199:
            with torch.no_grad():
                val=error(va).square().mean().sqrt().item()
                if val<best:
                    best=val
                    tmp=path.with_suffix('.tmp')
                    torch.save(dict(model=model.state_dict(),step=k+1,score=val),tmp)
                    tmp.replace(path)
                print(seed,k+1,round(val,4),round(float(model.lag),4),flush=True)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    with torch.no_grad():
        print('test',seed,error(te).square().mean().sqrt().item())
if __name__=='__main__':
    torch.set_num_threads(2)
    train(1100+int(sys.argv[1]))

