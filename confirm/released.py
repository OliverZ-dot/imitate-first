"""Frozen LeWM on the official data. Image history and executed controls vary separately."""
from pathlib import Path
import os,sys,fcntl,time
import numpy as np
import torch
from confirm.frozen import Frozen
ROOT = Path(__file__).resolve().parent


def atomic(path, data):
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)

def splits(index):
    ids=index["order"]
    nt=len(ids)*2//3
    nv=len(ids)//6
    return [np.flatnonzero(np.isin(index["episode"],ep)) for ep in (ids[:nt],ids[nt:nt+nv],ids[nt+nv:])]

@torch.inference_mode()
def encode(net,base,dev):
    x=np.load(base/"frames.npy",mmap_mode="c")
    z=[]
    for i,a in enumerate(torch.from_numpy(x).flatten(0,1).split(384)):
        z.append(net(a.to(dev)).cpu())
        if i%20==0:print(base.name,i,len(z)*384,flush=True)
    return torch.cat(z).reshape(*x.shape[:2],192).numpy()

def forecast(net,z,u):
    c=net.action_encoder(u)
    return net.pred_proj(net.predictor(z,c)[:,-1])

@torch.inference_mode()
def retrieval(net,z,meta,dev):
    # One recorded continuation versus 31 foreign controls from the fit split.
    train,_,test=splits(meta)
    reals=(meta["actions"]-meta["mu"])/np.maximum(meta["sigma"],1e-6)
    good=np.isfinite(reals).all((1,2))
    tr=train[good[train]]
    ids=test[good[test]]
    rng=np.random.default_rng(918311)
    ix=np.c_[ids,rng.choice(tr,(len(ids),31))]
    z0=torch.as_tensor(z[ids][:,[0,2,6]],device=dev)
    u=reals.reshape(len(z),4,-1)
    ctx=torch.as_tensor(u[ids,:2],dtype=torch.float32,device=dev)
    future=torch.as_tensor(u[ix,2:],dtype=torch.float32,device=dev)
    goal=torch.as_tensor(z[ids][:,[7,8]],device=dev)
    out=dict(test=ids,donors=ix)
    for full,executed in [(True,True),(False,True),(True,False),(False,False)]:
        key=("history" if full else "repeat")+("_past" if executed else "_masked")
        values=[]
        for a in range(0,len(ids),64):
            h=z0[a:a+64]
            if not full:h=h[:,2:].expand(-1,3,-1)
            x=h[:,None].expand(-1,32,-1,-1).flatten(0,1)
            past=ctx[a:a+64]
            if not executed:past=torch.zeros_like(past)
            act=past[:,None].expand(-1,32,-1,-1).flatten(0,1)
            scores=[]
            for k in range(2):
                act=torch.cat((act[:,-2:],future[a:a+64,:,k].reshape(-1,1,act.shape[-1])),dim=1)
                y=forecast(net,x,act)
                x=torch.cat((x[:,1:],y[:,None]),1)
                scores.append((y.reshape(-1,32,192)-goal[a:a+64,None,k]).square().mean(-1))
            values.append(torch.stack(scores,1).cpu().numpy())
        out[key]=np.concatenate(values)
        assert np.isfinite(out[key]).all()
    return out

def main(slot,names):
    dev=torch.device(f"cuda:{slot}")
    torch.cuda.set_device(dev)
    out=ROOT/"official"
    out.mkdir(exist_ok=True)
    todo=names or ["tworooms","pusht","reacher","cube"]
    while todo:
        if time.time()>float(os.getenv("STOP_EPOCH","inf")):raise TimeoutError(todo)
        for name in list(todo):
            base=ROOT/"cache"/("data_"+name)
            if not (base/"ready").exists():continue
            path=out/(name+".npz")
            if not path.exists():
                model=Frozen(name).eval().to(dev)
                meta=dict(np.load(base/"index.npz"))
                emb=encode(model,base,dev)
                ret=retrieval(model,emb,meta,dev)
                atomic(path,dict(emb=emb,sha256=model.checksum,**meta,**ret))
                print(name,"saved",model.checksum,flush=True)
                del model
            todo.remove(name)
        if todo:
            torch.cuda.empty_cache()
            time.sleep(30)
if __name__=="__main__":main(int(sys.argv[1]),sys.argv[2:])
