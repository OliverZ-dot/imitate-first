"""Inference-only sensitivity to temporal mixing and common moving clutter."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from revision.data import ACTION_DIM, SCALE, ROOT
from revision.metrics import assess,choose,sq
from revision.model import ARMS, World
from revision.pairs import DT,H


def perturb(frames, mode):
    x=frames.copy()
    if mode=="trail":
        # Two taps over the *existing* three frames. This destroys current-frame equality.
        x[:,:,1:]=(.65*frames[:,:,1:]+.35*frames[:,:,:-1]).round().astype(np.uint8)
    if mode=="clutter":
        rng=np.random.default_rng(501)
        for i in range(len(x)):
            u,v=rng.integers(0,64,2)
            for j in range(3):
                y0,x0=(v+5*j)%56,(u+9*j)%56
                x[i,:,j,y0:y0+8,x0:x0+8,:]=[235,45,135]
        assert np.array_equal(x[:,0,-1],x[:,1,-1])
    return x


@torch.inference_mode()
def stress(ckpt,device,pairs):
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    name=state["config"]["env"]
    net=World(state["config"]["arm"],ACTION_DIM[name])
    net.load_state_dict(state["model"])
    net.eval().to(device)
    x=pairs["ctx"]
    n,plans,_,ad=pairs["actions"].shape
    goal=net.encode(torch.from_numpy(x[:,0,-1]).to(device)).cpu().numpy()[:,None,None,:]
    costs=sq(pairs["final"]-pairs["goal"][:,None,None,:])+4*sq(DT[name]*pairs["speed"])
    a=torch.as_tensor(pairs["actions"],device=device)[:,None].expand(-1,2,-1,-1,-1)
    out={}
    for mode in ("clutter","trail"):
        obs=torch.from_numpy(perturb(x,mode)).to(device)
        past=net.encode(obs.flatten(0,1))
        hist=past[:,None].expand(-1,plans,-1,-1).reshape(n*2*plans,3,-1)
        pred=torch.cat([net.roll(h,u)[0] for h,u in zip(hist.split(8192),a.reshape(-1,H,ad).split(8192))])
        idx=choose(pred.reshape(n,2,plans,H,-1).cpu().numpy(),goal)
        out[mode]=assess(idx,costs)["cost"]
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--slot",type=int,default=0)
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--wait",type=int,default=0)
    args=ap.parse_args()
    device=torch.device(f"cuda:{args.slot}")
    torch.cuda.set_device(device)
    out=ROOT/"results/stress"
    out.mkdir(exist_ok=True,parents=True)
    deadline=time.monotonic()+args.wait
    cache={}
    jobs=[(name,arm,s) for name in SCALE for arm in ARMS for s in (11,22,33,44,55)]
    for name,arm,s in jobs[args.slot::args.workers]:
        stem=f"{name}-{arm}-{s}"
        dest=out/(stem+".npz")
        if dest.exists():
            continue
        path=ROOT/"checkpoints"/("reacher" if name=="reacher" else "main")/(stem+".pt")
        while not path.exists():
            if time.monotonic()>deadline:
                raise FileNotFoundError(path)
            time.sleep(10)
        if name not in cache:
            cache[name]=dict(np.load(ROOT/"cache"/name/"pairs.npz"))
        np.savez(dest,**stress(path,device,cache[name]))
        print(stem,flush=True)
    print("STRESS complete",flush=True)
