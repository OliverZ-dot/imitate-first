"""Closed-loop CEM from natural held-out prefixes. Only RGB goals and executed observations."""
import argparse
import time
import numpy as np
import torch
from revision.data import ROOT, TRAIN, ACTION_DIM, SCALE, read
from revision.model import ARMS,World
from revision.pairs import DT
from ti_jepa.envs.registry import get_env_spec

TASKS = 128
EXECUTE = 8
START = 4
SAMPLES = 96
ELITES = 12
HORIZON = 4
ROUNDS = 2


def cem(net, hist, goal, noise, energy=None):
    n,r,h,d=noise.shape[1:]
    past=hist[:,None].expand(-1,r,-1,-1).reshape(n*r,3,-1)
    mean=noise.new_zeros(n,1,h,d)
    std=.6
    best=noise.new_full((n,),float("inf"))
    chosen=noise.new_zeros(n,d)
    ids=torch.arange(n,device=hist.device)
    for eps in noise.unbind(0):
        actions=(mean+std*eps).clamp(-1,1)
        actions[:,0]=0.
        z,_=net.roll(past,actions.reshape(n*r,h,d))
        z=z.reshape(n,r,h,-1)
        if energy is None:
            motion=(z[:,:,-1]-z[:,:,-2]).square().sum(-1)
        else:
            motion=energy(past,actions.flatten(0,1)).reshape(n,r)
        cost=(z[:,:,-1]-goal[:,None]).square().sum(-1)+4*motion
        val,idx=cost.topk(ELITES,largest=False)
        elite=actions[ids[:,None],idx]
        chosen=torch.where((val[:,0]<best)[:,None],elite[:,0,0],chosen)
        best=torch.minimum(best,val[:,0])
        std,mean=torch.std_mean(elite,dim=1,unbiased=False,keepdim=True)
        std=std+.01
    return chosen


def environment(name):
    if name=="reacher":
        from revision.reacher import Reacher
        return Reacher()
    return get_env_spec(name).env_cls()


def task_data(name):
    # New goals are eight observed transitions ahead. They need not be at rest.
    ids=np.arange(TRAIN+128,TRAIN+128+TASKS)
    f=read(name,"frames")
    goal=f[ids,START+EXECUTE]
    ctx=f[ids,START-2:START+1]
    pos=read(name,"pos")
    vel=read(name,"vel")
    st=read(name,"raw")[ids,START] if name=="reacher" else np.c_[pos[ids,START],vel[ids,START]]
    return ctx,goal,st,pos[ids,START+EXECUTE]


@torch.inference_mode()
def run(name,path,env,data,device,energy=None):
    ctx,goal,states,target=data
    states=states.copy()
    if path:
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        net=World(ckpt["config"]["arm"],ACTION_DIM[name])
        net.load_state_dict(ckpt["model"])
        net.eval().to(device)
        h=net.encode(torch.from_numpy(ctx).to(device))
        g=net.encode(torch.from_numpy(goal).to(device))
    rng=np.random.default_rng(91521)
    all_dist,all_speed,all_act=[],[],[]
    for _ in range(EXECUTE):
        if path:
            noise=rng.standard_normal((ROUNDS,TASKS,SAMPLES,HORIZON,ACTION_DIM[name]),dtype=np.float32)
            a=cem(net,h,g,torch.from_numpy(noise).to(device),energy).cpu().numpy()*SCALE[name]
        else:
            a=np.zeros((TASKS,ACTION_DIM[name]))
        obs,dist,speed=[],[],[]
        for i,act in enumerate(a):
            if name=="reacher":
                env.set_raw(states[i])
            else:
                env.set_state(*np.split(states[i],2))
            obs.append(env.step(act))
            q,v=env.get_state()
            states[i]=env.raw() if name=="reacher" else np.r_[q,v]
            dist.append(np.linalg.norm(q-target[i]))
            speed.append(np.linalg.norm(v))
        if path:
            updated=net.encode(torch.from_numpy(np.stack(obs)).to(device))
            h=torch.cat((h[:,1:],updated[:,None]),1)
        all_dist.append(dist)
        all_speed.append(speed)
        all_act.append(a)
    distance,speed=np.array(all_dist),np.array(all_speed)
    cost=distance**2 + 4*(DT[name]*speed)**2
    return dict(distance=distance,speed=speed,cost=cost,actions=np.array(all_act))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--slot",type=int,default=0)
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--wait",type=int,default=0)
    ap.add_argument("--cpu",action="store_true")
    args=ap.parse_args()
    device=torch.device("cpu" if args.cpu else f"cuda:{args.slot}")
    if device.type=="cuda":
        torch.cuda.set_device(device)
    out=ROOT/"results/mpc"
    out.mkdir(exist_ok=True,parents=True)
    deadline=time.monotonic()+args.wait
    jobs=[(name,arm,s) for name in ("reacher","pendulum","inertia_ball","cartpole")
          for arm in (*ARMS,"zero") for s in ([0] if arm=="zero" else [11,22,33,44,55])]
    todo=jobs[args.slot::args.workers]
    loaded={}
    while todo:
        missing=[]
        for name,arm,seed in todo:
            label=f"{name}-{arm}-{seed}"
            dest=out/(label+".npz")
            if dest.exists():
                continue
            tag="reacher" if name=="reacher" else "main"
            path=ROOT/"checkpoints"/tag/(label+".pt") if arm!="zero" else None
            if path and not path.exists():
                missing.append((name,arm,seed))
                continue
            if name not in loaded:
                loaded[name]=(environment(name),task_data(name))
            scores=run(name,path,*loaded[name],device)
            tmp=dest.with_suffix(".partial.npz")
            np.savez(tmp,**scores)
            tmp.replace(dest)
            print(label,"cost",scores["cost"][-1].mean(),flush=True)
        todo=missing
        if todo:
            if time.monotonic()>=deadline:
                raise RuntimeError(todo)
            time.sleep(10)
    if "reacher" in loaded:
        loaded["reacher"][0].r.close()
    print("MPC complete",flush=True)
