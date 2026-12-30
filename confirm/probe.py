"""Cluster-aware, blocked linear probes with a single validation selection step."""
import sys
from pathlib import Path
import numpy as np
from confirm.analysis import ROOT,csvfile
from revision.metrics import r2,sq
def partition(z):
    order=z["order"]
    p,q=2*len(order)//3,2*len(order)//3+len(order)//6
    tr,vl,te=[np.flatnonzero(np.isin(z["episode"],a)) for a in np.split(order,[p,q])]
    assert all(len(g)>0 for g in (tr,vl,te))
    assert np.array_equal(np.r_[tr,vl,te],np.arange(len(z["episode"])))
    return tr,vl,te

def targets(z,name,stride):
    now=6
    prev={1:5,4:3,5:2}[stride]
    if name=="pusht":
        pos=z["state"][...,:2]
        obj=z["state"][...,2:4]
        yield "pusher_speed_vector",z["state"][:,now,5:7],pos
    elif name=="cube":
        obj=z["privileged_block_0_pos"]
        pos=z["proprio_joint_pos"] if "proprio_joint_pos" in z else None
        yield "joint_speed_vector",z["proprio_joint_vel"][:,now],pos
    elif name=="reacher":
        obj=z["finger_pos"][...,:2]
        pos=z["qpos"]
        yield "joint_speed_vector",z["qvel"][:,now],np.concatenate([np.sin(pos),np.cos(pos)],-1)
    else:obj=z["pos_agent"]
    yield "displacement",obj[:,now]-obj[:,prev],obj
    yield "position",obj[:,now],obj

def fit(x,y,tr,vl,te):
    def ridge(ix,test):
        mx,my=x[ix].mean(0),y[ix].mean(0)
        a=x[ix]-mx
        vals,basis=np.linalg.eigh(a.T@a)
        left=(x[test]-mx)@basis
        right=(a@basis).T@(y[ix]-my)
        return lambda alpha:left@(right/(np.maximum(0,vals[:,None])+alpha))+my
    val=ridge(tr,vl)
    l=min(np.logspace(-4,6,11),key=lambda t:np.mean(sq(y[vl]-val(t))))
    return ridge(np.r_[tr,vl],te)(l),l

def cluster(y,pred,ep):
    # Per-episode sufficient statistics give pooled R2 with clustered resampling.
    groups,ids=np.unique(ep,return_inverse=True)
    pool=lambda a:np.bincount(ids,weights=a)
    size=pool(np.ones(len(ids)))
    first=np.stack([pool(v) for v in y.T],1)
    second=pool(sq(y))
    err=pool(sq(y-pred))
    rng=np.random.default_rng(520059)
    sample=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),2000)
    var=sample@second-sq(sample@first)/(sample@size)
    scores=1-(sample@err)/np.where(var>1e-10,var,np.nan)
    return np.nanquantile(scores,[.025,.975])

def diagnostics(z,name):
    tr,vl,te=partition(z)
    episodes=z["episode"][te]
    rng=np.random.default_rng(273903)
    for stride,ix in [(1,[4,5,6]),(4,[1,3,6]),(5,[0,2,6])]:
        x=z["emb"][:,ix].astype(float)
        for target,y,pos in targets(z,name,stride):
            if target=="position" and stride!=5:continue
            y=y.astype(float)
            assert np.isfinite(y).all(),(name,target)
            if np.var(y[te],0).sum()<1e-10:continue
            inputs={f"k{k}":x[:,-k:].reshape(len(x),-1) for k in (1,2,3)}
            # Exactly the controls between observed images, ending one step before the label.
            if target!="position":
                hist=z["actions"][:,10-2*stride:10].astype(float).reshape(len(x),-1)
                if np.isfinite(hist).all():
                    inputs["past"]=hist
                    inputs["k1_past"]=np.c_[inputs["k1"],hist]
                    inputs["k3_past"]=np.c_[inputs["k3"],hist]
            if pos is not None and target!="position":
                inputs["pose"]=pos[:,6].astype(float)
                inputs["poses"]=pos[:,ix].astype(float).reshape(len(x),-1)
            for key,obs in inputs.items():
                pred,alpha=fit(obs,y,tr,vl,te)
                score=r2(y[te],pred)
                lo,hi=cluster(y[te],pred,episodes)
                sh=np.mean([r2(rng.permutation(y[te]),pred) for _ in range(100)])
                yield dict(dataset=name,stride=stride,target=target,input=key,r2=score,lo=lo,hi=hi,shuffle=sh,
                           alpha=alpha,rows=len(te),episodes=len(set(episodes)),inactive=np.mean(sq(y[te])<1e-10))

def retrieve(z,name):
    ep=z["episode"][z["test"]]
    assert len(set(ep)&set(z["episode"][z["donors"][:,1:]].ravel()))==0
    unique,ids=np.unique(ep,return_inverse=True)
    weights=np.random.default_rng(12003).multinomial(len(unique),np.ones(len(unique))/len(unique),3000)
    def ci(x):
        pooled=weights@np.bincount(ids,weights=x)/(weights@np.bincount(ids))
        return np.quantile(pooled,[.025,.975])
    for h in range(2):
        def hit(s):
            val=s[:,0,None]
            count=(s==val).sum(1)
            return ((s.min(1)==val[:,0])/count).astype(float)
        for past in ("past","masked"):
            base=z["repeat_"+past][:,h]
            for key in ("repeat","history"):
                s=z[key+"_"+past][:,h]
                correct=hit(s)
                diff=correct-hit(base)
                lo,hi=ci(diff)
                mlo,mhi=ci(s[:,0]-base[:,0])
                # Rank of recorded block among all 32, with average ranks for ties.
                rank=1+(s<s[:,:1]).sum(1)+.5*(s==s[:,:1]).sum(1)-.5
                yield dict(dataset=name,steps=h+1,images=key,controls=past,n=len(ep),episodes=len(unique),
                           top1=correct.mean(),rank=rank.mean(),change=diff.mean(),lo=lo,hi=hi,
                           mse=s[:,0].mean(),dmse=(s[:,0]-base[:,0]).mean(),mlo=mlo,mhi=mhi)

def main():
    rows=[];ret=[]
    for path in sorted((ROOT/"official").glob("*.npz")):
        if path.stem not in ("pusht","cube","tworooms","reacher"):continue
        z=dict(np.load(path))
        rows.extend(diagnostics(z,path.stem))
        ret.extend(retrieve(z,path.stem))
        print(path.stem,"done",flush=True)
    csvfile("probe",rows)
    csvfile("retrieval",ret)
if __name__=="__main__":main()
