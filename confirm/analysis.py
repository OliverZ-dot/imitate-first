"""Score only after choices have been written. Recompute the executed physical costs."""
import argparse,csv,hashlib,json
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import numpy as np
from revision.metrics import sq
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"tables"
DT={"pendulum":1.,"inertia_ball":1.,"cartpole":1.,"reacher":.04,"contact":.1}
MODES=("clean","clutter","shift","trail","repeat")
DRAWS=5000
def csvfile(name,rows):
    if not rows:return
    OUT.mkdir(exist_ok=True)
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

@lru_cache(None)
def truth(e):
    with np.load(ROOT/"cache"/e/"pairs.npz") as p:
        d=sq(p["final"].astype(float)-p["goal"][:,None,None,:])
        v=sq(p["speed"].astype(float)*DT[e])
        t=p["touch"] if "touch" in p else None
    assert d.shape==v.shape==(384,2,129)
    return d,v,t
def indices(n):
    assert n in (17,65,129)
    k=n//2
    return np.r_[:k+1,65:65+k]
@lru_cache(None)
def bank(e,beta,n):
    d,v,t=truth(e)
    cost=d+beta*v
    c=cost[...,indices(n)]
    b=c.mean(1).min(-1)
    o=c.min(-1).mean(1)
    return cost,b,o

def score(chosen,cost,b,o):
    def lookup(z):return np.take_along_axis(cost,z[...,None],-1)[...,0].mean(1)
    c,swap=lookup(chosen),lookup(chosen[:,::-1])
    gap=b-o
    a=(swap-c)/2
    r=(c+swap)/2-b
    assert gap.mean()>1e-10 and np.min(gap)>-1e-7
    np.testing.assert_allclose(a-r,b-c,rtol=1e-7,atol=1e-8)
    assert r.min()>-1.e-7 and np.min(c-o)>-1e-7
    m=gap.mean()
    return dict(gain=(b-c).mean()/m,assign=a.mean()/m,penalty=r.mean()/m,best_shared=b.mean(),best_branch=o.mean(),
                cost=c.mean(),gap=m,swapped=swap.mean(),changed=(chosen[:,0]!=chosen[:,1]).mean(),
                beat=(c<b-1e-10).mean(),win_swap=(c<swap-1e-10).mean()),b-c,gap

def weights(p,verify):
    if not verify:return
    tag=p.parent.name
    if tag=="zero":return
    if tag=="anchor":
        prefix="reacher" if p.stem.startswith("reacher-") else "main"
        base=ROOT.parent/"revision"/"checkpoints"/prefix
    else:base=ROOT/"models"/("" if tag=="factorial" else tag)
    actual=hashlib.sha256((base/(p.stem+".pt")).read_bytes()).hexdigest()
    with np.load(p) as f:assert str(f["weights_sha256"])==actual

def one(path,verify):
    tag=path.parent.name
    e,arm,s=path.stem.rsplit("-",2)
    weights(path,verify)
    key=dict(panel=tag,env=e,arm=arm,seed=int(s))
    raw={}
    with np.load(path) as data:
        j=data["distance"]**2+4*(DT[e]*data["speed"])**2
        assert j.shape==(8,256) and np.isfinite(j).all()
        raw["mpc"]=j[-1]
        row=dict(key,mpc=j[-1].mean(),distance=data["distance"][-1].mean(),motion=DT[e]*data["speed"][-1].mean())
        if tag=="zero":return row,raw
        rank=data["rank"]
        for mode in MODES:
            for beta in (4,0):
                for n in (17,65,129):
                    keyname=f"{mode}_b{beta}_k{n}"
                    choice=data[keyname]
                    ix=indices(n)
                    assert np.isin(choice,ix).all()
                    if mode=="clean":
                        scores=(rank[...,0]+beta*rank[...,1])[...,ix]
                        np.testing.assert_array_equal(ix[scores.argmin(-1)],choice)
                    if mode=="repeat":np.testing.assert_array_equal(choice[:,0],choice[:,1])
                    if mode!="clean" and (beta!=4 or n!=129):continue
                    stat,num,den=score(choice,*bank(e,beta,n))
                    if beta==4 and n==129:
                        raw[mode]=num
                        raw["gap"]=den
                        for k in ("gain","assign","penalty"):
                            row[mode+"_"+k]=stat[k]
                        if mode=="clean":
                            row.update(stat)
                            t=truth(e)[2]
                            if t is not None:row["contact"]=np.take_along_axis(t,choice[...,None],-1).mean()
                    row[keyname]=stat["gain"]
        assert row["repeat_gain"]<=1.e-7
    return row,raw

def aggregate(rows):
    group=defaultdict(list)
    for r in rows:group[(r["panel"],r["env"],r["arm"])].append(r)
    results=[]
    for k,rr in sorted(group.items()):
        row=dict(zip(("panel","env","arm"),k))
        row["n"]=len(rr)
        for key in rr[0]:
            if key in ("panel","env","arm","seed"):continue
            x=[r[key] for r in rr]
            row[key]=np.mean(x)
            row[key+"_sd"]=np.std(x,ddof=1) if len(x)>1 else ""
        results.append(row)
    return results

@lru_cache(maxsize=8)
def resample(n,k):
    rng=np.random.default_rng(18762)
    ws=rng.multinomial(n,np.ones(n)/n,DRAWS).astype(float)/n
    wt=rng.multinomial(k,np.ones(k)/k,DRAWS).astype(float)
    return ws,wt

def compare(x,y,den):
    # Common seed and pair resamples within each contrast. Denominators use identical task counts.
    d=x-y
    n,k=d.shape
    ws,wt=resample(n,k)
    if den is None:den=np.ones(k)
    delta=d.mean()/den.mean()
    draws=((ws@d)*wt).sum(1)/(wt@den)
    lo,hi=np.quantile(draws,[.025,.975])
    lo_b,hi_b=np.quantile(draws,[.025/24,1-.025/24])
    return dict(delta=delta,lo=lo,hi=hi,family_lo=lo_b,family_hi=hi_b,n_seeds=n,
                same_sign=int(((d.mean(1)>0)==(delta>0)).sum()))

def comparisons(raw):
    out=[]
    for panel,e in sorted({(p,e) for p,e,a in raw}):
        pairs=[("velrate","res","clean"),("velrate","res","mpc"),("velrate","vel","clean"),
               ("velrate","vel","mpc"),("augvelrate","velrate","clutter"),("augvelrate","velrate","shift")]
        pairs.extend((a,b,k) for a,b in [("resrate","res"),("vel","res"),("velrate","direct"),("res","direct"),
                ("augres","res"),("augvelrate","augres"),("augvelrate","velrate"),("ti","history"),
                ("inertia_rate","residual"),("velrate","history")] for k in ("clean","mpc","clutter","shift"))
        for a,b,k in dict.fromkeys(pairs):
            xa,xb=raw.get((panel,e,a),{}),raw.get((panel,e,b),{})
            s=sorted(set(xa)&set(xb))
            if len(s)!=5:continue
            x,y=[np.stack([v[i][k] for i in s]) for v in (xa,xb)]
            den=xa[s[0]]["gap"] if k!="mpc" else None
            out.append(dict(panel=panel,env=e,a=a,b=b,metric=k,primary=int(panel=="factorial" and (a,b,k) in pairs[:6]),
                            **compare(x,y,den)))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--verify",action="store_true")
    ap.add_argument("--quick",action="store_true")
    args=ap.parse_args()
    rows=[]
    raw=defaultdict(dict)
    for p in sorted((ROOT/"scores").glob("*/*.npz")):
        if "pending" in p.name:continue
        if p.parent.name not in ("zero","anchor","factorial","scale","contact","scalecontact","scalecross","extra"):continue
        r,z=one(p,args.verify)
        rows.append(r)
        raw[r["panel"],r["env"],r["arm"]][r["seed"]]=z
    csvfile("runs",rows)
    csvfile("summary",aggregate(rows))
    if not args.quick:csvfile("contrasts",comparisons(raw))
    print("verified",len(rows),"runs",len(raw),"groups",flush=True)
if __name__=="__main__":main()
