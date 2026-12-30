"""Extract factual panels from the local archive. Only needed to refresh data/."""
import csv
from pathlib import Path
import numpy as np
import h5py
from horizon.layout import A,B,DATA,load,task
out=Path(__file__).resolve().parents[1]/"data"
def save(name, rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def arm(r,m,s,n=30):
    return load(A/f'eval/P{r}-pi{r}-{m}-{n}-pair/off/{s}.npz')
def dist(a,b):return np.linalg.norm(a-b,axis=-1)
def body(x):
    v=x[...,:2]-x[...,2:4]
    c,s=np.cos(x[...,4]),np.sin(x[...,4])
    return np.stack([c*v[...,0]+s*v[...,1],-s*v[...,0]+c*v[...,1]],axis=-1)
def pos(a,b):return dist(a[...,:4],b[...,:4])
def angle(a,b):return abs((a[...,4]-b[...,4]+np.pi)%(2*np.pi)-np.pi)*180/np.pi
def traj(t,i):
    active=t['active'][i].astype(bool)
    assert active.all() or np.all(np.diff(active.astype(int))<=0)
    return t['state'][i,active,:5]
data={}; chosen=[]; scans=[]
def record(key,kind,candidates):
    # Prefer a large, visible motion with the full object in view. Never pool examples for effect sizes.
    score,s,i,q,arms,cost=max(candidates,key=lambda v:v[0])
    d=dict(panel=key,protocol=kind,eligible=len(candidates),seed=s,index=i,row=q['rows'][i],
           endpoints=' '.join(f'{m}={len(traj(t,i))}' for m,t in arms.items()),scores=cost)
    chosen.append(d)
    data[key+'_start']=q['state'][i,:5]
    data[key+'_goal']=q['goal_state'][i,:5]
    for m,t in arms.items():
        assert q['rows'][i]==t['rows'][i]
        x=traj(t,i)
        assert bool(t['hit'][i])==bool(pos(x[-1],data[key+'_goal'])<20 and angle(x[-1],data[key+'_goal'])<20)
        data[key+'_'+m]=x
    print(d)
def visibility(q,arms,i):
    v=np.concatenate([[q['state'][i,:5],q['goal_state'][i,:5]]]+[traj(t,i) for t in arms.values()])
    lo=v[:,2:4].min(); hi=v[:,2:4].max()
    return min(lo,512-hi,110)*1.4+min(v[:,:2].min(),512-v[:,:2].max(),45)
candidates=[]
with h5py.File(DATA,'r') as f:
    st=f['state'][:]
for r in [0,9]:
    for s in range(1,11):
        q=task(s,'off')
        b=arm(r,'bc',s,0); u=load(A/f'matched/{r}/{s}.npz')
        z=load(A/f'audit/{r}/off/{s}.npz')
        assert list(z['names'])[:4]==['anchor','at3','at10','selected']
        assert np.array_equal(q['rows'],u['rows']) and np.array_equal(z['rows'],q['rows'])
        if r==0: dp=arm(0,'splice_proj',s)
        ref=st[q['rows']+25]
        for i in range(50):
            goal=q['goal_state'][i]; x=traj(b,i); y=traj(u,i); v=ref[i]
            early=min(len(x),len(y))<=25
            a=x[min(24,len(x)-1)]; h=y[min(24,len(y)-1)]
            ci,cs=z['true'][i,[0,3]]
            row=dict(checkpoint=r,seed=s,index=i,group=q['group'][i],row=q['rows'][i],
                     late=int(not early),lower=int(cs<ci),cost_I=ci,cost_S=cs,
                     hit_I=int(b['hit'][i]),hit_S=int(u['hit'][i]))
            segment=st[q['rows'][i]:q['rows'][i]+51]
            for p,w in [('I',a),('S',h)]:
                for k,func in [('goal_px',lambda p:pos(p,goal)),('goal_deg',lambda p:angle(p,goal)),
                               ('ref_px',lambda p:pos(p,v)),('ref_deg',lambda p:angle(p,v)),
                               ('path_px',lambda p:pos(p,segment).min()),('path_body',lambda p:dist(body(p),body(segment)).min()),
                               ('relative_px',lambda p:dist(body(p),body(v)))]:
                    row[k+'_'+p]=round(float(func(w)),6) if not early else ''
            scans.append(row)
            if r==0 and not early and cs<ci and b['hit'][i] and not u['hit'][i] and dp['hit'][i]:
                arms=dict(swap=u,imit=b,ours=dp)
                score=visibility(q,arms,i)+min(pos(y[-1],goal),160)+min(pos(q['state'][i],goal),220)+min(pos(a,goal)-pos(h,goal),100)
                candidates.append((score,s,i,q,arms,f'{ci:.4f} {cs:.4f}'))
record('opening','offline paired intervention',candidates)
save('intervention',scans)
for name,seeds in [('short',range(42,52)),('online',range(1,11)),('exclude',range(501,511)),('far',range(1,11)),('mixed',range(601,611))]:
    cs=[]
    for s in seeds:
        if name=='short':
            q=load(B/f'cache/pusht/{s}.npz')
            l,h=[load(B/f'runs/pusht/3/{m}/{s}.npz') for m in ('cem','project')]
        elif name in ['online','exclude']:
            q=task(s,'off')
            l,h=[arm(9,m,s,3 if name=='online' else 30) for m in ('pfi','splice_proj')]
        else:
            spec='far' if name=='far' else ['off','p3','p10','cross','far'][(s-601)//2]
            q=task(s,spec)
            l,h=[load(A/f'routing/{m}/{spec}/{s}.npz') for m in ('basic','adaptive' if name=='mixed' else 'suffix')]
        for i in range(50):
            if not h['hit'][i] or l['hit'][i]:continue
            if name=='mixed' and not h['route'][i]:continue
            if name=='mixed' and spec not in ['p3','p10']:continue
            start,end=q['state'][i],q['goal_state'][i]
            arms=dict(base=l,ours=h)
            score=visibility(q,arms,i)+min(140,dist(start[2:4],end[2:4]))+min(105,angle(start,end))+min(120,pos(traj(l,i)[-1],end))
            cs.append((score,s,i,q,arms,''))
    record(name,name,cs)
np.savez_compressed(out/'scenes.npz',**data)
save('scenes',chosen)
