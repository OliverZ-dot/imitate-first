"""Paired analysis at command 25. Requires only numpy and data/intervention.csv."""
from pathlib import Path
import numpy as np, csv
D=Path(__file__).resolve().parents[1]/'data'
x=np.genfromtxt(D/'intervention.csv',names=True,delimiter=',')
rng=np.random.default_rng(345978)
rows=[]; bins=[]
for j in [0,9]:
    t=x[x['checkpoint']==j]
    assert len(t)==500
    for lower in [1,0]:
        a=t[(t['late']==1)&(t['lower']>=lower)]
        n=len(a)
        assert n=={(0,1):263,(0,0):373,(9,1):264,(9,0):296}[j,lower]
        g,inv=np.unique(a['group'],return_inverse=True)
        w=rng.multinomial(len(g),np.ones(len(g))/len(g),size=10000)
        size=w@np.bincount(inv)
        for k in ['goal_px','path_px','goal_deg','ref_px','relative_px','path_body','hit']:
            p=a[k+'_I']; q=a[k+'_S']
            if k=='hit':p=p*100;q=q*100
            d=q-p
            ci=np.percentile((w@np.bincount(inv,weights=d))/size,[2.5,97.5])
            rows.append(dict(checkpoint=j,lower=lower,n=n,groups=len(g),metric=k,med_I=np.median(p),med_S=np.median(q),
                        mean_I=p.mean(),mean_S=q.mean(),mean_delta=d.mean(),lo=ci[0],hi=ci[1],positive=(d>0).sum()))
        for b,ix in enumerate(np.array_split(np.argsort(a['path_px_S'],kind='stable'),4)):
            v=a[ix]
            bins.append(dict(checkpoint=j,lower=lower,quartile=b+1,n=len(ix),min_px=v['path_px_S'].min(),
                max_px=v['path_px_S'].max(),wins=int(v['hit_S'].sum()),rate=v['hit_S'].mean(),rate_I=v['hit_I'].mean()))
for name,values in [('geometry',rows),('quartiles',bins)]:
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(values[0]))
        w.writeheader()
        w.writerows(values)
for j in (0,9):
    labels={'goal_px':'Goal position','goal_deg':'Goal angle (deg)','path_px':'Nearest path position',
            'path_body':'Nearest relative position','hit':'Final success (points)'}
    with (D.parent/'values'/f'geometry{j}.tex').open('w') as f:
        for k,label in labels.items():
            r=next(x for x in rows if x['checkpoint']==j and x['lower']==1 and x['metric']==k)
            a,b=('mean_I','mean_S') if k=='hit' else ('med_I','med_S')
            f.write(f"{label} & {r[a]:.1f} & {r[b]:.1f} & "+r"$"+f"{r['mean_delta']:+.1f}"+r"\,["+f"{r['lo']:.1f},{r['hi']:.1f}"+r"]$\\"+"\n")
