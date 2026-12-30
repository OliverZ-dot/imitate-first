"""Audit the manuscript against a task-level ledger. No simulator or network required."""
from pathlib import Path
import itertools,csv,re
import numpy as np
root=Path(__file__).resolve().parents[1]
D=root/'data'
t=dict(np.load(D/'trials.npz'))
def table(name):
    with (D/(name+'.csv')).open() as f: return list(csv.DictReader(f))
def vals(k):
    a=t[k]
    return round(a[:,2].mean()*100,1),a[:,4].mean()
def paired(a,b):
    a,b=t[a],t[b]
    np.testing.assert_array_equal(a[:,:2],b[:,:2])
    z=a[:,2]-b[:,2]
    return int((z>0).sum()),int((z<0).sum())
def key(i,m,k):return f'P{i}-pi{i}-{m}-{k}-pair'
def number(x):
    return list(map(float,re.findall(r'\d+(?:\.\d+)?',x.replace(',',''))))
def script(k):
    return next((root/'main').glob(k+'*.tex')).read_text()
def tabrows(tex):
    return [s.split('&') for s in tex.splitlines() if '&' in s]
assert len(t)==56
assert sum(map(len,t.values()))==23800
mainrows=tabrows(script('05'))[-6:]
out=[]
for i in (0,9):
    direct=key(i,'bc',0);swap=f'swap{i}'
    assert paired(swap,direct)==((42,207) if i==0 else (95,105))
    a=t[direct];b=t[swap]
    assert np.sum(a[:,3]<=25)==(7 if i==0 else 9)
    assert np.sum(b[:,3]<=25)==(124 if i==0 else 204)
    for k,n in [('direct',direct),('switched',swap),('search',key(i,'pfi',30))]:
        for r in table('curve'):
            if int(r['round'])==i:
                actual=np.mean((t[n][:,2]==1)&(t[n][:,3]<=int(r['step'])))*100
                np.testing.assert_allclose(actual,float(r[k]))
    for m in ['pfi','splice','splice_proj']:
        row=mainrows.pop(0)
        for j,k in enumerate((3,30)):
            lab=key(i,m,k)
            expected=tuple(number(v)[0] for v in row[2+2*j:4+2*j])
            assert vals(lab)==expected,(lab,vals(lab),expected)
            out.append((lab,*vals(lab)))
    for k in (3,30):
        for m,ref in [('splice','pfi'),('splice_proj','splice')]:
            g,l=paired(key(i,m,k),key(i,ref,k))
            r=next(r for r in table('pairs') if r['label']==key(i,m,k) and r['reference']==key(i,ref,k) and r['spec']=='off' and r['subset']=='all')
            assert (g,l)==(int(r['gained']),int(r['lost']))
x=np.genfromtxt(D/'intervention.csv',delimiter=',',names=True)
a=x[x['checkpoint']==0]
np.testing.assert_array_equal(t[key(0,'bc',0)][:,1],a['row'])
np.testing.assert_array_equal(t[key(0,'bc',0)][:,2],a['hit_I'])
np.testing.assert_array_equal(t['swap0'][:,2],a['hit_S'])
b=a[a['cost_S']<a['cost_I']]
assert len(b)==380 and b['hit_I'].sum()-b['hit_S'].sum()==75
z=b[b['late']==1]
assert len(z)==263 and (z['path_px_I']<z['path_px_S']).sum()==232
assert [int(q.sum()) for q in np.array_split(z['hit_S'][z['path_px_S'].argsort()],4)]==[39,25,11,5]
assert paired(key(9,'splice_proj',3),key(9,'pfi',3))==(111,27)
assert paired('excluded_'+key(9,'splice_proj',30),'excluded_'+key(9,'pfi',30))==(65,38)
assert vals('excluded_'+key(9,'splice_proj',30))==(90.8,56430)
assert vals('excluded_'+key(9,'pfi',30))==(85.4,87390)
for k,c in [(3,53.1),(30,93.7)]:
    assert round(100*(1-vals(key(9,'splice_proj',3))[1]/vals(key(9,'pfi',k))[1]),1)==c
for label,v in [('basic',(61,16749)),('suffix',(59,11763)),('adaptive',(67,13500))]:
    assert vals(label)==v
    out.append((label,*v))
assert t['adaptive'][:,5].sum()==197 and paired('adaptive','basic')==(53,23)
assert paired('suffix','basic')==(78,88)
v=(t['adaptive'][:,2]-t['basic'][:,2]).reshape(5,2,50).mean(2)*100
means=[np.take_along_axis(v,np.array(i).reshape(5,2),axis=1).mean() for i in itertools.product((0,1),repeat=10)]
np.testing.assert_allclose(np.percentile(means,[2.5,97.5]),(3.6,8.4))
np.testing.assert_allclose(np.round(v.mean()+np.array([-1,1])*2.262157*v.std(ddof=1)/np.sqrt(10),1),(.7,11.3))
shortrows=tabrows(script('07'))[-9:]
for row,m in zip(shortrows,['icem','mppi','sfa','cem','project','lookup','combined','pfi','pfi_proj']):
    for j,k in enumerate((3,30)):
        lab=f'short_{m}_{k}'
        s=vals(lab)[0]
        assert s==number(row[1+j])[0] and round(t[lab][:50,2].mean()*100,1)==number(row[4+j])[0],lab
        out.append((lab,*vals(lab)))
assert paired('short_project_3','short_cem_3')==(155,20)
assert vals('short_combined_3')==(86.4,5661)
assert vals('short_cem_30')==(84.8,56700)
assert paired('cubeproject','cubecem')==(33,0) and t['cubecombined'][:,2].sum()==147
assert paired('navproject','navcem')==(92,1)
assert (t['reacherproject'][:,2]-t['reachercem'][:,2]).sum()==-40
assert sum(int(a['episodes']) for a in table('training'))==10500
assert sum(int(a['live_steps']) for a in table('training'))==884162
assert sum(int(a['replay_steps']) for a in table('training'))==8239275
assert len(re.findall(r'\\paragraph\{',script('02').split(r'\section{Related work}')[1].split(r'\section{')[0]))==3
print('Reconstructed rates and work from 23,800 execution records')
for n,s,w in out:print(f'{n:32} {s:5.1f}%  {w:9,.0f}')
print('All checks passed, including paired hits, cost subsets, cumulative curves, held episodes, and fresh-batch intervals.')
