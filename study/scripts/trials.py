"""Compact evaluation ledger from existing simulator records. Does not run a policy."""
from pathlib import Path
import numpy as np
from horizon.layout import A,B
out=Path(__file__).resolve().parents[1]/'data'
d={}
def block(name,records,t):
    rows=[]
    for seed,p in records:
        with np.load(p,allow_pickle=False) as z:
            active=z['active'].astype(bool)
            hit=z['hit'].astype(bool)
            assert np.all(hit==(z['term']&active).any(1)),p
            n=active.sum(1)
            assert np.array_equal(active,np.arange(active.shape[1])[None,:]<n[:,None])
            if t=='mix':
                calls=z['spent'].astype(int)
                cost=calls*4500
                choice=z['route'].astype(int)
            else:
                choice=np.zeros_like(n)
                solves=(n+24)//25
                if t=='short':
                    cost=solves*int(z['budget'])*1500
                    assert cost.sum()==int(z['evals'])
                elif 'bc-' in name or 'swap' in name:
                    cost=np.zeros_like(n)
                    if 'swap' in name:cost+=45000
                else:
                    calls=solves-int('splice' in name)
                    cost=calls*int(z['rounds'])*1500
                    assert calls.sum()==int(z['search_calls'])
            rows.append(np.column_stack([np.full_like(n,seed),z['rows'],hit,n,cost,choice]))
    d[name]=np.concatenate(rows).astype(np.int64)
for r in (0,9):
    for k in [3,30]:
        for m in ['pfi','splice','splice_proj']+(['bc'] if k==30 else []):
            name=f'P{r}-pi{r}-{m}-{0 if m=="bc" else k}-pair'
            block(name,[(s,A/f'eval/{name}/off/{s}.npz') for s in range(1,11)],'main')
            if k==30 and (m!='splice' or r==0):
                block('excluded_'+name,[(s,A/f'eval/{name}/off/{s}.npz') for s in range(501,511)],'main')
    block(f'swap{r}',[(s,A/f'matched/{r}/{s}.npz') for s in range(1,11)],'main')
for k in [3,30]:
    for m in ['cem','project','lookup','combined','pfi','pfi_proj','mppi','icem','sfa']:
        block(f'short_{m}_{k}',[(s,B/f'runs/pusht/{k}/{m}/{s}.npz') for s in range(42,52)],'short')
for m in ['adaptive','suffix','basic']:
    items=[]
    for s in range(601,611):
        spec=['off','p3','p10','cross','far'][(s-601)//2]
        items.append((s,A/f'routing/{m}/{spec}/{s}.npz'))
    block(m,items,'mix')
for m in ['cem','project','combined']:
    for env in ['cube','reacher','tworooms']:
        block(env+m,[(s,B/f'runs/{env}/30/{m}/{s}.npz') for s in range(42,45)],'short')
    block('nav'+m,[(s,B/f'runs/tworooms/30/{m}/{s}.npz') for s in range(1,4)],'short')
np.savez_compressed(out/'trials.npz',**d)
print('Ledger contains',len(d),'policies/cohorts and',sum(map(len,d.values())),'rows.')
