"""Prepare rigid-body poses and rerender saved joint positions in the local SWM environment."""
from horizon.layout import B,load
import numpy as np
from pathlib import Path
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
root=Path(__file__).resolve().parents[1]
data={}
def seq(rec,i):
    return rec['state'][i,rec['active'][i].astype(bool)]
def eligible(env):
    for s in range(42,45) if env=='cube' else range(1,4):
        q=load(B/f'cache/{env}/{s}.npz')
        a,b=[load(B/f'runs/{env}/30/{m}/{s}.npz') for m in ('cem','project')]
        for t in (a,b):np.testing.assert_array_equal(q['rows'],t['rows'])
        for i in np.flatnonzero(b['hit'].astype(bool)&(~a['hit'].astype(bool))):
            yield s,i,q,seq(a,i),seq(b,i)
def norm(x):return np.linalg.norm(x,axis=-1)
def cube():
    candidates=list(eligible('cube'))
    assert len(candidates)==33
    env=CubeEnv(env_type='single',ob_type='states',multiview=False,width=448,height=448,
                visualize_info=False,terminate_at_goal=True)
    env.reset(seed=42)
    for j in [0,1]:
        def score(row):
            s,i,q,x,y=row
            d=q['goal_qpos'][i,-7:-4]-q['qpos'][i,-7:-4]
            return (d[2] if j==0 else -d[2])+norm(d[:2])*.50+min(norm(x[-1,-7:-4]-q['goal_qpos'][i,-7:-4]),.24)
        s,i,q,x,y=max(candidates,key=score)
        goal=q['goal_qpos'][i];start=q['qpos'][i]
        np.testing.assert_allclose(goal[-7:-4],q['goal_privileged_block_0_pos'][i],atol=1e-4)
        assert norm(y[-1,-7:-4]-goal[-7:-4])<=.04 and norm(x[-1,-7:-4]-goal[-7:-4])>.04
        env.set_target_pos(0,goal[-7:-4],goal[-4:])
        def draw(pos):
            env.set_state(pos,np.zeros(20))
            return np.array(env.render())
        tag='cube'+str(j)
        data[tag+'_images']=np.stack([draw(pos) for pos in [start,goal,x[-1],y[-1]]])
        data[tag+'_id']=np.array([s,i,q['rows'][i],len(x),len(y)])
        data[tag+'_dist']=np.array([norm(x[-1,-7:-4]-goal[-7:-4]),norm(y[-1,-7:-4]-goal[-7:-4])])
        print(tag,data[tag+'_id'],data[tag+'_dist'],start[-7:-4],goal[-7:-4],flush=True)
    env.close()
def nav():
    candidates=list(eligible('tworooms'))
    assert len(candidates)==92
    for j in [0,1]:
        def score(row):
            s,i,q,x,y=row
            g=q['goal_pos_agent'][i];o=q['pos_agent'][i]
            return min(abs(g[0]-112),abs(o[0]-112))+.5*norm(x[-1]-g)+.25*norm(o-g)
        s,i,q,x,y=max([v for v in candidates if (v[2]['pos_agent'][v[1],0]<112)==bool(j) and
                 (v[2]['pos_agent'][v[1],0]-112)*(v[2]['goal_pos_agent'][v[1],0]-112)<0],key=score)
        tag='nav'+str(j)
        data[tag+'_id']=np.array([s,i,q['rows'][i],len(x),len(y)])
        data[tag+'_x']=np.vstack([q['pos_agent'][i],x])
        data[tag+'_y']=np.vstack([q['pos_agent'][i],y])
        data[tag+'_g']=q['goal_pos_agent'][i]
        print(tag,data[tag+'_id'],data[tag+'_x'][0],data[tag+'_g'],y[abs(y[:,0]-112)<5].mean(0))
def hold():
    base=B.parent/'resolve/fresh'
    q=load(base/'pusht/task.npz');g=q['goal'].astype(float)
    outcomes=[];cases=[]
    for k,m in [('standard','distance'),('neural','neural')]:
        folder=base/'2918571'/k
        x=load(folder/(m+'.npz'))['state']
        z=np.stack([q['obs'][:,2]]+[load(folder/f'{s}.npz')['state'][:,0] for s in (1,2,3)]+[x[:,0]],1)
        cases.append(z)
        err=x-g[:,None]
        angle=abs((err[...,4]+np.pi)%(2*np.pi)-np.pi).max(1)
        outcomes.append((angle<np.pi/9)&(norm(err[...,:4]).max(1)<20))
    for k,ok in enumerate([outcomes[1]&~outcomes[0],outcomes[0]&~outcomes[1]]):
        ids=np.flatnonzero(ok)
        assert len(ids)==[176,46][k]
        i=ids[np.argsort(norm(g[ids,2:4]-q['obs'][ids,2,2:4]))[len(ids)//2]]
        tag='hold'+str(k)
        data[tag+'_id']=[i,int(q['episode'][i])]
        data[tag+'_g']=g[i,:5]
        data[tag+'_x']=cases[0][i,:,:5]
        data[tag+'_y']=cases[1][i,:,:5]
        print(tag,data[tag+'_id'])
if __name__=='__main__':
    hold();nav();cube()
    np.savez_compressed(root/'data/domains.npz',**data)
