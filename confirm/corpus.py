"""Build blocked samples for the released checkpoints. Only episode-disjoint downstream fits."""
import numpy as np
import h5py,hdf5plugin
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time,sys,json,os
ROOT=Path(__file__).resolve().parent
TIMES=np.array([0,2,5,6,8,9,10,15,20])
def source(name):
    if name=="tworooms":return ROOT.parent/"revision/cache/official_tworooms/tworoom.h5"
    return ROOT/"cache"/name/"official.h5"

def extract(task):
    name,order,starts=task
    base=ROOT/"cache"/("data_"+name)
    img=np.load(base/"frames.npy",mmap_mode="r+")
    with h5py.File(source(name),"r",rdcc_nbytes=96*1024**2) as f:
        pix=f["pixels"]
        for j,start in zip(order,starts):
            img[j]=pix[int(start):int(start)+21][TIMES]
    return len(starts)

def build(name):
    base=ROOT/"cache"/("data_"+name)
    base.mkdir(exist_ok=True)
    rng=np.random.default_rng(772250)
    with h5py.File(source(name),"r") as f:
        lengths,offsets=[f[k][:].astype("int64") for k in ("ep_len","ep_offset")]
        eligible=np.flatnonzero(lengths>=22)
        order=rng.permutation(eligible)[:4800]
        groups=np.arange(len(lengths))
        family_order=order
        if name=="pusht":
            initial=f["state"][:][offsets]
            _,groups,n=np.unique(initial,axis=0,return_counts=True,return_inverse=True)
            assert len(n)==185 and np.all(n==101)
            groups=groups.reshape(-1)
            family_order=rng.permutation(len(n))
            order=np.concatenate([rng.choice(np.flatnonzero(groups==g),26,replace=False) for g in family_order])
        count=min(24,max(1,4800//len(order)))
        episodes=[]
        starts=[]
        for i in order:
            # 'action' on row j describes the transition departing from row j.
            j=np.arange(lengths[i]-21)
            pick=rng.choice(j,size=min(len(j),count),replace=False)+offsets[i]
            starts.extend(pick)
            episodes.extend([i]*len(pick))
        episodes=np.array(episodes)
        starts=np.array(starts)
        ix=starts[:,None]+TIMES
        action=f["action"][:].astype("float32")
        pixels=f["pixels"]
        assert pixels.shape[-1]==3 and pixels.dtype==np.uint8
        ids=f["ep_idx" if "ep_idx" in f else "episode_idx"][:][ix]
        assert np.all(ids==ids[:,:1])
        assert np.array_equal(ids[:,0],episodes) or len(np.unique(ids[:,0]))==len(order)
        info=dict(episode=groups[episodes],raw_episode=episodes,index=ix,time=TIMES,order=family_order,actions=action[starts[:,None]+np.arange(20)],
                  mu=np.nanmean(action.astype(float),axis=0),sigma=np.nanstd(action.astype(float),axis=0,ddof=1))
        keys={"pusht":["state","vel_agent","pos_agent","pos_block","proprio"],
              "reacher":["qpos","qvel","finger_pos","state","observation","joint_angles"],
              "cube":["proprio_joint_pos","proprio_joint_vel","privileged_block_0_pos","privileged_block_0_quat","qvel","qpos","state","observation"],
              "tworooms":["pos_agent","proprio"]}[name]
        for k in keys:
            if k in f:
                # Some metadata arrays are large, read contiguous groups when necessary.
                if f[k].size<200_000_000:
                    info[k]=f[k][:][ix]
                else:info[k]=np.stack([f[k][s:s+21][TIMES] for s in starts])
        good=np.all(np.isfinite(info["actions"]),axis=(1,2))
        print(name,"shape",pixels.shape,"episodes",len(order),"clips",len(episodes),"finite actions",good.sum(),
              "stats",info["mu"],info["sigma"],"keys",list(info),flush=True)
        np.savez(base/"index.npz",**info)
        shape=(len(starts),len(TIMES),*pixels.shape[1:])
        img=np.lib.format.open_memmap(base/"frames.npy",mode="w+",shape=shape,dtype=np.uint8)
        del img
    split=np.array_split(np.argsort(starts),96)
    with ProcessPoolExecutor(12) as pool:
        total=0
        for i,n in enumerate(pool.map(extract,[(name,s,starts[s]) for s in split])):
            total+=n
            if i%12==11:print(name,total,time.ctime(),flush=True)
    assert total==len(starts)
    (base/"ready").write_text(json.dumps({"episodes":len(order),"clips":total,"shape":shape}))
if __name__=="__main__":
    todo=sys.argv[1:] or ["tworooms","pusht","reacher","cube"]
    while todo:
        if time.time()>float(os.getenv("STOP_EPOCH","inf")):raise TimeoutError(todo)
        for name in list(todo):
            if not source(name).exists():continue
            if not (ROOT/"cache"/("data_"+name)/"ready").exists():build(name)
            todo.remove(name)
        if todo:time.sleep(30)
