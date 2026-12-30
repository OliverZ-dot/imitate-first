"""Align selected real episodes by both parquet indices and AV1 presentation timestamps."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import time,os
import av,pyarrow.parquet as pq,pyarrow as pa
from PIL import Image
BASE=Path(__file__).resolve().parent/"long_real"
LOCAL=BASE.parent.parent/"confirm/real/cache"
CACHE=BASE/"cache"
CAM="observation.images.topdown_left"
def select():
    meta=pq.read_table(LOCAL/"meta/episodes/chunk-000/file-000.parquet")
    ep=np.asarray(meta["episode_index"])
    assert np.array_equal(ep,np.arange(500))
    length=np.asarray(meta["length"])
    assert len(set(meta["layout"].to_pylist()))==500
    rng=np.random.default_rng(951236)
    old=np.load(BASE.parent/'real/task.npz')['frame']
    cut=np.stack([np.sort(rng.choice(np.setdiff1d(np.arange(60,n-60),prev),32,replace=False)) for n,prev in zip(length,old)])
    pick=cut+np.asarray(meta["dataset_from_index"])[:,None]
    ids=np.asarray(meta["videos/"+CAM+"/file_index"])
    vstart=np.rint(np.asarray(meta["videos/"+CAM+"/from_timestamp"])*30).astype(int)
    vend=np.rint(np.asarray(meta["videos/"+CAM+"/to_timestamp"])*30).astype(int)
    assert np.array_equal(vend-vstart,length)
    fam=np.int64([int(x[-2:]) for x in meta["task_family"].to_pylist()])
    split=np.full((2,len(ep)),-1)
    for k,g in enumerate(np.unique(fam)):
        g_idx=np.flatnonzero(fam==g)
        assert len(g_idx)==50
        split[0,rng.permutation(g_idx)]=np.repeat([0,1,2],[35,5,10])
        split[1,g_idx]=0 if k<7 else 1 if k==7 else 2
    split=np.load(LOCAL.parent/"task.npz")["split"]
    store=dict(ep=ep,family=fam,video=ids,length=length,frame=cut,pts=cut+vstart[:,None],split=split)
    tables=pa.concat_tables([pq.read_table(path) for path in sorted((LOCAL/"data/chunk-000").glob("*.parquet"))])
    assert len(tables)==677777
    rows=pick[:,:,None]+np.arange(-60,61)
    assert (np.asarray(tables["episode_index"])[rows]==ep[:,None,None]).all()
    np.testing.assert_array_equal(np.asarray(tables["index"])[rows],rows)
    np.testing.assert_array_equal(np.asarray(tables["frame_index"])[rows],cut[:,:,None]+np.arange(-60,61))
    np.testing.assert_allclose(np.asarray(tables["timestamp"])[rows]*30,cut[:,:,None]+np.arange(-60,61),atol=.005)
    axes=np.r_[0:6,7:13]
    for key,name in [("observation.velocity","v"),("observation.state","x"),("action","u")]:
        z=tables[key].combine_chunks().values.to_numpy().reshape(-1,14)
        select=rows[:,:,5:-1:6] if name=="u" else rows[:,:,::6]
        store[name]=z[select][...,axes]
        if name=='u':store['recent']=z[rows[:,:,50:60]][...,axes]
        assert store[name].shape==(500,32,20 if name=='u' else 21,12)
        assert np.isfinite(store[name]).all()
    np.savez(BASE/"task.npz",**store)
    path=CACHE/"frames.npy"
    if not path.exists():np.lib.format.open_memmap(path,mode="w+",shape=(500,32,5,224,224,3),dtype=np.uint8)
    return [(i,np.flatnonzero(ids==i),store["pts"][ids==i],int(vend[ids==i].max())) for i in range(27)]
def decode(job):
    video,ep,pts,n=job
    path=LOCAL/"videos"/CAM/"chunk-000"/f"file-{video:03d}.mp4"
    flag=CACHE/f"decoded-{video}"
    if flag.exists():return video
    while not path.exists():
        if time.time()>float(os.getenv("STOP_EPOCH","inf")):raise TimeoutError(video)
        time.sleep(5)
    ix=pts[:,:,None]+np.array([-60,-30,0,30,60])
    needed,undo=np.unique(ix,return_inverse=True)
    undo=undo.reshape(ix.shape)
    frames=np.empty((len(needed),224,224,3),np.uint8)
    count=0
    target=set(needed.tolist())
    with av.open(str(path)) as f:
        st=f.streams.video[0]
        st.thread_count=3
        assert st.average_rate==30 and st.frames==n,(video,n,st.frames)
        for i,x in enumerate(f.decode(st)):
            assert abs(x.time*30-i)<.001,(video,i,x.time)
            if i in target:
                assert needed[count]==i
                frames[count]=np.asarray(x.to_image().resize((224,224),Image.Resampling.BILINEAR))
                count+=1
    assert i==n-1 and count==len(needed)
    mem=np.load(CACHE/"frames.npy",mmap_mode="r+")
    mem[ep]=frames[undo]
    del mem
    flag.write_text(str(n))
    return video
if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    work=select()
    with ProcessPoolExecutor(12) as pool:
        for item in pool.map(decode,work):print(item,time.ctime(),flush=True)
    (CACHE/"ready").touch()
