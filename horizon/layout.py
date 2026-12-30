"""Data access and precommitted collection plan."""

from pathlib import Path
import os, sys, json, hashlib
import numpy as np

R = Path(__file__).parent.resolve()
B = R.parent / "benchmark"
DATA = R.parent / "confirm/cache/pusht/official.h5"
O = B / "cache/full"
A = R / "results"
C = R / "cache"
D = A / "pfi"
SPECS = {
    "off": (50, 100, 0),
    "p3": (50, 103, 3),
    "p10": (50, 110, 10),
    "cross": (50, 200, 0),
    "far": (75, 150, 0),
    "near": (25, 50, 0),
}


def plan():
    from horizon.vendor.scripts.run_rounds import ENVS

    nextid = 101
    stages = {}
    for r, conditions in ENVS["pusht"]["rounds"].items():
        stages[r] = []
        for spec, n in conditions:
            stages[r] += [(spec, i) for i in range(nextid, nextid + n)]
            nextid += n
    assert nextid == 311
    return stages


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def save(p, **d):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(p)


def task(s, spec):
    off, cap, _ = SPECS[spec]
    q = load(C / f"rows/{off}_{s}.npz")
    p = np.arange(len(q["rows"]))
    if spec == "cross":
        k = np.random.default_rng(s + 777).permutation(len(p))
        p[k] = np.roll(k, 1)
    assert spec != "cross" or np.all(p != np.arange(len(p)))
    q.update(cap=np.array(cap), perm=p, goal_state=q["goal_state"][p])
    return q


def samples():
    yield from [(spec, s) for jobs in plan().values() for spec, s in jobs]
    yield from [("off", s) for s in range(1, 11)]
    yield from [("far", s) for s in range(1, 11)]
    yield from [("near", s) for s in range(42, 52)]
    for s in range(401, 411):
        for spec in ["off", "far", "near"]:
            yield spec, s


def prep():
    import h5py, hdf5plugin
    from concurrent.futures import ProcessPoolExecutor

    m = load(B / "cache/pusht/meta.npz")
    off, lens, g = [m[k] for k in ("off", "lens", "group")]
    u = load(B / "cache/pusht/42.npz")
    with h5py.File(DATA, "r") as f:
        ep = f["episode_idx"][:].reshape(-1).astype(int)
        steps = f["step_idx"][:].reshape(-1).astype(int)
        state = f["state"][:]
    eligible = {k: np.flatnonzero(steps <= lens[ep] - k - 1) for k in [25, 50, 75]}
    todo = []
    for spec, s in samples():
        k = SPECS[spec][0]
        pool = eligible[k]
        row = np.sort(pool[np.random.default_rng(s).choice(len(pool) - 1, size=50, replace=False)])
        t = dict(
            rows=row,
            ep=ep[row],
            steps=steps[row],
            group=g[ep[row]],
            state=state[row],
            goal_state=state[row + k],
            mu=u["mu"],
            sd=u["sd"],
            offset=np.array(k),
        )
        if s <= 10 and k == 50 or 42 <= s <= 51:
            old = load(B / f"cache/pusht/{s}.npz")
            for j in ("rows", "state", "goal_state", "group"):
                np.testing.assert_array_equal(t[j], old[j])
        save(C / f"rows/{k}_{s}.npz", **t)
        todo.append((k, s, row))
    (C / "frames").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(6) as pool:
        for j, n in enumerate(pool.map(frames, todo, chunksize=1)):
            if j % 10 == 0:
                print(j + 1, n, flush=True)


def frames(args):
    import h5py, hdf5plugin

    k, s, row = args
    p = C / f"frames/{k}_{s}.npy"
    if not p.exists():
        with h5py.File(DATA, "r", rdcc_nbytes=128 * 2**20) as f:
            x = f["pixels"]
            frames = np.stack([np.stack([x[i], x[i + k]]) for i in row])
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, frames)
        tmp.replace(p)
    return p.name


if __name__ == "__main__":
    prep()
