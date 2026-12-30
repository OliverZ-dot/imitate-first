"""Separate challenge excluding all episodes used for prior optimization or online data collection."""

from horizon.layout import *


def eligible():
    m = load(B / "cache/pusht/meta.npz")
    l = m["lens"]
    prior_val = np.random.default_rng(0).permutation(len(l))[: int(0.02 * len(l))]
    online = np.unique(np.concatenate([task(s, k)["ep"] for v in plan().values() for k, s in v]))
    tested = np.unique(
        np.concatenate(
            [task(s, k)["ep"] for s in [*range(1, 11), *range(401, 404)] for k in ("off", "far")]
        )
    )
    return np.setdiff1d(prior_val, np.union1d(online, tested))


def sample():
    m = load(B / "cache/pusht/meta.npz")
    pool = eligible()
    ep = np.repeat(np.arange(len(m["lens"])), m["lens"])
    steps = np.arange(len(ep)) - m["off"][ep]
    use = np.flatnonzero(np.isin(ep, pool) & (steps <= m["lens"][ep] - 51))
    rows = np.random.default_rng(345978).choice(use, 500, replace=False)
    for i, v in enumerate(rows.reshape(10, -1)):
        yield i + 501, np.sort(v)


def prepare():
    import h5py, hdf5plugin
    from concurrent.futures import ProcessPoolExecutor

    m = load(B / "cache/pusht/meta.npz")
    u = load(B / "cache/pusht/42.npz")
    with h5py.File(DATA, "r") as f:
        ep = f["episode_idx"][:].reshape(-1).astype(int)
        steps = f["step_idx"][:].reshape(-1).astype(int)
        state = f["state"][:]
    batch = list(sample())
    for s, r in batch:
        assert np.all(ep[r] == ep[r + 50])
        save(
            C / f"rows/50_{s}.npz",
            rows=r,
            ep=ep[r],
            steps=steps[r],
            group=m["group"][ep[r]],
            state=state[r],
            goal_state=state[r + 50],
            mu=u["mu"],
            sd=u["sd"],
            offset=np.array(50),
        )
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(frames, [(50, s, r) for s, r in batch]))
    all_ep = ep[np.concatenate([r for _, r in batch])]
    print(
        "eligible",
        len(eligible()),
        "unique episodes",
        len(set(all_ep)),
        "groups",
        len(set(m["group"][all_ep])),
    )


if __name__ == "__main__":
    prepare()
