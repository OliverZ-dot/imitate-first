from benchmark.prep import *


def build_more(e, k, steps, seeds):
    with h5py.File(source(e), "r") as f:
        folder = R / "cache" / e
        meta = np.load(folder / "meta.npz")
        off, lens, group = [meta[x] for x in ["off", "lens", "group"]]
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].astype(int)
        step = f["step_idx"][:].astype(int)
        valid = np.where(step <= lens[ep] - k - 1)[0]
        stats = np.load(folder / "42.npz")
        key = "state" if e == "pusht" else "pos_agent"
        x = f[key][:]
        for seed in seeds:
            row = np.sort(valid[np.random.default_rng(seed).choice(len(valid) - 1, 50, replace=False)])
            assert np.array_equal(ep[row + k], ep[row])
            extra = {key: x[row], "goal_" + key: x[row + k]}
            np.savez(
                folder / f"{seed}.npz",
                rows=row,
                ep=ep[row],
                steps=step[row],
                group=group[ep[row]],
                mu=stats["mu"],
                sd=stats["sd"],
                eligible=len(valid),
                offset=k,
                cap=steps,
                **extra,
            )
        print(e, k, steps, len(valid))


if __name__ == "__main__":
    build_more("pusht", 50, 100, range(1, 11))
    build_more("tworooms", 100, 150, range(1, 4))
