"""Recover LeWM episode/row choice from the unmodified HDF5 index columns."""

from pathlib import Path
import h5py, hdf5plugin, numpy as np
from confirm.corpus import source
from concurrent.futures import ProcessPoolExecutor

R = Path(__file__).resolve().parent


def build(e):
    with h5py.File(source(e), "r", rdcc_nbytes=256 * 2**20) as f:
        off = f["ep_offset"][:].astype(int)
        lens = f["ep_len"][:].astype(int)
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].astype(int)
        step = f["step_idx"][:].astype(int)
        assert np.array_equal(step + off[ep], np.arange(len(ep))) and np.array_equal(
            lens, np.bincount(ep)
        )
        valid = np.where(step <= lens[ep] - 26)[0]
        actions = f["action"][:]
        x = actions[np.isfinite(actions).all(1)].astype(float)
        group = np.arange(len(off))
        if e == "pusht":
            _, group = np.unique(f["state"][:][off], axis=0, return_inverse=True)
            group = group.flatten()
            assert len(np.unique(group)) == 185
        if e == "tworooms":
            assert np.array_equal(f["proprio"][:], f["pos_agent"][:])
        for seed in range(42, 52):
            rows = np.sort(
                valid[np.random.default_rng(seed).choice(len(valid) - 1, size=50, replace=False)]
            )
            assert (ep[rows + 25] == ep[rows]).all()
            folder = R / "cache" / e
            folder.mkdir(exist_ok=True)
            extra = {}
            keys = {
                "pusht": ["state"],
                "tworooms": ["pos_agent"],
                "reacher": ["qpos", "qvel"],
                "cube": ["qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat"],
            }[e]
            for k in keys:
                d = f[k][:]
                extra[k] = d[rows]
                extra["goal_" + k] = d[rows + 25]
            np.savez(
                folder / f"{seed}.npz",
                rows=rows,
                ep=ep[rows],
                steps=step[rows],
                group=group[ep[rows]],
                mu=x.mean(0),
                sd=x.std(0),
                eligible=len(valid),
                **extra,
            )
        np.savez(folder / "meta.npz", off=off, lens=lens, group=group)
        print(e, len(valid), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build, ["pusht", "tworooms", "reacher", "cube"]))
