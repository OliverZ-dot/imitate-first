from pathlib import Path
import os, sys, random
import h5py, hdf5plugin, numpy as np
import torch
import stable_worldmodel as swm
import yaml

R = Path(__file__).resolve().parent
BASE = R / "vendor/swm/scripts/plan/config"
ENV = {"pusht": "pusht", "tworooms": "tworoom", "cube": "cube", "reacher": "reacher"}


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def save(p, **data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".temp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(p)


def conf(e):
    cfg = yaml.safe_load((BASE / (ENV[e] + ".yaml")).read_text())
    args = cfg["world"]
    args.pop("num_envs")
    args.pop("max_episode_steps")
    return args, cfg["eval"]["callables"]


def task(e, s):
    return load(R / f"cache/{e}/{s}.npz")


def source(e):
    return R.parent / (
        "revision/cache/official_tworooms/tworoom.h5"
        if e == "tworooms"
        else f"confirm/cache/{e}/official.h5"
    )


class Endpoints:
    """HDF5 adapter for World.evaluate. The official evaluator reads the first and last rows only.
    Return exactly these two rows, including their RGB. Disable world video export."""

    def __init__(self, e, t):
        self.e = e
        self.t = t
        self.column_names = ["pixels"] + [k[5:] for k in t if k.startswith("goal_")]

    def load_chunk(self, ep, start, end):
        t = self.t
        np.testing.assert_array_equal(ep, t["ep"])
        np.testing.assert_array_equal(start, t["steps"])
        off = int(t.get("offset", 25))
        np.testing.assert_array_equal(end, start + off + 1)
        file = (
            R
            / "cache"
            / self.e
            / (
                ("img" if off == 25 else "long")
                + str(int(t["rows"][0]))
                + "-"
                + str(len(start))
                + ".npy"
            )
        )
        if not file.exists():
            with h5py.File(source(self.e), "r", rdcc_nbytes=128 * 2**20) as f:
                frames = np.stack([np.stack([f["pixels"][k], f["pixels"][k + off]]) for k in t["rows"]])
                for k in self.column_names[1:]:
                    np.testing.assert_array_equal(f[k][t["rows"]], t[k])
                    np.testing.assert_array_equal(f[k][t["rows"] + off], t["goal_" + k])
            tmp = file.with_suffix(f".{os.getpid()}.npy")
            np.save(tmp, frames)
            tmp.replace(file)
        frames = np.load(file)
        chunks = [
            dict(
                pixels=torch.from_numpy(x).permute(0, 3, 1, 2),
                **{k: np.stack([t[k][j], t["goal_" + k][j]]) for k in self.column_names[1:]},
            )
            for j, x in enumerate(frames)
        ]
        if os.environ.get("SWM_PRE_RESET") == "zero" and self.e == "pusht":
            for q in chunks:
                q["seed"] = np.zeros(2, dtype=np.int64)
            self.column_names.append("seed")
        return chunks


def evaluate(e, s, p, n=50):
    t = task(e, s)
    t = {k: (v[:n] if v.shape[:1] == (50,) else v) for k, v in t.items()}
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    args, calls = conf(e)
    cap = int(t.get("cap", 50))
    world = swm.World(num_envs=n, image_shape=(224, 224), max_episode_steps=cap * 2, **args)
    world.set_policy(p)
    trace = []
    orig = world.envs.step

    def record(act, mask=None):
        ready = np.ones(n, bool) if mask is None else mask.copy()
        assert np.isfinite(act[ready]).all()
        out = orig(act, mask=mask)
        extra = out[-1]
        state = next(
            (
                extra[k].copy().reshape(n, -1)
                for k in ["state", "pos_agent", "qpos", "privileged_block_0_pos"]
                if k in extra
            ),
            np.zeros((n, 0)),
        )
        trace.append((act.copy(), ready, out[2].copy(), out[1].copy(), state))
        return out

    world.envs.step = record
    try:
        stats = world.evaluate(
            dataset=Endpoints(e, t),
            episodes_idx=t["ep"].tolist(),
            start_steps=t["steps"].tolist(),
            goal_offset=int(t.get("offset", 25)),
            eval_budget=cap,
            callables=calls,
            video=None,
        )
        y = {
            k: np.stack(v, 1)
            for k, v in zip(["actions", "active", "term", "reward", "state"], zip(*trace))
        }
        hit = stats["episode_successes"]
        np.testing.assert_array_equal(hit, (y["active"] & y["term"]).any(1))
        print(
            e,
            s,
            "success",
            stats["success_rate"],
            "steps",
            y["active"].sum(),
            "states",
            y["state"].shape,
            flush=True,
        )
        return dict(**y, hit=hit, rows=t["rows"])
    finally:
        world.close()


class Zero:
    def set_env(self, w):
        self.w = w

    def get_action(self, info):
        return np.zeros(self.w.action_space.shape, dtype=np.float32)


if __name__ == "__main__":
    import traceback

    for e in ENV:
        try:
            evaluate(e, 42, Zero(), 2)
        except Exception:
            traceback.print_exc()
