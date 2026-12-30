"""Generate trajectories independently of model seeds. Physics labels are for scoring only."""
import argparse
from pathlib import Path
import numpy as np
from ti_jepa.envs.registry import get_env_spec

ROOT = Path(__file__).resolve().parent
FRAMES = 25
TRAIN = 2400
TEST = 400
DATA_SEED = 17129
SCALE = dict(inertia_ball=.035, pendulum=.12, cartpole=.35, reacher=1.)
ACTION_DIM = dict(inertia_ball=2, pendulum=1, cartpole=1, reacher=2)


def generate(name, output=None):
    spec = get_env_spec(name)
    env = spec.env_cls()
    rng = np.random.default_rng(DATA_SEED)
    dest = output or ROOT / "cache" / name
    dest.mkdir(exist_ok=True, parents=True)
    shape = (TRAIN + TEST, FRAMES)
    frames = np.empty(shape + (64, 64, 3), np.uint8)
    actions = np.empty((shape[0], FRAMES-1, spec.action_dim), np.float32)
    pos = np.empty(shape + (spec.pos_dim,), np.float32)
    vel = np.empty_like(pos)
    for i in range(shape[0]):
        frames[i, 0] = env.reset(rng)
        pos[i, 0], vel[i, 0] = env.get_state()
        # Include dense actions as well as the sparse coasting regime.
        p = spec.default_impulse_prob if i % 2 == 0 else 1.
        actions[i] = spec.action_seq_fn(rng, FRAMES-1, SCALE[name], p)
        for t, a in enumerate(actions[i]):
            frames[i, t+1] = env.step(a)
            pos[i, t+1], vel[i, t+1] = env.get_state()
    save(dest, frames, actions, pos, vel)


def save(dest, frames, actions, pos, vel):
    assert np.isfinite(pos).all() and np.isfinite(vel).all()
    for key, arr in dict(actions=actions, pos=pos, vel=vel, frames=frames).items():
        tmp = dest / (key + ".partial.npy")
        np.save(tmp, arr)
        tmp.replace(dest / (key + ".npy"))
    print(dest, frames.shape, actions.shape, pos.shape, flush=True)


def read(name, key):
    return np.load(ROOT / "cache" / name / (key + ".npy"), mmap_mode="c")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["inertia_ball", "pendulum", "cartpole"])
    generate(ap.parse_args().name)
