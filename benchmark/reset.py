"""Quantify residual contacts in the official pre-reset, without using policy results."""

from benchmark.world import *
from stable_worldmodel.envs.pusht.env import PushT


def measure(e, seed):
    e.reset(seed=int(seed))
    v = np.asarray([*e.block.velocity, e.block.angular_velocity])
    return np.r_[
        e.agent.position.x, e.agent.position.y, e.block.position.x, e.block.position.y, e.block.angle, v
    ]


if __name__ == "__main__":
    env = PushT()
    vals = np.array([measure(env, i) for i in range(1000)])
    vals2 = np.array([measure(env, i) for i in range(1000)])
    np.testing.assert_array_equal(vals, vals2)
    print("nonzero residual motion", np.any(vals[:, 5:] != 0, axis=1).sum(), flush=True)
    print("first 3", vals[:3], flush=True)
    # Record the exact effect of the data-set overwrite from the same first row.
    t = task("pusht", 42)
    obs = []
    for seed in range(300):
        measure(env, seed)
        env._set_state(t["state"][0])
        env._set_goal_state(t["goal_state"][0])
        obs.append(env.step(np.zeros(2, dtype=np.float32))[0]["state"])
    obs = np.stack(obs)
    print("different observations", len(np.unique(obs, axis=0)), flush=True)
    save(R / "fits/reset.npz", states=vals, first=obs)
    env.close()
