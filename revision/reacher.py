"""MuJoCo rollouts from the dm_control Reacher XML, with fresh random trajectories."""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from revision.data import DATA_SEED, ROOT, FRAMES, TRAIN, TEST, save

DT = .04


class Reacher:
    def __init__(self, size=64, repeat=2):
        import mujoco
        self.mj = mujoco
        xml = Path(os.environ.get("REACHER_XML", ROOT / "cache/site/dm_control/suite/reacher.xml"))
        self.m = m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(m)
        self.repeat = repeat
        assert np.isclose(m.opt.timestep, .02) and np.allclose(m.dof_damping, .01)
        m.geom("target").rgba[3] = 0
        m.vis.quality.shadowsize = 256
        self.r = mujoco.Renderer(m, height=size, width=size)
        self.finger = m.geom("finger").id
        self.jac = np.zeros((3,2))

    def set_raw(self, raw):
        self.mj.mj_resetData(self.m, self.d)
        self.d.qpos[:] = raw[:2]
        self.d.qvel[:] = raw[2:]
        self.mj.mj_forward(self.m, self.d)

    def raw(self):
        return np.r_[self.d.qpos, self.d.qvel]

    def get_state(self):
        self.mj.mj_jacGeom(self.m, self.d, self.jac, None, self.finger)
        return self.d.geom_xpos[self.finger,:2].copy(), self.jac[:2] @ self.d.qvel

    def render(self):
        self.r.update_scene(self.d, camera=0)
        return self.r.render()

    def advance(self, a):
        self.d.ctrl[:] = a
        self.mj.mj_step(self.m, self.d, nstep=self.repeat)
        # mj_step's derived Cartesian fields otherwise lag qpos by one substep.
        self.mj.mj_forward(self.m, self.d)

    def step(self, a):
        self.advance(a)
        return self.render()


def chunk(bounds):
    start, end = bounds
    env = Reacher()
    n = end-start
    frames = np.empty((n, FRAMES, 64,64,3), np.uint8)
    actions = np.empty((n,FRAMES-1,2), np.float32)
    pos = np.empty((n,FRAMES,2), np.float32)
    vel = np.empty_like(pos)
    raw = np.empty((n,FRAMES,4), np.float64)
    for j in range(n):
        rng = np.random.default_rng([DATA_SEED,start+j])
        env.set_raw(rng.uniform([-np.pi,-2.3,-2.,-2.], [np.pi,2.3,2.,2.]))
        actions[j] = rng.uniform(-1.,1.,(FRAMES-1,2))
        if (start+j)%2 == 0:
            actions[j,rng.random(FRAMES-1) > .3] = 0.
        for t in range(FRAMES):
            if t:
                env.advance(actions[j,t-1])
            raw[j,t] = env.raw()
            frames[j,t] = env.render()
            pos[j,t], vel[j,t] = env.get_state()
    env.r.close()
    return frames, actions, pos, vel, raw


def generate(workers):
    dest = ROOT / "cache/reacher"
    dest.mkdir(exist_ok=True, parents=True)
    bounds = [(i,min(TRAIN+TEST,i+50)) for i in range(0,TRAIN+TEST,50)]
    with ProcessPoolExecutor(workers) as pool:
        parts = []
        for i, part in enumerate(pool.map(chunk,bounds)):
            parts.append(part)
            print(i+1, "/",len(bounds),flush=True)
    frames, actions, pos, vel, raw = map(np.concatenate,zip(*parts))
    np.save(dest / "raw.npy", raw)
    save(dest,frames,actions,pos,vel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=28)
    generate(parser.parse_args().workers)
