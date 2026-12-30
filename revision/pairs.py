"""Build matched, replay-checked histories and an exhaustive finite set of plans."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import root
from revision.data import ROOT, SCALE, ACTION_DIM
from ti_jepa.envs.registry import get_env_spec
from ti_jepa.eval.env_utils import oracle_dynamics_batch

N = 256
H = 4
OPEN = 8
PLANS = 65
PAIR_SEED = 81237
DT = {name: (.04 if name == "reacher" else 1.) for name in SCALE}


def sample(name, rng):
    direction = rng.uniform(-np.pi, np.pi)
    if name == "inertia_ball":
        return rng.uniform(.30,.70,2), rng.uniform(.035,.095)*np.array([np.cos(direction),np.sin(direction)])
    if name == "pendulum":
        return np.array([direction]), rng.uniform(.10,.28,1)*rng.choice([-1.,1.])
    if name == "cartpole":
        return rng.uniform([-.4,-.32],[.4,.32]), rng.uniform(.12,.38,2)*rng.choice([-1.,1.],2)
    return np.array([direction,rng.uniform(-2.,2.)]), rng.uniform(.8,2.3,2)*rng.choice([-1.,1.],2)


def state(name, env, raw):
    q,v = np.split(raw,2)
    if name == "reacher":
        env.set_raw(raw)
    elif name == "inertia_ball":
        env.set_state(q,v)
    elif name == "pendulum":
        env.set_raw_state(q[0],v[0])
    else:
        env.set_raw_state(q[0],v[0],q[1],v[1])


def raw_state(name, env):
    if name == "reacher":
        return env.raw()
    if name == "inertia_ball":
        return np.concatenate(env.get_state())
    if name == "pendulum":
        return np.array(env.get_raw_state())
    return np.array(env.get_raw_state())[[0,2,1,3]]


def previous(name, env, now):
    """Invert one simulated transition. For damped Reacher solve for a bounded
    holding torque with v_prev=v_now to avoid backwards amplification."""
    q,v = np.split(now,2)
    act = np.zeros(ACTION_DIM[name])
    if name == "inertia_ball":
        prev = np.r_[q-v,v]
    elif name == "pendulum":
        prev = np.r_[q-v,v + env.cfg.gravity*np.sin(q-v)]
    elif name == "cartpole":
        # Invert each symplectic Euler substep away from impacts.
        h = env.cfg.dt/env.cfg.n_substeps
        for _ in range(env.cfg.n_substeps):
            q = q-h*v
            w = v.copy()
            for _ in range(9):
                env.theta, env.theta_dot = q[1], w[1]
                w = v - h*np.array(env._accel(0.))
            v = w
            if abs(q[0]) >= env.cfg.x_range:
                raise ValueError("history hits wall")
        prev = np.r_[q,v]
    else:
        def residual(x):
            env.set_raw(np.r_[x[:2],v])
            env.advance(x[2:])
            return env.raw()-now
        sol = root(residual, np.r_[q-DT[name]*v, .2*v])
        if not sol.success or np.abs(sol.x[2:]).max() > 1:
            raise ValueError("unrealizable history")
        prev, act = np.r_[sol.x[:2],v], sol.x[2:]
    return prev, act


def history(name, env, now):
    mid, a1 = previous(name, env, now)
    init, a0 = previous(name, env, mid)
    state(name,env,init)
    frames = [env.render(),env.step(a0),env.step(a1)]
    err = np.abs(raw_state(name,env)-now).max()
    if err > 1.e-6:
        raise ValueError("replay mismatch")
    state(name,env,now)
    if not np.array_equal(env.render(),frames[-1]):
        raise ValueError("pixel mismatch")
    return np.stack(frames),np.stack([a0,a1]),init,err


def plan_bank(name, rng):
    shape = ((PLANS-1)//2,H,ACTION_DIM[name])
    a = rng.uniform(-1.,1.,shape)
    a[::2,1:] = 0.
    return np.concatenate([np.zeros_like(a[:1]),a,-a]).astype(np.float32)


def outcomes(name, env, raw, acts):
    state(name,env,raw)
    q,v = env.get_state()
    if name != "reacher":
        qh,vh = oracle_dynamics_batch(name,env.cfg,q,v,acts)
    else:
        end = []
        for seq in acts:
            env.set_raw(raw)
            for a in seq:
                env.advance(a)
            end.append(env.get_state())
        qh,vh = map(np.stack,zip(*end))
    state(name,env,raw)
    traj = []
    for _ in range(OPEN):
        if name == "reacher":
            env.advance(np.zeros(2))
        else:
            env.step(np.zeros(ACTION_DIM[name]))
        traj.append(env.get_state()[0])
    np.testing.assert_allclose(qh[0],traj[H-1],atol=2e-5)
    return np.stack(traj), qh, vh


def generate(name):
    if name == "reacher":
        from revision.reacher import Reacher
        env = Reacher()
    else:
        env = get_env_spec(name).env_cls()
    rng = np.random.default_rng(PAIR_SEED)
    cases, rejected = [],0
    while len(cases) < N:
        q,v = sample(name,rng)
        raw = np.stack([np.r_[q,v],np.r_[q,-v]])
        try:
            ctx,past,initial,error = map(np.stack,zip(*(history(name,env,r) for r in raw)))
        except ValueError:
            rejected += 1
            if rejected > 2*N:
                raise
            continue
        assert np.array_equal(ctx[0,-1],ctx[1,-1])
        state(name,env,raw[0])
        goal = env.get_state()[0]
        a = plan_bank(name,rng)
        zero,pos,vel = map(np.stack,zip(*(outcomes(name,env,r,a*SCALE[name]) for r in raw)))
        cases.append(dict(ctx=ctx, past=past, initial=initial, replay_error=error, raw=raw,
                          actions=a, zero=zero, goal=goal, final=pos, speed=vel))
    arrays = {key:np.stack([c[key] for c in cases]) for key in cases[0]}
    if name == "reacher":
        env.r.close()
    np.savez(ROOT / "cache" / name / "pairs.npz", **arrays, rejected=rejected)
    print(name, len(cases), "rejected", rejected, "max replay error", arrays["replay_error"].max(),flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(generate, SCALE))
