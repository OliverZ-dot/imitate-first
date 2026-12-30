"""Frozen LeWM, native SWM world and solvers. Cache only identical RGB input passes."""

import time, sys, os, gc, hashlib, fcntl, traceback, json
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from benchmark.world import R, swm, task, evaluate, save, load
from confirm.frozen import Frozen
from benchmark.vendor.lewm.jepa import JEPA
from benchmark.vendor.lewm.module import ARPredictor, Embedder


class Cost:
    def __init__(self, e, net, device, arm, budget, scaler, seed):
        self.net = net
        self.e = e
        self.arm = arm
        self.budget = budget
        self.s = seed
        self.dev = device
        self.mu = torch.tensor(scaler.mean_, device=device, dtype=torch.float32)
        self.sd = torch.tensor(scaler.scale_, device=device, dtype=torch.float32)
        self.calls = 0
        self.checks = []
        self.ns = 0
        self.box = arm.startswith("box_") or arm == "iwide"
        self.lower = (-1.0 - self.mu) / self.sd
        self.upper = (1.0 - self.mu) / self.sd
        self.change = None
        if arm not in ("cem", "icem", "mppi", "box_cem", "iwide"):
            from benchmark.shift import Update

            self.change = Update(self)

    def get_cost(self, info, u):
        b, p, l, d = u.shape
        assert l == 5 and d == len(self.mu) * 5
        if self.box:
            u.view(b, p, 25, -1).clamp_(self.lower, self.upper)
        if self.change is not None:
            self.change(info, u, self.calls % self.budget)
        if self.box:
            u.view(b, p, 25, -1).clamp_(self.lower, self.upper)
        self.calls += 1
        self.ns += b * p * l
        z = info["z"].reshape(b * p, 1, -1)
        a = u.reshape(b * p, l, d)
        act = self.net.action_encoder(a)
        for k in range(l):
            y = self.net.predictor(z[:, -3:], act[:, max(0, k - 2) : k + 1])
            y = self.net.pred_proj(y.reshape(-1, 192)).reshape(b * p, -1, 192)[:, -1:]
            z = torch.cat((z, y), 1)
        diff = y.reshape(b, p, -1) - info["g"]
        if self.change is not None and self.change.metric:
            diff = diff @ self.change.P[info["id"][:, 0]]
        val = diff.square().sum(2)
        if self.calls == 1:
            y0 = self.net.action_encoder(a[:, :1])
            self.checks.append((y0 - act[:, :1]).abs().max().item())
        return val


class Visual(swm.policy.WorldModelPolicy):
    def __init__(self, c, solver, scaler):
        super().__init__(
            solver,
            swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5),
            process={"action": scaler},
        )
        self.c = c
        self.i = 0
        self.enc = []
        self.digest = []

    def get_action(self, info, **kwargs):
        out = super().get_action(info, **kwargs)
        return np.clip(out, -1, 1) if self.c.box else out

    def set_env(self, w):
        super().set_env(w)
        if self.c.arm == "iwide":
            self.solver._action_low = self.c.lower.repeat(5)
            self.solver._action_high = self.c.upper.repeat(5)

    def _prepare_info(self, info):
        n = len(info["pixels"])
        ret = {"terminated": np.asarray(info.get("terminated", np.zeros(n))).reshape(n)}
        if self.i % 25 == 0:
            x = np.stack([info["pixels"][:, -1], info["goal"][:, -1]], 1)
            assert x.shape == (n, 2, 224, 224, 3)
            self.digest.append(hashlib.sha256(x.tobytes()).hexdigest())
            # Neither the simulator states nor row IDs are passed into get_cost.
            from benchmark.visual import exact

            z = exact(self.c.net, x, self.c.dev)
            self.enc.append(z.cpu().numpy())
            ret.update(z=z[:, 0], g=z[:, 1], id=torch.arange(n, device=self.c.dev))
            if self.c.change is not None:
                self.c.change.prepare(z)
            print(
                "planning",
                self.i,
                n,
                int((~ret["terminated"].astype(bool)).sum()),
                time.ctime(),
                flush=True,
            )
        self.i += 1
        return ret


def make(e, dev):
    net = Frozen(e).to(dev).eval().requires_grad_(False)
    pred = ARPredictor(
        num_frames=3,
        depth=6,
        heads=16,
        mlp_dim=2048,
        input_dim=192,
        hidden_dim=192,
        output_dim=192,
        dim_head=64,
        dropout=0.1,
    )
    pred.load_state_dict(net.predictor.state_dict(), strict=True)
    net.predictor = pred.to(dev).eval().requires_grad_(False)
    enc = Embedder(input_dim=25 if e == "cube" else 10, emb_dim=192)
    enc.load_state_dict(net.action_encoder.state_dict(), strict=True)
    net.action_encoder = enc.to(dev).eval().requires_grad_(False)
    return net


def path(e, s, a, r):
    return (
        R
        / ("paired" if os.environ.get("SWM_PRE_RESET") == "zero" else "runs")
        / e
        / str(r)
        / a
        / f"{s}.npz"
    )


@torch.inference_mode()
def execute(e, seed, arm, r, dev, net, n=50):
    t = task(e, seed)
    scaler = StandardScaler()
    scaler.mean_ = t["mu"]
    scaler.scale_ = t["sd"]
    scaler.n_features_in_ = len(t["sd"])
    scaler.var_ = t["sd"] ** 2
    c = Cost(e, net, dev, arm, r, scaler, seed)
    typ = {
        "iwide": swm.planning.ICEMSolver,
        "icem": swm.planning.ICEMSolver,
        "mppi": swm.planning.MPPISolver,
    }.get(arm, swm.planning.CEMSolver)
    solver = typ(cost=c, batch_size=1, num_samples=300, n_steps=r, topk=30, seed=seed, device=dev)
    if c.change is not None:
        c.change.setup(solver)
    policy = Visual(c, solver, scaler)
    start = time.monotonic()
    y = evaluate(e, seed, policy, n)
    calls = int(y["active"][:, ::25].sum())
    assert c.ns == calls * 300 * 5 * r, (calls, c.ns)
    print("finished", arm, e, seed, c.ns, time.monotonic() - start, flush=True)
    return dict(
        **y,
        sha=net.checksum,
        emb=np.stack(policy.enc),
        digest=policy.digest,
        checks=c.checks,
        evals=c.ns,
        duration=time.monotonic() - start,
        budget=r,
        arm=arm,
        seed=seed,
        env=e,
    )


def main(slot, queue):
    dev = torch.device("cuda:" + slot)
    torch.cuda.set_device(dev)
    if queue in ("paired", "box", "ablate", "strictlong", "full"):
        os.environ["SWM_PRE_RESET"] = "zero"
    jobs = json.loads((R / (queue + ".json")).read_text())
    prev = None
    for e, s, a, r in jobs:
        dest = path(e, s, a, r)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            continue
        with dest.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            print(time.ctime(), e, s, a, r, slot, flush=True)
            if e != prev:
                net = make(e, dev)
                prev = e
            try:
                y = execute(e, s, a, r, dev, net)
                save(dest, **y)
            except Exception:
                traceback.print_exc()
                raise
            if e in ("cube", "reacher"):
                # Retire each GL context together with its worker after committing the npz.
                sys.stdout.flush()
                os.execv(sys.executable, [sys.executable, "-u", "-m", "benchmark.run", slot, queue])
            gc.collect()


if __name__ == "__main__":
    main(*sys.argv[1:])
