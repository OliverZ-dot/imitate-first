"""Adapter for pinned Stable WorldModel. No simulator state passes to the planner."""

from horizon.layout import *
import time, fcntl, torch
from benchmark import world
from benchmark.run import make, JEPA, Visual, swm, StandardScaler
from benchmark.visual import exact
from pfi import sim_pusht as sim
from pfi.prior import PriorNet

_replay_pool = None


def _replay(p, g, raw):
    _, f0, _ = sim._simulate((p, g, raw[:1, :0], 0, True))
    _, fr, _ = sim._simulate((p, g, raw, 5, True))
    return f0, fr


def init(slot):
    if not 0 <= int(slot) < torch.cuda.device_count():
        raise ValueError(f"GPU slot {slot} is unavailable")
    torch.cuda.set_device(int(slot))
    return torch.device("cuda:" + str(slot))


def model(dev, k=0):
    net = make("pusht", dev)
    j = JEPA(net.encoder, net.predictor, net.action_encoder, net.projector, net.pred_proj)
    if k:
        root = D / f"predictor/{k}"
        assert (root / "DONE").exists(), root
        j.load_state_dict(
            torch.load(root / "weights.pt", map_location="cpu", weights_only=True), strict=True
        )
    return j.eval().requires_grad_(False)


def prior(dev, k=0):
    path = D / f"prior/{k}" if k else O / "prior"
    assert (path / "DONE").exists(), path
    cfg = json.loads((path / "config.json").read_text())
    p = PriorNet(192, 50)
    p.load_state_dict(
        torch.load(path / "weights.pt", map_location="cpu", weights_only=True), strict=True
    )
    return (
        p.to(dev).eval().requires_grad_(False),
        torch.tensor(cfg["a_mean"], device=dev),
        torch.tensor(cfg["a_std"], device=dev),
    )


class Data:
    def __init__(self, e, t):
        self.t = t
        self.column_names = ["pixels", "state"] + (["seed"] if FIXED else [])

    def load_chunk(self, ep, start, end):
        t = self.t
        np.testing.assert_array_equal(ep, t["ep"])
        np.testing.assert_array_equal(start, t["steps"])
        np.testing.assert_array_equal(end, start + int(t["offset"]) + 1)
        f = np.load(C / f"frames/{int(t['offset'])}_{SEED}.npy")
        chunks = []
        for i, k in enumerate(t["perm"]):
            x = np.stack([f[i, 0], f[k, 1]])
            q = dict(
                pixels=torch.from_numpy(x).permute(0, 3, 1, 2),
                state=np.stack([t["state"][i], t["goal_state"][i]]),
            )
            if FIXED:
                q["seed"] = np.zeros(2, dtype=np.int64)
            chunks.append(q)
        return chunks


class Controller:
    def __init__(self, dev, k, pk, arm, rounds, seed, spec, record=False, batch=10):
        self.dev = dev
        self.net = model(dev, k)
        self.prior, self.loc, self.scale = prior(dev, pk)
        self.P = torch.load(O / "p.pt", map_location="cpu", weights_only=True).to(dev)
        self.arm = arm
        self.budget = rounds
        self.seed = seed
        self.spec = spec
        self.record = record
        self.batch = batch
        self.change = None
        self.box = False
        self.q = task(seed, spec)
        sc = StandardScaler()
        sc.mean_, sc.scale_ = self.q["mu"], self.q["sd"]
        sc.n_features_in_ = 2
        sc.var_ = sc.scale_**2
        self.sc = sc
        self.mu = torch.tensor(sc.mean_, device=dev, dtype=torch.float32)
        self.sd = torch.tensor(sc.scale_, device=dev, dtype=torch.float32)
        torch.testing.assert_close(self.mu, self.loc)
        torch.testing.assert_close(self.sd, self.scale)
        self.policy = None
        self.calls = 0
        self.k = 0
        self.history = []
        self.random = torch.Generator(device=dev).manual_seed(seed)
        self.now = time.monotonic()

    def score(self, start, goal, actions, detail=False):
        b, n, l, d = actions.shape
        a = self.net.action_encoder(actions.reshape(-1, l, d))
        z = start[:, None].expand(-1, n, -1).reshape(b * n, 1, 192)
        for j in range(l):
            y = self.net.predict(z[:, -3:], a[:, max(0, j - 2) : j + 1])[:, -1:]
            z = torch.cat((z, y), 1)
        score = ((y.reshape(b, n, 192) - goal[:, None]) @ self.P).square().sum(-1)
        return (score, z.reshape(b, n, l + 1, 192)) if detail else score

    def propose(self, z, g, mean, std, ids, noise):
        """Batch independent searches. RNG is drawn in SWM env-major order."""
        b = len(z)
        spread = torch.ones_like(mean)
        for step in range(self.budget):
            u = noise[:, step] * spread[:, None] + mean[:, None]
            u[:, 0] = mean
            cost = self.score(z, g, u)
            ix = torch.topk(cost, 30, largest=False).indices
            elite = u.gather(1, ix[:, :, None, None].expand(-1, -1, 5, 10))
            mean = elite.mean(1)
            spread = elite.std(1)
        return mean, u, cost

    def get_cost(self, info, u):
        return self.score(info["z"][:, 0], info["g"][:, 0], u)

    def solve(self, info_dict, init_action=None):
        assert init_action is None
        ids = info_dict["id"].long()
        z, g = info_dict["z"], info_dict["g"]
        pred, logsd = self.prior(z, g)
        init = ((pred.reshape(-1, 25, 2) * self.scale + self.loc - self.mu) / self.sd).reshape(
            -1, 5, 10
        )
        std = (logsd.exp().view(-1, 25, 2) * self.scale / self.sd).view(-1, 5, 10)
        chosen = []
        rows = []
        if self.budget == 0:
            act = init
        else:
            for k in range(0, len(z), self.batch):
                sl = slice(k, k + self.batch)
                n = len(z[sl])
                draws = [
                    torch.randn(1, 300, 5, 10, device=self.dev, generator=self.random)
                    for _ in range(n * self.budget)
                ]
                noise = torch.cat(draws).view(n, self.budget, 300, 5, 10)
                act, u, cost = self.propose(z[sl], g[sl], init[sl], std[sl], ids[sl], noise)
                chosen.append(act)
                if self.record:
                    # CPU argsort in the original PlanHook for ties.
                    a, c = u.cpu(), cost.cpu()
                    assert torch.isfinite(c).all()
                    top = torch.argsort(c, dim=1)[:, :8]
                    ii = torch.arange(n)[:, None]
                    rows.append((a[ii, top], c[ii, top]))
            act = torch.cat(chosen)
        assert torch.isfinite(act).all()
        out = act.cpu()
        if self.record:
            aa, cc = [torch.cat(t) for t in zip(*rows)]
            self.record_plans(ids, out, aa, cc)
        self.calls += len(z)
        self.k += 1
        print("solve", self.k, len(z), round(time.monotonic() - self.now, 2), flush=True)
        return dict(actions=out, costs=[0.0] * len(z))

    def record_plans(self, ids, acts, aa, cc):
        for i, plan, cand, cost in zip(ids.tolist(), acts, aa, cc):
            env = self.policy.env.envs[i].unwrapped
            raw = (
                torch.cat((plan[None], cand), 0).double().numpy().reshape(9, 25, 2) * self.sc.scale_
                + self.sc.mean_
            )
            p, g = sim.phys_state(env), np.array(env.goal_state).copy()
            # Only already chosen plans. Never read simulator outputs until the episode ends.
            job = _replay_pool.apply_async(_replay, (p, g, raw)) if _replay_pool else None
            self.history.append((i, self.k, p, g, raw, cost.numpy(), job))

    def clips(self):
        items = []
        for i, k, p, g, raw, cost, job in self.history:
            f0, fr = job.get() if job else _replay(p, g, raw)

            def encode(x):
                x = (
                    torch.from_numpy(np.ascontiguousarray(x))
                    .to(self.dev)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255
                )
                mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                return (
                    self.net.encode({"pixels": ((x - mu) / sd)[:, None]})["emb"][:, 0].cpu().numpy()
                )

            z0 = encode(f0[:, 0])[0]
            z = encode(fr.reshape(-1, 224, 224, 3)).reshape(9, 5, 192)
            for j in range(9):
                items.append(
                    dict(
                        env=i,
                        k=k,
                        chosen=j == 0,
                        z0=z0,
                        z=z[j],
                        act=raw[j].astype(np.float32),
                        pred_cost=np.nan if j == 0 else float(cost[j - 1]),
                    )
                )
        y = {key: np.stack([w[key] for w in items]) for key in items[0]}
        assert (
            len(items) == 9 * self.calls
            and y["chosen"].sum() == self.calls
            and np.isfinite(y["z"]).all()
        )
        return y

    @torch.inference_mode()
    def execute(self, fixed=False):
        global SEED, FIXED
        SEED = self.seed
        FIXED = fixed
        world.Endpoints = Data
        world.task = lambda e, s: self.q
        solver = swm.planning.CEMSolver(
            cost=self,
            batch_size=1,
            num_samples=300,
            n_steps=self.budget,
            topk=30,
            seed=self.seed,
            device=self.dev,
        )
        solver.solve = self.solve
        policy = Visual(self, solver, self.sc)
        self.policy = policy
        warm = SPECS[self.spec][2]
        if warm:
            rng = np.random.default_rng(10000 + self.seed)
            base = policy.get_action

            def get_action(info_dict, **kw):
                nonlocal warm
                if warm > 0:
                    warm -= 1
                    space = policy.env.action_space
                    return rng.uniform(
                        np.broadcast_to(space.low, space.shape),
                        np.broadcast_to(space.high, space.shape),
                    ).astype(np.float32)
                return base(info_dict, **kw)

            policy.get_action = get_action
        t = world.evaluate("pusht", self.seed, policy, 50)
        assert self.calls == int(t["active"][:, SPECS[self.spec][2] :: 25].sum())
        return dict(
            **t,
            digest=policy.digest,
            emb=np.stack(policy.enc),
            solves=self.calls,
            rounds=self.budget,
            elapsed=time.monotonic() - self.now,
            perm=self.q["perm"],
            arm=self.arm,
            seed=self.seed,
            spec=self.spec,
            fixed=fixed,
        )


def collect(slot, r):
    dev = init(slot)
    for spec, seed in plan()[r]:
        dest = D / f"collect/r{r}_{spec}_s{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "onpolicy.npz").exists():
            continue
        with (dest / "lock").open("a") as fp:
            try:
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (dest / "onpolicy.npz").exists():
                continue
            print("collect", r, spec, seed, time.ctime(), flush=True)
            pc = r - 1 if r > 4 else 0
            ctrl = Controller(dev, r - 1, pc, "pfi", 30, seed, spec, True)
            t = ctrl.execute()
            save(dest / "trace.npz", **t)
            with torch.inference_mode():
                clips = ctrl.clips()
            save(dest / "onpolicy.npz", **clips)
            print(
                "collected",
                seed,
                len(clips["k"]),
                round(time.monotonic() - ctrl.now, 2),
                flush=True,
            )
            ctrl.policy = None
            del ctrl, clips, t
            import gc

            gc.collect()


if __name__ == "__main__":
    import multiprocessing as mp

    r = int(sys.argv[2])
    # Fork prior to device initialization as in the upstream simulator pool.
    if r >= 2 and os.environ.get("SERIAL_REPLAY") != "1":
        with mp.get_context("fork").Pool(2, initializer=sim._init_worker) as _replay_pool:
            collect(int(sys.argv[1]), r)
    else:
        collect(int(sys.argv[1]), r)
