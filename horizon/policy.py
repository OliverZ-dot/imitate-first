"""Planner interventions. The only extra task information is a nominal public goal horizon.
No future frames or simulator copies are exposed to action selection."""

from horizon.engine import *
from benchmark.fit import chart


def pack(p):
    return np.asarray([*p[0], *p[1], p[2], p[3], *p[4], *p[5], p[6], p[7]], dtype=np.float64)


def unpack(x):
    return (
        tuple(x[:2]),
        tuple(x[2:4]),
        float(x[4]),
        float(x[5]),
        tuple(x[6:8]),
        tuple(x[8:10]),
        float(x[10]),
        float(x[11]),
    )


class Experiment(Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = []
        self.snap = []
        self.charts = None
        if self.arm in ("delay", "always", "tube", "flow", "splice_proj", "bridge", "sum"):
            self.charts = {}
            for k in range(5):
                ens = []
                for i in (1100, 1101):
                    m = chart(2)
                    sd = torch.load(
                        B / f"fits/pusht/{k}-{i}.pt", map_location="cpu", weights_only=True
                    )["model"]
                    m.load_state_dict(sd)
                    ens.append(m.eval().requires_grad_(False).to(self.dev))
                self.charts[k] = ens

    def displacement(self, z, g, ids):
        d = torch.zeros((len(z), 2), device=self.dev)
        pairs = torch.stack([z, g], 1)
        for k, ens in self.charts.items():
            chosen = np.flatnonzero(self.q["group"][ids.cpu().numpy()] % 5 == k)
            if not len(chosen):
                continue
            y = torch.stack([m(pairs[chosen]) for m in ens]).mean(0)
            d[chosen] = y[:, 1] - y[:, 0]
        return d

    def solve(self, info_dict, init_action=None):
        # Diagnostics are saved after solving. Simulator observations never enter propose().
        self.snap = []
        result = super().solve(info_dict, init_action)
        ids = info_dict["id"].cpu().numpy()
        plan = result["actions"].numpy()
        data = dict(ids=ids, k=np.full(len(ids), self.k - 1), selected=plan)
        if self.budget:
            for name in self.snap[0]:
                data[name] = torch.cat([q[name] for q in self.snap]).cpu().numpy()
            data["phys"] = np.stack(
                [pack(sim.phys_state(self.policy.env.envs[i].unwrapped)) for i in ids]
            )
        self.log.append(data)
        return result

    def propose(self, z, g, mean, std, ids, noise):
        early = (self.k + 1) * 25 < SPECS[self.spec][0]
        anchor = mean
        scale = std.clamp_min(1.0e-3)
        tune = self.arm
        # Splicing is a causal ablation. It executes the unmodified prior initially.
        snap = dict(anchor=anchor, std=std)
        if early and tune in ("splice", "splice_proj"):
            snap.update(
                at3=anchor,
                at10=anchor,
                anchor_score=anchor.new_full((len(anchor),), float("nan")),
                best=anchor,
            )
            self.snap.append(snap)
            return anchor, None, None
        proj = tune in ("always", "sum") or (
            not early and tune in ("delay", "tube", "flow", "splice_proj", "bridge")
        )
        if proj:
            d = self.displacement(z, g, ids)
        trust = early and tune in ("radius", "tube", "flow")
        spread = scale if tune in ("sigma",) else torch.ones_like(mean)
        for step in range(self.budget):
            u = noise[:, step] * spread[:, None] + mean[:, None]
            u[:, 0] = mean
            if trust:
                # Unit RMS in the Gaussian coordinates of the learned prior.
                err = u - anchor[:, None]
                r = (err / scale[:, None]).square().mean((2, 3), keepdim=True).sqrt()
                u = anchor[:, None] + err / r.clamp_min(1.0)
            if early and tune in ("bridge", "flow"):
                w = u.view(len(z), 300, 25, 2)
                w.add_(
                    anchor[:, None].view(len(z), 1, 25, 2).mean(2, keepdim=True)
                    - w.mean(2, keepdim=True)
                )
            if proj:
                w = u.view(len(z), 300, 25, 2)
                m = 25 if tune == "sum" else 24
                if m == 24:
                    w[:, :, 24] = -self.mu / self.sd
                goal = (d[:, None] - m * self.mu) / self.sd
                w[:, :, :m].add_(((goal - w[:, :, :m].sum(2)) / m).unsqueeze(2))
            cost = self.score(z, g, u)
            if step == 0:
                snap["anchor_score"] = cost[:, 0]
            ix = torch.topk(cost, 30, largest=False).indices
            elite = u.gather(1, ix[:, :, None, None].expand(-1, -1, 5, 10))
            mean = elite.mean(1)
            spread = elite.std(1)
            if step in (2, 9):
                snap[f"at{step + 1}"] = mean
        snap.setdefault("at3", mean)
        snap.setdefault("at10", mean)
        snap["best"] = elite[:, 0]
        self.snap.append(snap)
        return mean, u, cost

    def execute(self, fixed=True):
        data = super().execute(fixed)
        for k in self.log[0]:
            data[k] = np.concatenate([b[k] for b in self.log])
        data["search_calls"] = np.isfinite(data["anchor_score"]).sum() if self.budget else 0
        return data


def code(p, pi, arm, rounds, fixed):
    return f"P{p}-pi{pi}-{arm}-{rounds}-" + ("pair" if fixed else "native")


def path(p, pi, arm, rounds, fixed, spec, seed):
    return A / "eval" / code(p, pi, arm, rounds, fixed) / spec / f"{seed}.npz"


def run(dev, job):
    p, pi, arm, rounds, fixed, spec, seed = job
    dest = path(*job)
    if dest.is_file():
        return False
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.with_suffix(".lock").open("a") as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if dest.is_file():
            return False
        print("begin", job, time.ctime(), flush=True)
        ctrl = Experiment(dev, p, pi, arm, rounds, seed, spec, False)
        t = ctrl.execute(fixed)
        save(dest, **t, predictor=p, prior=pi)
        print(
            "end", job, int(t["hit"].sum()), round(float(t["elapsed"]), 1), time.ctime(), flush=True
        )
        ctrl.policy = None
        del t, ctrl
        import gc

        gc.collect()
        return True


if __name__ == "__main__":
    run(init(int(sys.argv[1])), json.loads(sys.argv[2]))
