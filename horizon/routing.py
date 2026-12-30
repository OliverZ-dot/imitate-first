"""Prospective selection using the predictions of two priors at the first observed query."""

from horizon.policy import *
from horizon.jobs import scenarios
from sklearn.linear_model import LogisticRegression

STORE = A / "routing"
FIT = STORE / "rule.npz"


def fresh():
    return [(scenarios[i // 2], 601 + i) for i in range(10)]


def conditions():
    # Run fresh cohorts before repeated benchmarks.
    return (
        fresh()
        + [(spec, i) for i in range(1, 11) for spec in scenarios]
        + [("off", s) for s in range(501, 511)]
    )


def trial(spec, s, mode):
    return STORE / mode / spec / f"{s}.npz"


def prep():
    import h5py, hdf5plugin

    m = load(B / "cache/pusht/meta.npz")
    u = load(B / "cache/pusht/42.npz")
    with h5py.File(DATA, "r") as f:
        ep = f["episode_idx"][:].reshape(-1).astype(int)
        step = f["step_idx"][:].reshape(-1).astype(int)
        state = f["state"][:]
    for spec, s in fresh():
        gap = SPECS[spec][0]
        eligible = np.flatnonzero(step <= m["lens"][ep] - gap - 1)
        r = np.sort(np.random.default_rng(s).choice(eligible[:-1], size=50, replace=False))
        assert np.all(ep[r] == ep[r + gap])
        save(
            C / f"rows/{gap}_{s}.npz",
            rows=r,
            ep=ep[r],
            steps=step[r],
            group=m["group"][ep[r]],
            state=state[r],
            goal_state=state[r + gap],
            mu=u["mu"],
            sd=u["sd"],
            offset=np.array(gap),
        )
        frames((gap, s, r))


def features(z, g, prior0, prior9):
    m0, l0 = prior0(z, g)
    m9, l9 = prior9(z, g)
    vec = []
    for m, l in [(m0, l0), (m9, l9)]:
        vec.extend(
            [
                l.mean(1),
                l.std(1),
                l.exp().mean(1),
                m.square().mean(1).sqrt(),
                m.view(-1, 25, 2).sum(1).norm(dim=1),
            ]
        )
    diff = m0 - m9
    vec.extend(
        [
            diff.square().mean(1).sqrt(),
            diff.abs().mean(1),
            diff.view(-1, 25, 2).sum(1).norm(dim=1),
            (diff.square() / (l0.exp().square() + l9.exp().square() + 1e-5)).mean(1).sqrt(),
        ]
    )
    return torch.stack(vec, 1).double().cpu().numpy()


@torch.inference_mode()
def fit(dev):
    if FIT.exists():
        return
    prep()
    p0 = prior(dev, 0)[0]
    p9 = prior(dev, 9)[0]
    X = []
    Y = []
    indices = []
    for r, lst in plan().items():
        for spec, s in lst:
            t = load(D / f"collect/r{r}_{spec}_s{s}/trace.npz")
            seen = t["active"][:, SPECS[spec][2]]
            z, g = torch.tensor(t["emb"][0, seen], device=dev).unbind(1)
            X.append(features(z, g, p0, p9))
            Y.extend([int(spec == "off")] * len(z))
            indices.append(np.full(len(z), s))
    X = np.concatenate(X)
    avg = X.mean(0)
    sd = X.std(0).clip(1.0e-7)
    model = LogisticRegression(C=1, random_state=0, max_iter=1000)
    model.fit((X - avg) / sd, Y)
    save(
        FIT,
        mean=avg,
        sd=sd,
        w=model.coef_[0],
        b=model.intercept_[0],
        train_x=X,
        train_y=np.array(Y),
        seed=np.concatenate(indices),
    )
    print("fitted on", len(X), sum(Y), flush=True)


class Routed(Experiment):
    def __init__(self, dev, seed, spec, mode):
        super().__init__(dev, 9, 0, "splice_proj", 3, seed, spec, False)
        self.pi9 = prior(dev, 9)[0]
        self.mode = mode
        self.cfg = load(FIT)
        self.rule = np.full(50, -1, dtype=np.int8)
        self.logit = np.full(50, np.nan)
        self.spent = np.zeros(50, dtype=int)

    def solve(self, info_dict, init_action=None):
        if self.k == 0:
            ids = info_dict["id"].cpu().numpy()
            x = features(info_dict["z"], info_dict["g"], self.prior, self.pi9)
            m = self.cfg
            a = ((x - m["mean"]) / m["sd"]) @ m["w"] + m["b"]
            self.logit[ids] = a
            self.rule[ids] = (a >= 0) if self.mode == "adaptive" else int(self.mode == "suffix")
        self.snap = []
        return Controller.solve(self, info_dict, init_action)

    def propose(self, z, g, mean, std, ids, noise):
        idx = ids.cpu().numpy()
        assert np.all(self.rule[idx] >= 0)
        out = torch.empty_like(mean)
        for choice in [0, 1]:
            sel = np.flatnonzero(self.rule[idx] == choice)
            if not len(sel):
                continue
            if choice:
                result, _, _ = Experiment.propose(
                    self, z[sel], g[sel], mean[sel], std[sel], ids[sel], noise[sel]
                )
                if (self.k + 1) * 25 >= SPECS[self.spec][0]:
                    self.spent[idx[sel]] += 1
            else:
                y, ls = self.pi9(z[sel], g[sel])
                init = ((y.view(-1, 25, 2) * self.scale + self.loc - self.mu) / self.sd).view(
                    -1, 5, 10
                )
                result, _, _ = Controller.propose(
                    self, z[sel], g[sel], init, ls.exp().view(-1, 5, 10), ids[sel], noise[sel]
                )
                self.spent[idx[sel]] += 1
            out[sel] = result
        return out, None, None

    def execute(self):
        t = Controller.execute(self, True)
        t.update(arm=self.mode, route=self.rule, logit=self.logit, spent=self.spent)
        return t


def run(slot):
    dev = init(slot)
    fit(dev)
    for spec, s in conditions():
        for mode in ["basic", "suffix", "adaptive"]:
            dest = trial(spec, s, mode)
            if dest.exists():
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.with_suffix(".lock").open("w") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if dest.exists():
                    continue
                c = Routed(dev, s, spec, mode)
                t = c.execute()
                save(dest, **t)
                print(
                    "saved", spec, s, mode, round(float(t["elapsed"]), 2), time.ctime(), flush=True
                )
                c.policy = None
                del c, t
                import gc

                gc.collect()


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(init(0))
    else:
        run(int(sys.argv[1]))
