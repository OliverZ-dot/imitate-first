"""Pre-score candidate changes in native SWM CEM, after sample 0 has been set."""

import torch, numpy as np
from benchmark.fit import R, chart, folds, split


class Update:
    def __init__(self, c):
        self.c = c
        e = c.e
        self.arm = c.arm.removeprefix("box_")
        self.delayed = self.arm.startswith("delay_")
        self.arm = self.arm.removeprefix("delay_")
        self.plans = 0
        self.goal_offset = 25
        if self.delayed:
            assert (e == "pusht" and 1 <= c.s <= 10 and self.arm in ("pfi_proj", "full_pfi_proj")) or (
                e == "tworooms" and 1 <= c.s <= 3 and self.arm in ("pfi_proj", "project")
            )
            self.goal_offset = 50 if e == "pusht" else 100
        self.full = self.arm.startswith("full_")
        self.arm = self.arm.removeprefix("full_")
        fit = "twolong" if e == "tworooms" and c.s <= 3 else e
        self.pfi = self.arm in ("prior", "sfa", "pfi", "pfi_proj", "bc")
        self.metric = self.arm in ("sfa", "pfi", "pfi_proj")
        self.proj = self.arm in ("pfi_proj", "project", "combined", "sum", "first", "direct", "settle")
        self.retrieve = self.arm in ("lookup", "combined", "knn")
        assert self.pfi or self.proj or self.retrieve, self.arm
        self.info = []
        if self.retrieve:
            d = np.load(R / f"fits/{e}/bank.npz")
        g = np.load(R / f"cache/{e}/{c.s}.npz")["group"]
        self.naxis = 3 if e == "cube" else 2
        for k in folds(e):
            idx = np.arange(len(g)) if e != "pusht" else np.flatnonzero(g % 5 == k)
            if len(idx) == 0:
                continue
            model = []
            if self.proj:
                for seed in [1100, 1101]:
                    m = chart(self.naxis)
                    m.load_state_dict(
                        torch.load(
                            R / f"fits/{fit}/{k}-{seed}.pt", weights_only=True, map_location="cpu"
                        )["model"]
                    )
                    model.append(m.to(c.dev).eval())
            keys = vals = None
            if self.retrieve:
                tr = split(fit, d["groups"], k)[0]
                assert not np.isin(g[idx], d["groups"][tr]).any()
                keys = torch.tensor(np.c_[d["z"][tr], d["goal"][tr]], device=c.dev).float()
                vals = (torch.tensor(d["u"][tr], device=c.dev).float() - c.mu) / c.sd
            prior = P = None
            if self.pfi:
                from benchmark.vendor.pfi.prior import PriorNet

                if self.full:
                    import json

                    path = R / "cache/full"
                    assert e == "pusht" and (path / "prior/DONE").is_file()
                    cfg = json.loads((path / "prior/config.json").read_text())
                    self.loc = torch.tensor(cfg["a_mean"], dtype=torch.float32, device=c.dev)
                    self.scale = torch.tensor(cfg["a_std"], dtype=torch.float32, device=c.dev)
                    torch.testing.assert_close(self.loc, c.mu)
                    torch.testing.assert_close(self.scale, c.sd)
                    par = dict(
                        net=torch.load(
                            path / "prior/weights.pt", map_location="cpu", weights_only=True
                        ),
                        P=torch.load(path / "p.pt", map_location="cpu", weights_only=True),
                    )
                else:
                    par = torch.load(
                        R / f"fits/{fit}/prior{k}.pt", map_location="cpu", weights_only=True
                    )
                prior = PriorNet(192, len(c.mu) * 25)
                prior.load_state_dict(par["net"])
                prior = prior.to(c.dev).eval()
                P = par["P"].to(c.dev)
            self.info.append((torch.tensor(idx, device=c.dev), model, keys, vals, prior, P))

    def prepare(self, z):
        self.plans += 1
        c = self.c
        a = self.naxis
        self.delta = z.new_zeros((len(z), a))
        self.demos = z.new_zeros((len(z), 75, 5, 5 * len(c.sd)))
        if self.pfi:
            self.mean = self.demos[:, 0]
            self.P = z.new_empty((len(z), 192, 192))
        for idx, model, keys, vals, prior, P in self.info:
            if self.pfi:
                pred = prior(z[idx, 0], z[idx, 1])[0].view(len(idx), 25, -1)
                if self.full:
                    pred = (pred * self.scale + self.loc - c.mu) / c.sd
                self.mean[idx] = pred.reshape(len(idx), 5, -1)
                self.P[idx] = P
            if self.proj:
                y = torch.stack([m(z[idx]) for m in model]).mean(0)
                self.delta[idx] = y[:, 1] - y[:, 0]
            if self.retrieve:
                cost = torch.cdist(z[idx].flatten(1), keys)
                nearest = cost.topk(75, largest=False, dim=1).indices
                self.demos[idx] = vals[nearest].flatten(2).reshape(len(idx), 75, 5, -1)

    def setup(self, solver):
        base = solver.solve

        def solve(info_dict, init_action=None):
            idx = info_dict["id"].long()
            if self.arm == "bc":
                plan = self.mean[idx]
            elif self.arm == "knn":
                plan = self.demos[idx, 0]
            elif self.arm == "direct":
                plan = torch.zeros((len(idx), 1, 5, len(self.c.mu) * 5), device=self.c.dev)
                self({"id": idx[:, None]}, plan, 0)
                plan = plan[:, 0]
            elif self.arm in ("prior", "pfi", "pfi_proj"):
                assert init_action is None
                return base(info_dict, init_action=self.mean[idx])
            else:
                return base(info_dict, init_action=init_action)
            return dict(actions=plan.cpu(), costs=[0.0] * len(idx))

        solver.solve = solve

    def __call__(self, info, u, step):
        b, p = u.shape[:2]
        a = self.naxis
        c = self.c
        idx = info["id"][:, 0].long()
        if self.retrieve and step == 0:
            u[:, 1:76] = self.demos[idx]
        if not self.proj or (self.arm == "first" and step != 0) or 25 * self.plans < self.goal_offset:
            return
        v = u.view(b, p, 25, -1)[..., :a]
        mu = c.mu[:a]
        sd = c.sd[:a]
        stop = c.e == "pusht" and self.arm != "sum"
        if stop:
            v[:, :, 24] = -mu / sd
        if self.arm == "settle":
            return
        n = 24 if stop else 25
        target = (self.delta[idx, None] - n * mu) / sd
        v[:, :, :n].add_(((target - v[:, :, :n].sum(2)) / n).unsqueeze(2))
