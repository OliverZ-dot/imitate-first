"""Extra-head control for the logged feedback experiment."""

from benchmark.feedback import *


def train(args):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    s, k = args
    path = R / f"pair-{s}-{k}.npz"
    if path.exists():
        return
    torch.manual_seed(82051 + k)
    rng = np.random.default_rng(19513 + k)
    d = np.load(R / "data.npz")
    tr, va, te = split(d, s)
    x = torch.from_numpy(np.load(R / "rgb.npy")[:, 1:]).float()
    u = torch.from_numpy(d["u"][:, [4, 9, 14, 19]][:, :, arms]).float()
    x = ((x - x[tr].mean((0, 1))) / x[tr].std((0, 1)).clamp(min=1.0e-4)).clamp(-6, 6)
    unit = (u[tr, 3] - u[tr, 1]).std(0)
    i, j = torch.triu_indices(4, 4, 1)
    X = torch.cat([x[:, i], x[:, j]], -1)
    y = (u[:, j] - u[:, i]) / unit
    net = nn.Sequential(
        nn.Linear(768, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 12)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.03)
    best = np.inf
    for step in range(2400):
        ix = rng.choice(tr, 256, replace=False)
        opt.param_groups[0]["lr"] = 0.001 * (0.02 + 0.98 * np.cos(np.pi * step / 4800) ** 2)
        err = net(X[ix]) - y[ix]
        loss = err.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 100 == 99:
            with torch.no_grad():
                val = float((net(X[va]) - y[va]).square().mean())
                if val < best:
                    best = val
                    at = step + 1
                    estimate = net(X[np.r_[va, te], 5]).numpy() * unit.numpy()
    print(path.name, best, at, flush=True)
    np.savez(path, delta=estimate, step=at, score=best, ids=np.r_[va, te])


def assess(s):
    d = np.load(R / "data.npz")
    u = d["u"]
    tr, va, te = split(d, s)
    ids = np.r_[va, te]
    n = len(va)
    label = ["within", "unseen"][s]
    src = np.load(R / f"{label}.npz")
    unit = src["unit"][arms]
    base = np.mean([np.load(R / f"{s}-goal-{i}.npz")["pred"] for i in range(3)], 0)[:, :, arms]
    truth = u[ids, 15:20][:, :, arms]
    anchor = u[ids, 14][:, arms] + np.mean(
        [np.load(R / f"pair-{s}-{i}.npz")["delta"] for i in range(3)], axis=0
    )
    correction = np.arange(1, 6)[None, :, None] / 5 * (anchor - base[:, -1])[:, None]
    a, b = (truth - base)[:n] / unit, correction[:n] / unit
    w = np.clip((a * b).sum() / (b * b).sum(), 0.0, 1.0)
    alt = (base + w * correction)[n:]

    def loss(p):
        return (((p - truth[n:]) / unit) ** 2).mean((1, 2)).reshape(-1, 32).mean(1)

    ours = loss(src["goal_project"][:, :, arms])
    other = loss(alt)
    gap = ours - other
    rng = np.random.default_rng(4526170)
    ci = np.percentile(gap[rng.integers(100, size=(10000, 100))].mean(1), [2.5, 97.5])
    out = dict(
        gain=w,
        nmse=other.mean(),
        chart=ours.mean(),
        gap=gap.mean(),
        ci=list(ci),
        charts_won=int((gap < 0).sum()),
    )
    print(label, out, flush=True)
    np.savez_compressed(R / f"control-{label}.npz", pred=alt)
    (R / f"control-{label}.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as p:
        list(p.map(train, [(s, k) for s in (0, 1) for k in range(3)]))
    for s in (0, 1):
        assess(s)
