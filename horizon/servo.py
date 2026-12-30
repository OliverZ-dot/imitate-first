"""Learned follower sensitivity and logged-prefix tests. This is not a model of contact or task success."""

from horizon.layout import *
from concurrent.futures import ProcessPoolExecutor
import torch, time
from torch import nn

ARM = np.r_[0:6, 7:13]
GRIP = [6, 13]
SV = A / "servo"


def partitions(d):
    f = d["family"]
    yield d["split"][0]
    # Rotations of the released 7/1/2 families. Fold 1 reproduces the earlier out-of-family partition.
    for k in range(5):
        val, test1, test2 = np.roll(np.unique(f), -2 * k)[-3:]
        labels = np.where(f == val, 1, np.where((f == test1) | (f == test2), 2, 0))
        if k == 0:
            np.testing.assert_array_equal(labels, d["split"][1])
        yield labels


def mlp(d, out, h=256):
    return nn.Sequential(
        nn.Linear(d, h),
        nn.LayerNorm(h),
        nn.SiLU(),
        nn.Linear(h, h // 2),
        nn.SiLU(),
        nn.Linear(h // 2, out),
    )


def regress(feat, target, train, valid, seed, steps=1800, w=256, mask=None):
    torch.manual_seed(seed)
    mu = feat[train].mean(0)
    sd = feat[train].std(0).clip(1e-5)

    def norm(x):
        return torch.as_tensor(np.clip((x - mu) / sd, -8, 8), dtype=torch.float32)

    xx = norm(feat)
    yy = torch.as_tensor(target, dtype=torch.float32)
    mm = torch.as_tensor(mask, dtype=torch.float32) if mask is not None else None
    tr = torch.from_numpy(train)
    net = mlp(xx.size(1), yy.size(1), w)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    best = np.inf
    for j in range(steps):
        idx = tr[torch.randint(len(tr), (256,))]
        opt.param_groups[0]["lr"] = 0.001 * (0.02 + 0.98 * np.cos(np.pi * j / (2 * steps)) ** 2)
        loss = (net(xx[idx]) - yy[idx]).square()
        if mm is not None:
            loss = loss * mm[idx]
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if j % 100 == 99:
            with torch.no_grad():
                err = (net(xx[valid]) - yy[valid]).square()
                if mm is not None:
                    err *= mm[valid]
                cur = err.mean().item()
            if cur < best:
                best = cur
                snapshot = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(snapshot)
    net.eval().requires_grad_(False)

    def pred(x):
        return net(norm(x)).numpy()

    return pred


def series(idx, n, t):
    return (idx[:, None] + np.arange(t) * n).flatten()


def dynamics(d, dense, tr, va, seed):
    # Predict positions and velocities six ticks later from measured proprioception and six causal commands.
    def feat(x, v, a, u):
        return np.concatenate([x[:, None], v[:, None], (a - x)[:, None], u - x[:, None]], 1)

    F = []
    Y = []
    for j in range(10):
        x = d["x"][:, 10 + j]
        F.append(feat(x, d["v"][:, 10 + j], d["u"][:, 9 + j], dense["u"][:, 6 * j : 6 * j + 6]))
        Y.append(np.stack([d["x"][:, 11 + j] - x, d["v"][:, 11 + j]], 1))
    X = np.concatenate(F)
    y = np.concatenate(Y)
    i, b = series(tr, 16000, 10), series(va, 16000, 10)
    scale = y[i].std(0).clip(1e-5)

    def flat(x):
        return x.reshape(len(x), -1)

    nnfit = regress(flat(X), flat(y / scale), i, b[::5], seed, steps=3300, w=384)
    # Independent linear fits per axis, with regularization in standardized units.
    mu = X[i].mean(0)
    sd = X[i].std(0).clip(1e-6)

    def lin(x):
        t = (x - mu) / sd
        return np.concatenate([np.ones_like(t[:, :1]), t], 1)

    mat = lin(X[i]).astype("float64").transpose(2, 0, 1)
    beta = np.linalg.solve(
        mat.transpose(0, 2, 1) @ mat + np.eye(mat.shape[-1])[None] * len(i) * 1.0e-5,
        mat.transpose(0, 2, 1) @ y[i].transpose(2, 0, 1),
    ).astype("float32")

    def step(x, v, a, u, kind):
        f = feat(x, v, a, u)
        pred = (
            np.einsum("nch,hct->nth", lin(f), beta)
            if kind == "linear"
            else nnfit(flat(f)).reshape(-1, 2, 14) * scale
        )
        return x + pred[:, 0], pred[:, 1]

    return step


def proposal(d, z, tr, va, seed, mode):
    # Partial plans share a network. Each plan uses only measurements available at its own start.
    def feat(j, x, v, u, start, goal):
        a = u[:, -1]
        prefix = [
            a,
            u - a[:, None],
            x - a[:, None],
            v,
            np.broadcast_to(np.eye(5, dtype=np.float32)[j], (len(x), 5)),
        ]
        if mode == "goal":
            prefix.extend([start, goal - start])
        return np.concatenate([f.reshape(len(a), -1) for f in prefix], 1)

    unit = (d["u"][tr, -1] - d["u"][tr, 14]).std(0).clip(1.0e-5)
    fs = []
    ys = []
    mask = []
    for j in range(5):
        k = j + 15
        y = np.zeros((16000, 5, 14), np.float32)
        y[:, : 5 - j] = (d["u"][:, k:] - d["u"][:, k - 1, None]) / unit
        fs.append(
            feat(
                j,
                d["x"][:, k - 4 : k + 1],
                d["v"][:, k - 4 : k + 1],
                d["u"][:, k - 5 : k],
                z[:, 3],
                z[:, 4],
            )
        )
        ys.append(y.reshape(-1, 70))
        mask.append(np.ones_like(ys[-1]) * (np.arange(70) < (5 - j) * 14))
    f = regress(
        np.concatenate(fs),
        np.concatenate(ys),
        series(tr, 16000, 5),
        series(va, 16000, 5)[::3],
        seed,
        steps=2400,
        w=384,
        mask=np.concatenate(mask),
    )

    def pred(j, x, v, u, start, goal):
        return f(feat(j, x, v, u, start, goal)).reshape(-1, 5, 14) * unit + u[:, -1:, :]

    return pred


def chart(d, z, tr, va, seed):
    # A common coordinate readout, fitted to differences of all observed one-second endpoints.
    u = d["u"][:, 4::5]
    unit = (u[tr, -1] - u[tr, -2]).std(0).clip(1e-5)
    h = z[:, 1:]
    xm = h[tr].mean((0, 1))
    xs = h[tr].std((0, 1)).clip(1e-5)
    x = torch.as_tensor(((h - xm) / xs).clip(-6, 6), dtype=torch.float32)
    y = torch.as_tensor(u / unit, dtype=torch.float32)
    torch.manual_seed(seed)
    net = mlp(x.size(-1), 14)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    tr = torch.from_numpy(tr)
    best = np.inf
    for j in range(1800):
        i = tr[torch.randint(len(tr), (192,))]
        delta = net(x[i]) - y[i]
        loss = (delta[:, 1:] - delta[:, :-1]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 100 == 99:
            with torch.no_grad():
                b = net(x[va]) - y[va]
                val = (b[:, -1] - b[:, -2]).square().mean().item()
            if val < best:
                best = val
                snapshot = {k: w.clone() for k, w in net.state_dict().items()}
    net.load_state_dict(snapshot)
    with torch.no_grad():
        c = net(x[:, -2:]).numpy()
    return (c[:, 1] - c[:, 0]) * unit


def rollout(d, dense, z, ids, step, predict, kind, mode, **kwargs):
    # No future robot observation enters any policy in a simulated intervention.
    x = d["x"][ids, 11:16].copy()
    v = d["v"][ids, 11:16].copy()
    u = d["u"][ids, 10:15].copy()
    initial = u[:, -1].copy()
    xx = [x[:, -1]]
    vv = [v[:, -1]]
    prop = []
    res = []
    commands = []
    for j in range(5):
        ref = mode == "teacher"
        if ref:
            x = d["x"][ids, 11 + j : 16 + j]
            v = d["v"][ids, 11 + j : 16 + j]
            u = d["u"][ids, 10 + j : 15 + j]
        if mode in ["human", "interp"]:
            a = d["u"][ids, 15 + j]
        elif mode == "hold":
            a = initial
        else:
            if not j or not kwargs.get("open", False):
                xxin = x.copy()
                vvin = v.copy()
                if mode == "stale" and j:
                    xxin[:, -1] = xxin[:, -2]
                    vvin[:, -1] = vvin[:, -2]
                f = predict(j, xxin, vvin, u, z[ids, 3], z[ids, 4])
                if j == 0:
                    old = f
            a = old[:, j].copy() if kwargs.get("open", False) else f[:, 0].copy()
            prop.append(a.copy())
            if "coord" in kwargs:
                err = initial + kwargs["coord"][ids] - f[:, 4 - j]
                res.append(err)
                a[:, ARM] += kwargs.get("beta", np.zeros(5))[j] * err[:, ARM]
        commands.append(a)
        if ref:
            continue
        chunk = (
            u[:, -1:, :]
            + (a - u[:, -1])[:, None] * np.linspace(1 / 6, 1, 6, dtype=np.float32)[None, :, None]
        )
        if mode == "human":
            chunk = dense["u"][ids, 30 + 6 * j : 36 + 6 * j]
        if mode == "delay":
            chunk = np.concatenate([u[:, -1:, :], chunk[:, :-1]], axis=1)
        xp, vp = step(xx[-1], vv[-1], u[:, -1], chunk, kind)
        xx.append(xp)
        vv.append(vp)
        x = np.concatenate([x[:, 1:], xp[:, None]], 1)
        v = np.concatenate([v[:, 1:], vp[:, None]], 1)
        u = np.concatenate([u[:, 1:], a[:, None]], 1)
    return dict(
        u=np.stack(commands, 1),
        x=np.stack(xx[1:], 1) if len(xx) > 1 else None,
        r=np.stack(res, 1) if res else None,
    )


def work(i):
    torch.set_num_threads(1)
    p = SV / f"fold{i}.npz"
    if p.exists():
        return
    start = time.time()
    d = load(B / "feedback/data.npz")
    dense = load(C / "servo.npz")
    z = np.load(B / "feedback/rgb.npy")
    part = list(partitions(d))[i]
    tr, va, te = [np.flatnonzero(np.repeat(part, 32) == j) for j in range(3)]
    assert tuple(map(len, (tr, va, te))) == (11200, 1600, 3200)
    step = dynamics(d, dense, tr, va, 3181 + i)
    print(i, "dynamics", round(time.time() - start), flush=True)
    grid = {"linear": {}, "mlp": {}}
    refu = d["u"][te, 15:]
    refx = d["x"][te, 16:]
    res = dict(
        test=te,
        refx=refx,
        refu=refu,
        fold=i,
        family=np.repeat(d["family"], 32)[te],
        part=part,
        u0=d["u"][te, 14],
        x0=d["x"][te, 15],
        scale=(d["u"][tr, 19] - d["u"][tr, 14]).std(0).clip(1e-5),
    )
    res["support"] = np.quantile(np.abs(np.diff(d["u"][tr, 14:], axis=1)), 0.99, axis=(0, 1))

    def trial(tag, ids=te, kind="linear", mode="clean", predict=None, **kw):
        rt = rollout(d, dense, z, ids, step, predict, kind, mode, **kw)
        for key in ["u", "x"]:
            if tag and rt[key] is not None:
                res[tag + "_" + key] = rt[key]
        return rt

    for kind in grid:
        for m in ["human", "interp", "hold"]:
            trial(kind + "_" + m, kind=kind, mode=m)
    coord = np.mean([chart(d, z, tr, va, 4735 + j) for j in range(3)], 0)
    print(i, "chart", round(time.time() - start), flush=True)
    for model in ["state", "goal"]:
        nets = [proposal(d, z, tr, va, 5301 + j, model) for j in range(3)]
        avg = lambda *a: np.mean([net(*a) for net in nets], axis=0)
        val = trial(None, ids=va, mode="teacher", predict=avg, coord=coord)
        err = (d["u"][va, 15:, :] - val["u"]) / res["scale"]
        corr = val["r"] / res["scale"]
        avgaxes = lambda m: m[:, :, ARM].mean((0, 2))
        beta = (avgaxes(err * corr) / avgaxes(corr**2).clip(1e-10)).clip(0.0, 1.0)
        res[model + "_beta"] = beta
        correction = dict(coord=coord, beta=beta)
        trial("teacher_" + model, mode="teacher", predict=avg)
        trial("teacher_" + model + "_coord", mode="teacher", predict=avg, **correction)
        for kind in grid:
            for mode in ["clean", "stale", "delay"]:
                tag = kind + "_" + mode + "_" + model
                trial(tag, kind=kind, mode=mode, predict=avg)
                trial(tag + "_coord", kind=kind, mode=mode, predict=avg, **correction)
                if mode != "stale":
                    trial(tag + "_open", kind=kind, mode=mode, predict=avg, open=True)
        print(i, model, round(time.time() - start), beta, flush=True)
    for key, v in res.items():
        assert np.isfinite(v).all(), key
    save(p, **res)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(work, range(6)))
