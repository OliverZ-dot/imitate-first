"""Action-only calibration and nonoverlapping control banks for frozen LeWM."""

from pathlib import Path
import numpy as np
import sys
from concurrent.futures import ProcessPoolExecutor

R = Path(__file__).resolve().parent
ENVS = ["pusht", "tworooms", "reacher", "cube"]


def folds(e):
    return range(5 if e == "pusht" else 1)


def split(e, groups, fold):
    if e == "twolong":
        keep = [
            np.load(R / f"cache/tworooms/{s}.npz")["group"]
            for s in list(range(1, 4)) + list(range(42, 52))
        ]
        test = np.isin(groups, np.concatenate(keep))
        val = (groups // 5) % 8 == 0
        return tuple(np.flatnonzero(p) for p in [~test & ~val, ~test & val, test])
    test = (
        groups % 5 == fold
        if e == "pusht"
        else np.isin(
            groups,
            np.unique(
                np.concatenate([np.load(R / f"cache/{e}/{s}.npz")["group"] for s in range(42, 52)])
            ),
        )
    )
    val = (groups // 5) % 8 == 0
    return tuple(np.flatnonzero(p) for p in [~test & ~val, ~test & val, test])


def chart(n):
    from resolve.chart import Chart
    import torch

    c = Chart()
    if n != 2:
        c.f[-1] = torch.nn.Linear(256, n)
    return c


def train(args):
    import torch
    from resolve.chart import make

    e, fold, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    path = R / f"fits/{e}/{fold}-{seed}.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        return
    base = "tworooms" if e == "twolong" else e
    d = np.load(R.parent / f"confirm/official/{base}.npz")
    tr, va, te = split(e, d["episode"], fold)
    z = d["emb"].astype(np.float32)
    i, j, Y, V = make(z, d["actions"][:, :, :3], d["time"])
    model = chart(Y.shape[2])
    Z, Y, V = [torch.from_numpy(x).float() for x in (z, Y, V)]
    model.mu.copy_(Z[tr].mean((0, 1)))
    model.sd.copy_(Z[tr].std((0, 1)).clamp(min=0.005))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = 1.0e8
    rng = np.random.default_rng(seed)

    def error(ix):
        x = model(Z[ix])
        return x[:, j] - x[:, i] - Y[ix] - model.lag * V[ix]

    for k in range(4000):
        ix = rng.choice(tr, 128, replace=False)
        opt.param_groups[0]["lr"] = 0.002 * (0.02 + 0.98 * np.cos(np.pi * k / 8000) ** 2)
        loss = torch.sqrt(0.005 + error(ix).square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k % 200 == 199:
            with torch.no_grad():
                val = error(va).square().mean().sqrt().item()
                if val < best:
                    best = val
                    tmp = path.with_suffix(".tmp")
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            step=k + 1,
                            score=val,
                            ntrain=len(tr),
                            nval=len(va),
                        ),
                        tmp,
                    )
                    tmp.replace(path.with_suffix(".best"))
    path.with_suffix(".best").replace(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    print(
        e, fold, seed, len(tr), len(va), saved["step"], best, saved["model"]["lag"].item(), flush=True
    )


def setup(e):
    import h5py, hdf5plugin
    from confirm.corpus import source

    base = "tworooms" if e == "twolong" else e
    d = np.load(R.parent / f"confirm/official/{base}.npz")
    t = np.load(R / f"cache/{e}/meta.npz")
    starts = d["index"][:, 0]
    ep = np.searchsorted(t["off"], starts, side="right") - 1
    assert (t["group"][ep] == d["episode"]).all()
    ok = np.flatnonzero(t["off"][ep] + t["lens"][ep] > starts + 25)
    keep = ok[np.argsort(starts[ok])]
    rows = starts[keep]
    with h5py.File(source(e), "r") as f:
        u = f["action"][:][rows[:, None] + np.arange(25)]
        np.testing.assert_allclose(u[:, :20], d["actions"][keep], rtol=1e-4, atol=2e-6)
    assert np.isfinite(u).all()
    np.savez(R / f"cache/{e}/bank0.npz", z=d["emb"][keep, 0], u=u, groups=d["episode"][keep], row=rows)
    np.lib.format.open_memmap(R / f"cache/{e}/goal.npy", "w+", "uint8", (len(rows), 224, 224, 3))
    print(e, len(rows), flush=True)


def frames(args):
    import h5py, hdf5plugin
    from confirm.corpus import source

    e, idx = args
    base = R / f"cache/{e}"
    rows = np.load(base / "bank0.npz")["row"]
    buf = np.load(base / "goal.npy", mmap_mode="r+")
    with h5py.File(source(e), "r", rdcc_nbytes=128 * 2**20) as f:
        pixels = f["pixels"]
        for k in np.array_split(np.arange(len(rows)), 4)[idx]:
            buf[k] = pixels[rows[k] + 25]
    buf.flush()
    print("done", e, idx, flush=True)


def encode(e, idx):
    from confirm.frozen import Frozen
    import torch

    torch.cuda.set_device(idx)
    base = R / f"cache/{e}"
    with torch.inference_mode():
        net = Frozen(e).cuda().eval()
        g = np.load(base / "goal.npy", mmap_mode="r")
        x = np.concatenate(
            [net(torch.tensor(q, device="cuda")).cpu().numpy() for q in np.array_split(g, 50)]
        )
        assert np.isfinite(x).all()
        np.savez(R / f"fits/{e}/bank.npz", **np.load(base / "bank0.npz"), goal=x)
        print("encoded", e, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "extended":
        with ProcessPoolExecutor(2) as p:
            list(p.map(train, [("twolong", 0, i) for i in (1100, 1101)]))
    if sys.argv[1] == "fit":
        with ProcessPoolExecutor(16) as p:
            list(p.map(train, [(e, k, i) for e in ENVS for k in folds(e) for i in (1100, 1101)]))
    if sys.argv[1] == "frames":
        with ProcessPoolExecutor(16) as p:
            list(p.map(setup, ENVS))
            list(p.map(frames, [(e, i) for e in ENVS for i in range(4)]))
    if sys.argv[1] == "encode":
        encode(sys.argv[2], int(sys.argv[3]))
