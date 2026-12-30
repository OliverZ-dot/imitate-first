"""Matched-bank version of Ren et al. prior/SFA (no simulator training)."""

from benchmark.fit import R, folds, split
from benchmark.vendor.pfi.prior import PriorNet
import ast, sys, torch, numpy as np, math, time


def Slow():
    p = R / "vendor/pfi/sfa.py"
    m = ast.parse(p.read_text())
    m.body = [
        n
        for n in m.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("temporal_pairs", "SlowBasis")
    ]
    g = dict(globals())
    exec(compile(m, str(p), "exec"), g)
    return g["SlowBasis"]


def fit(e, k, dev):
    torch.set_num_threads(1)
    torch.manual_seed(95133)
    if dev.startswith("cuda"):
        torch.cuda.set_device(dev)
    base = "tworooms" if e == "twolong" else e
    root = R / f"fits/{e}"
    root.mkdir(exist_ok=True, parents=True)
    dst = root / f"prior{k}.pt"
    if dst.exists():
        return
    db = np.load(R / f"fits/{base}/bank.npz")
    tr, va, _ = split(e, db["groups"], k)
    src = np.load(R.parent / f"confirm/official/{base}.npz")
    rows = src["index"][:, 0]
    idx = rows.argsort()[np.searchsorted(np.sort(rows), db["row"])]
    assert np.array_equal(rows[idx], db["row"])
    Z = np.concatenate(
        [src["emb"][idx][:, np.isin(src["time"], [0, 5, 10, 15, 20])], db["goal"][:, None]], axis=1
    )
    assert np.array_equal(Z[:, 0], db["z"]) and Z.shape[1] == 6
    ep, t = np.indices((len(tr), 6))
    basis = Slow()(Z[tr].reshape(-1, 192), ep.ravel(), 5 * t.ravel(), 5)
    P = basis.projector(2.0)
    assert torch.isfinite(P).all()
    z = torch.tensor(Z, device=dev, dtype=torch.float32)
    st = np.load(R / f"cache/{base}/42.npz")
    a = torch.tensor(
        ((db["u"] - st["mu"]) / st["sd"]).reshape(len(z), -1), device=dev, dtype=torch.float32
    )
    net = PriorNet(192, a.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3.0e-4, weight_decay=1e-4)
    train = torch.tensor(tr, device=dev)
    val = torch.tensor(va, device=dev)

    def loss(ix, g):
        mu, lsd = net(z[ix, 0], z[ix, g])
        return (0.5 * ((a[ix] - mu) / lsd.exp()) ** 2 + lsd).mean()

    best = np.inf
    nsteps = 2000
    for step in range(1, nsteps + 1):
        opt.param_groups[0]["lr"] = (
            3e-4 * min(1.0, step / 100) * 0.5 * (1 + math.cos(math.pi * step / nsteps))
        )
        ix = train[torch.randint(len(train), (512,), device=dev)]
        err = loss(ix, torch.randint(1, 6, (len(ix),), device=dev))
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                score = float(loss(val, 5))
                if score < best:
                    best = score
                    torch.save(
                        dict(
                            net=net.state_dict(), P=P, step=step, score=score, ntr=len(tr), nva=len(va)
                        ),
                        dst.with_suffix(".tmp"),
                    )
            if step % 500 == 0:
                print(e, k, step, best, time.ctime(), flush=True)
    dst.with_suffix(".tmp").replace(dst)


if __name__ == "__main__":
    i = int(sys.argv[1])
    fit(
        "pusht" if i < 5 else ["tworooms", "twolong", "cube", "reacher"][i - 5],
        i if i < 5 else 0,
        "cuda:" + str((i + 3) % 8),
    )
