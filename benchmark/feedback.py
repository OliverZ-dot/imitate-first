"""Read logged observations at two decision times. No action is sent anywhere."""

import numpy as np
import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

R = Path(__file__).resolve().parent / "feedback"
D = R.parents[1] / "resolve/long_real"
arms = np.r_[0:6, 7:13]
grip = np.array([6, 13])


def prepare():
    from resolve.long_data import LOCAL, pq, pa

    R.mkdir(exist_ok=True)
    d = np.load(D / "task.npz")
    meta = pq.read_table(LOCAL / "meta/episodes/chunk-000/file-000.parquet")
    tables = pa.concat_tables(
        [pq.read_table(path) for path in sorted((LOCAL / "data/chunk-000").glob("*.parquet"))]
    )
    origin = d["frame"] + np.asarray(meta["dataset_from_index"])[:, None]
    data = dict(split=d["split"], frame=d["frame"], family=d["family"])
    rows = origin[..., None] + np.arange(-60, 61)
    assert np.all(np.asarray(tables["episode_index"])[rows] == np.arange(500)[:, None, None])

    def read(name):
        return tables[name].combine_chunks().values.to_numpy().reshape(-1, 14)

    for key, name in [("observation.velocity", "v"), ("observation.state", "x"), ("action", "u")]:
        t = read(key)[rows[:, :, 5:-1:6] if name == "u" else rows[:, :, ::6]]
        np.testing.assert_array_equal(t[..., arms], d[name])
        assert np.isfinite(t).all()
        data[name] = t.reshape(16000, *t.shape[2:])
    z = np.load(D / "dino.npz")["z"]
    assert np.isfinite(z).all()
    np.save(R / "rgb.npy", z.reshape(16000, 5, -1))
    np.savez(R / "data.npz", **data)


def split(d, s):
    return [np.flatnonzero(np.repeat(d["split"][s], 32) == i) for i in range(3)]


def predict(args):
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    s, arm, seed = args
    path = R / f"{s}-{arm}-{seed}.npz"
    if path.exists():
        return
    torch.manual_seed(82150 + seed)
    rng = np.random.default_rng(38195 + seed)
    d = np.load(R / "data.npz")
    u, x, v = [d[k] for k in "uxv"]
    tr, va, te = split(d, s)
    j = 10 if arm == "open" else 15
    # Every plan receives the five previous commands (last at current tick - 1).
    a = u[:, j - 1]
    h = [a, u[:, j - 5 : j] - a[:, None], x[:, j - 4 : j + 1] - a[:, None], v[:, j - 4 : j + 1]]
    z = np.load(R / "rgb.npy", mmap_mode="r")
    if arm != "state":
        h.append(z[:, j // 5])
        if arm != "camera":
            h.append(z[:, 4] - z[:, j // 5])
    feat = np.concatenate([q.reshape(len(a), -1) for q in h], axis=1)
    fm = feat[tr].mean(0)
    fs = feat[tr].std(0).clip(0.0001)
    X = torch.from_numpy(((feat - fm) / fs).clip(-6.0, 6.0)).float()
    target = u[:, j:] - a[:, None]
    unit = (u[tr, 19] - u[tr, 14]).std(0).clip(0.0001)
    Y = torch.from_numpy(target / unit).flatten(1).float()
    net = nn.Sequential(
        nn.Linear(X.shape[1], 384),
        nn.LayerNorm(384),
        nn.SiLU(),
        nn.Linear(384, 256),
        nn.SiLU(),
        nn.Linear(256, Y.shape[1]),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
    best = np.inf
    ids = np.r_[va, te]
    for it in range(1800):
        batch = rng.choice(tr, 256, replace=False)
        opt.param_groups[0]["lr"] = 0.001 * (0.02 + 0.98 * np.cos(np.pi * it / 3600) ** 2)
        loss = (net(X[batch]) - Y[batch]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (it + 1) % 100:
            continue
        with torch.no_grad():
            val = float((net(X[va]) - Y[va]).square().mean())
            if val < best:
                best = val
                step = it + 1

                def pred(x):
                    return net(x).numpy().reshape(len(ids), -1, 14) * unit + a[ids, None]

                out = pred(X[ids])
                if arm == "goal":
                    other = ids // 32 * 32 + (ids + 16) % 32
                    assert np.all(other // 32 == ids // 32)
                    xx = feat[ids].copy()
                    xx[:, -384:] = z[other, 4] - z[ids, 3]
                    wrong = pred(torch.from_numpy(((xx - fm) / fs).clip(-6.0, 6.0)).float())
                else:
                    wrong = np.array([])
    np.savez(path, pred=out, swap=wrong, ids=ids, step=step, score=best)
    print(args, step, best, flush=True)


def evaluate(s):
    d = np.load(R / "data.npz")
    tr, va, te = split(d, s)
    ids = np.r_[va, te]
    n = len(va)
    u = d["u"]
    unit = (u[tr, 19] - u[tr, 14]).std(0).clip(0.0001)

    def get(arm, k="pred"):
        rec = []
        for a in range(3):
            raw = np.load(R / f"{s}-{arm}-{a}.npz")
            np.testing.assert_array_equal(raw["ids"], ids)
            rec.append(raw[k])
        return np.mean(rec, 0)

    goal = u[ids, 15:20]
    past = u[ids, 14]
    op = get("open")
    pred = {
        "hold": np.repeat(past[:, None], 5, axis=1),
        "open": op[:, 5:],
        "shift": op[:, 5:] + (past - op[:, 4])[:, None],
        "state": get("state"),
        "camera": get("camera"),
        "goal": get("goal"),
        "swap": get("goal", "swap"),
    }
    label = ["within", "unseen"][s]
    fc = []
    for a in range(3):
        q = np.load(D / f"charts/{label}-dino-{a}.npz")
        np.testing.assert_array_equal(q["index"], te)
        np.testing.assert_array_equal(q["va"], va)
        f = np.concatenate([q["valid"], q["coordinates"]]) * q["unit"]
        fc.append(f[:, 3] - f[:, 2])
    anchor = past[:, arms] + np.mean(fc, 0)
    gains = {}
    for name in ("state", "goal"):
        base = pred[name]
        err = (goal - base)[:, :, arms]
        ramp = np.arange(1, 6)[None, :, None] / 5
        correction = ramp * (anchor - base[:, -1, arms])[:, None, :]
        a, b = err[:n] / unit[arms], correction[:n] / unit[arms]
        w = np.clip((a * b).sum() / (b * b).sum(), 0.0, 1.0)
        gains[name] = float(w)
        out = base.copy()
        out[:, :, arms] += w * correction
        pred[name + "_project"] = out
    errors = {}
    rng = np.random.default_rng(7303)
    for k, vv in pred.items():
        r = vv[n:] - goal[n:]
        errors[k] = (
            np.stack(
                [
                    np.mean(((r[:, :, arms] / unit[arms]) ** 2), axis=(1, 2)),
                    np.mean(abs(r[:, :, arms]), axis=(1, 2)),
                    np.mean(abs(r[:, -1, arms]), axis=1),
                    np.mean(abs(r[:, :, grip]), axis=(1, 2)),
                ],
                1,
            )
            .reshape(-1, 32, 4)
            .mean(1)
        )
    ep = te[::32] // 32
    assert len(ep) == 100
    boot = np.stack([rng.integers(0, 100, 100) for _ in range(10000)])
    res = {
        "gain": gains,
        "arms_nmse_mae_end_grip": {k: v.mean(0).tolist() for k, v in errors.items()},
        "interval": {},
    }
    for a, b in [
        ("goal", "open"),
        ("goal", "shift"),
        ("goal", "state"),
        ("goal", "camera"),
        ("goal", "swap"),
        ("goal_project", "goal"),
        ("state_project", "state"),
    ]:
        delta = errors[a][:, 0] - errors[b][:, 0]
        res["interval"][a + "-" + b] = [delta.mean(), *np.percentile(delta[boot].mean(1), [2.5, 97.5])]
    if s:
        res["families"] = {
            str(f): {k: v[d["family"][ep] == f, 0].mean() for k, v in errors.items()}
            for f in np.unique(d["family"][ep])
        }
    res["n"] = len(te)
    (R / f"{label}.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(
        R / f"{label}.npz",
        **{k: v[n:] for k, v in pred.items()},
        target=goal[n:],
        unit=unit,
        index=te,
        episode=ep,
        family=d["family"][ep],
    )


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prepare()
    elif sys.argv[1] == "model":
        with ProcessPoolExecutor(12) as p:
            list(
                p.map(
                    predict,
                    [
                        (s, a, i)
                        for s in [1, 0]
                        for a in ["goal", "state", "open", "camera"]
                        for i in range(3)
                    ],
                )
            )
    else:
        for s in (0, 1):
            evaluate(s)
