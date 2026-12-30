"""Simulator-free result aggregation. Only complete seed sets are reported as tests."""

from horizon.layout import *
from benchmark.stats import ci, moved
from collections import defaultdict
import csv, itertools

T = R / "tables"
T.mkdir(parents=True, exist_ok=True)


def publish(label, rows):
    rows = list(rows)
    if not rows:
        return
    dest = T / (label + ".csv")
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with dest.with_suffix(".part").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
    dest.with_suffix(".part").replace(dest)


def delta(d, g, n=10000):
    lo, hi = ci(d, g, n)
    return {"delta": d.mean(), "low": lo, "high": hi}


def parse(p):
    raw = load(p)
    spec = str(raw["spec"])
    seed = int(raw["seed"])
    q = task(seed, spec)
    label = p.parents[1].name
    np.testing.assert_array_equal(raw["rows"], q["rows"])
    np.testing.assert_array_equal(raw["perm"], q["perm"])
    warm = SPECS[spec][2]
    alive = raw["active"]
    reached = raw["term"] & alive
    np.testing.assert_array_equal(raw["hit"], reached.any(1))
    assert reached.shape == (50, int(q["cap"]))
    st = raw["state"] - q["goal_state"][:, None]
    obj = (np.linalg.norm(st[:, :, 2:4], axis=-1) < 20) & (
        np.abs(np.angle(np.exp(1j * st[:, :, 4]))) < np.pi / 9
    )
    assert np.array_equal((obj & (np.linalg.norm(st[:, :, :4], axis=-1) < 20) & alive), reached)
    act = raw["actions"]
    excess = (np.abs(act) > 1).any(2) & alive
    if warm:
        np.testing.assert_array_equal(
            act[:, :warm].transpose(1, 0, 2)[alive[:, :warm].T],
            np.random.default_rng(10000 + seed)
            .uniform(-1, 1, (warm, 50, 2))
            .astype(np.float32)[alive[:, :warm].T],
        )
    return dict(
        seed=np.full(50, seed),
        rows=q["rows"],
        group=q["group"],
        moved=moved(q),
        hit=raw["hit"],
        obj=(obj & alive).any(1),
        steps=alive.sum(1),
        first=reached[:, : warm + 25].any(1),
        out=excess.any(1),
        digest=np.full(50, str(raw["digest"][0])),
        solves=np.full(50, int(raw["solves"]) / 50),
        calls=np.full(50, int(raw["search_calls"]) / 50),
        transitions=np.full(50, int(raw["search_calls"]) * int(raw["rounds"]) * 300 * 5 / 50),
        seconds=np.full(50, float(raw["elapsed"]) / 50),
    )


def stack(xs):
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}


def row(d):
    m = d["moved"]
    return dict(
        n=len(m),
        wins=int(d["hit"].sum()),
        rate=d["hit"].mean(),
        hard_n=int(m.sum()),
        hard=d["hit"][m].mean() if m.any() else np.nan,
        easy=d["hit"][~m].mean() if (~m).any() else np.nan,
        **{
            k: d[k].mean()
            for k in ["obj", "first", "out", "steps", "calls", "transitions", "seconds"]
        },
    )


def group(d, spec):
    return d["seed"] if spec == "cross" else d["group"]


def summary(dev=False, held=False):
    store = {}
    partial = []
    rows = []
    pairs = []
    by = []
    for folder in sorted((A / "eval").glob("*/*")):
        label, spec = folder.parent.name, folder.name
        want = set(
            range(501, 511)
            if held
            else range(401, 404)
            if dev
            else range(42, 52)
            if spec == "near"
            else range(1, 11)
        )
        ids = sorted(set(int(p.stem) for p in folder.glob("*.npz")) & want)
        if not ids:
            continue
        x = [parse(folder / f"{s}.npz") for s in ids]
        base = dict(label=label, spec=spec)
        for i, t in zip(ids, x):
            by.append(dict(**base, seed=i, **row(t)))
        d = stack(x)
        if len(ids) < len(want):
            partial.append(dict(**base, **row(d)))
            continue
        g = group(d, spec)
        seeds = np.array([t["hit"].mean() for t in x])
        rows.append(dict(**base, **row(d), seed_sd=seeds.std(ddof=1), clusters=len(set(g))))
        store[label, spec] = d
    for (label, spec), d in store.items():
        if label.endswith("native"):
            continue
        p, pi = label.split("-")[:2]
        refs = [
            f"{p}-{pi}-bc-0-pair",
            f"{p}-{pi}-pfi-30-pair",
            "P0-pi0-bc-0-pair",
            "P0-pi0-pfi-30-pair",
            "P9-pi9-pfi-30-pair",
            "P9-pi9-bc-0-pair",
        ]
        if p == "P9" and pi == "pi9":
            refs += ["P0-pi9-pfi-30-pair", "P9-pi0-pfi-30-pair"]
        refs += [
            f"{p}-{pi}-splice-30-pair",
            f"{p}-{pi}-pfi-3-pair",
            f"{p}-{pi}-splice-3-pair",
            "P0-pi0-splice_proj-30-pair",
        ]
        if label.startswith("P0-pi0-splice_proj-30"):
            refs += ["P0-pi0-delay-30-pair"]
        if "-clip_" in label:
            refs = [
                "P0-pi0-clip_bc-0-pair",
                "P0-pi0-clip_pfi-30-pair",
                "P0-pi0-clip_splice-30-pair",
                "P9-pi9-clip_pfi-30-pair",
                label.replace("-clip_", "-"),
            ]
        for ref in dict.fromkeys(refs):
            if ref == label or (ref, spec) not in store:
                continue
            b = store[ref, spec]
            for k in ["rows", "group", "seed", "digest"]:
                np.testing.assert_array_equal(d[k], b[k])
            for subset, sel in [("all", np.ones(len(d["group"]), bool)), ("moved", d["moved"])]:
                if not sel.any() or np.all(sel) and subset == "moved":
                    continue
                diff = (d["hit"].astype(int) - b["hit"])[sel]
                pairs.append(
                    dict(
                        label=label,
                        spec=spec,
                        reference=ref,
                        subset=subset,
                        n=len(diff),
                        gained=int((diff > 0).sum()),
                        lost=int((diff < 0).sum()),
                        **delta(diff, group(d, spec)[sel], 1000 if dev else 10000),
                    )
                )
    tag = "held_" if held else "dev_" if dev else ""
    for key, b in zip(["summary", "pending", "seeds", "pairs"], [rows, partial, by, pairs]):
        publish(tag + key, b)
    if not partial and (T / (tag + "pending.csv")).exists():
        (T / (tag + "pending.csv")).write_text("label,spec,n\n")
    return rows


def audit():
    out = []
    pair = []
    checks = []
    for d in sorted((A / "audit").glob("*/*")):
        paths = [d / f"{s}.npz" for s in range(1, 11)]
        if not all(p.exists() for p in paths):
            continue
        xs = [load(p) for p in paths]
        plans = xs[0]["names"]
        for x in xs:
            np.testing.assert_array_equal(x.pop("names"), plans)
        x = stack(xs)
        spec = d.name
        g = x["group"] if spec != "cross" else np.repeat(np.arange(10), 50)
        key = dict(round=int(d.parent.name), spec=spec)
        check = dict(key)
        for k, v in x.items():
            if "replay" in k:
                check[k] = int(v.sum())
            if "drift" in k or "act_delta" in k:
                check[k] = np.nanquantile(v, 0.99)
        checks.append(dict(**check, start_gap=float(x["start_obs_gap"].mean())))
        for j, name in enumerate(plans):
            vals = {k: v[:, j].mean() for k, v in x.items() if v.ndim == 2 and k != "when"}
            good = x["pred"][:, j] < x["pred"][:, 0]
            true = x["true"][:, j] < x["true"][:, 0]
            out.append(
                dict(
                    **key,
                    plan=name,
                    n=len(g),
                    **vals,
                    optimism=vals["true"] - vals["pred"],
                    pred_win=good.mean(),
                    true_win=true.mean(),
                    false_win=(good & ~true).mean(),
                    bc=x["bc"].mean(),
                    pfi=x["pfi"].mean(),
                )
            )
            if j == 0:
                continue
            for metric in [
                "pred",
                "true",
                "block",
                "agent",
                "block_hit",
                "first",
                "completed",
                "sfa_error",
            ]:
                gap = x[metric][:, j].astype(float) - x[metric][:, 0]
                pair.append(dict(**key, plan=name, metric=metric, **delta(gap, g)))
    for k, t in [("mechanism", out), ("mechanism_pairs", pair), ("drift", checks)]:
        publish(k, t)


def robot():
    rows = []
    pairs = []
    fams = []
    data = [load(SV) for SV in sorted((A / "servo").glob("fold*.npz"))]
    if len(data) != 6:
        return
    for kind, folds in [("within", data[:1]), ("unseen", data[1:2]), ("rotation", data[1:])]:

        def concat(k):
            return np.concatenate([x[k] for x in folds])

        def broad(k):
            return np.concatenate([np.broadcast_to(x[k], (len(x["test"]), 14)) for x in folds])[
                :, None, :
            ]

        s = broad("scale")
        episode = concat("test") // 32
        family = concat("family")
        assert len(np.unique(episode)) * 32 == len(episode)
        refx, refu = concat("refx"), concat("refu")
        arm = np.r_[0:6, 7:13]
        grip = [6, 13]
        allscores = {}
        for k in sorted(k for k in folds[0] if k.endswith("_u")):
            tag = k[:-2]
            u = concat(k)
            a = ((u - refu) / s) ** 2
            step = np.abs(np.diff(np.concatenate([concat("u0")[:, None], u], 1), axis=1))
            metrics = dict(
                command=a[:, :, arm].mean((1, 2)),
                first=a[:, 0, arm].mean(1),
                last=a[:, -1, arm].mean(1),
                gripper=np.abs(u - refu)[:, :, grip].mean((1, 2)),
                outside=(step[:, :, arm] > broad("support")[:, :, arm]).mean((1, 2)),
            )
            if tag + "_x" in folds[0]:
                x = concat(tag + "_x")
                se = (((x - refx) / s) ** 2)[:, :, arm]
                metrics.update(
                    track=se.mean((1, 2)),
                    terminal=se[:, -1].mean(1),
                    mae=np.abs(x - refx)[:, :, arm].mean((1, 2)),
                    grip_x=np.abs(x - refx)[:, :, grip].mean((1, 2)),
                )
            allscores[tag] = metrics
            rows.append(
                dict(
                    part=kind,
                    arm=tag,
                    episodes=len(episode) // 32,
                    **{a: b.mean() for a, b in metrics.items()},
                    p95_episode=np.percentile(
                        metrics.get("track", metrics["command"]).reshape(-1, 32).mean(1), 95
                    ),
                )
            )
            for fam in np.unique(family):
                fams.append(
                    dict(
                        part=kind,
                        arm=tag,
                        family=fam,
                        **{a: b[family == fam].mean() for a, b in metrics.items()},
                    )
                )
        for tag, metrics in allscores.items():
            if "goal" not in tag or "_open" in tag:
                continue
            refs = [tag[:-6]] if tag.endswith("_coord") else [tag.replace("_goal", "_state")]
            if not tag.startswith("teacher"):
                refs += [tag.split("_goal")[0].replace("stale", "clean") + "_goal_open"]
            for ref in refs:
                for k in ["command", "track", "terminal", "first", "gripper"]:
                    if k not in metrics:
                        continue
                    vals = (metrics[k] - allscores[ref][k]).reshape(-1, 32).mean(1)
                    pairs.append(
                        dict(
                            part=kind,
                            arm=tag,
                            ref=ref,
                            metric=k,
                            **delta(vals, np.arange(len(vals)), 5000),
                        )
                    )
    publish("robot", rows)
    publish("robot_pairs", pairs)
    publish("robot_family", fams)


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["test", "dev", "held", "audit", "robot"]:
        if arg in ["test", "dev", "held"]:
            summary(arg == "dev", arg == "held")
        elif arg == "audit":
            audit()
        elif arg == "robot":
            robot()
