"""Paired inference and integrity checks. Uses NumPy only, no simulator or network."""

from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, sys
import numpy as np

R = Path(__file__).resolve().parent
OUT = R / "tables"
ORDER = [
    "cem",
    "icem",
    "mppi",
    "sfa",
    "prior",
    "pfi",
    "pfi_proj",
    "lookup",
    "project",
    "combined",
    "sum",
    "settle",
    "first",
    "iwide",
    "box_cem",
    "box_project",
    "box_lookup",
    "box_combined",
    "bc",
    "direct",
    "knn",
]


def savecsv(name, rows):
    rows = list(rows)
    if not rows:
        return
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for d in rows:
            w.writerow(
                {
                    k: round(float(x), 7) if isinstance(x, (float, np.floating)) else x
                    for k, x in d.items()
                }
            )


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expected():
    d = defaultdict(set)
    for q in [
        "primary",
        "phys",
        "transfer",
        "policy",
        "long",
        "matched",
        "paired",
        "ablate",
        "box",
        "strictlong",
        "full",
        "delay",
        "delayfull",
        "delayroom",
    ]:
        for e, s, a, r in json.loads((R / (q + ".json")).read_text()):
            root = (
                "paired"
                if q in ("paired", "ablate", "box", "strictlong", "full", "delayfull")
                else "runs"
            )
            d[root, e, ("default" if s >= 42 else "long"), r, a].add(s)
    return d


def ci(x, g, n=10000):
    """Sample whole origin groups with replacement, count every row within them."""
    rng = np.random.default_rng(5148307)
    _, idx = np.unique(g, return_inverse=True)
    idx = idx.ravel()
    count = np.bincount(idx)
    tot = np.bincount(idx, weights=x)
    m = len(count)
    samples = []
    for i in range(0, n, 500):
        j = rng.integers(m, size=(min(500, n - i), m))
        samples.append(tot[j].sum(1) / count[j].sum(1))
    return np.percentile(np.concatenate(samples), [2.5, 97.5])


def moved(d):
    dx = d["goal_state"] - d["state"]
    angle = abs((dx[:, 4] + np.pi) % (2 * np.pi) - np.pi)
    return (np.linalg.norm(dx[:, 2:4], axis=1) >= 20) | (angle >= np.pi / 9)


def summary(strict=False):
    OUT.mkdir(exist_ok=True)
    planned = expected()
    agg = []
    each = []
    allraw = []
    rec = {}
    test = []
    pairs = []
    coverage = []
    poses = []
    pose_pairs = []
    missing = []
    keys = {}
    files = {}
    for key, seeds in sorted(planned.items()):
        root, e, spec, r, a = key
        base = R / root / e / str(r) / a
        absent = [s for s in seeds if not (base / f"{s}.npz").exists()]
        missing.extend((key, s) for s in absent)
        if absent:
            continue
        common = dict(run=root, task=e, scenario=spec, rounds=r, arm=a)
        rows = []
        for s in sorted(seeds):
            p = base / f"{s}.npz"
            d = load(p)
            t = load(R / f"cache/{e}/{s}.npz")
            files[str(p.relative_to(R))] = digest(p)
            keys.setdefault((e, s), (str(d["sha"]), d["digest"][0]))
            assert keys[e, s] == (str(d["sha"]), d["digest"][0]), p
            np.testing.assert_array_equal(d["rows"], t["rows"])
            assert (str(d["arm"]), str(d["env"]), int(d["seed"]), int(d["budget"])) == (a, e, s, r)
            v = d["active"]
            term = d["term"]
            hit = d["hit"]
            assert len(hit) == 50 and v[:, 0].all() and not np.any(v[:, 1:] & ~v[:, :-1])
            assert np.array_equal(hit, (term & v).any(1)) and np.all((term & v).sum(1) <= 1)
            assert np.all(v[:, 1:] == (v[:, :-1] & ~term[:, :-1]))
            assert hit.all() or v.shape[1] == int(t.get("cap", 50))
            assert int(d["evals"]) == int(v[:, ::25].sum()) * r * 300 * 5
            assert np.isfinite(d["actions"][v]).all()
            assert np.isfinite(d["emb"]).all()
            out = (np.abs(d["actions"]).max(2) > 1) & v
            if a.startswith("box") or a == "iwide":
                assert not out.any()
            if e == "pusht":
                delta = d["state"][:, :, :5].astype(float) - t["goal_state"][:, None, :5].astype(float)
                pos = np.linalg.norm(delta[:, :, :4], axis=2)
                ang = abs((delta[:, :, 4] + np.pi) % (2 * np.pi) - np.pi)
                oracle = (pos < 20) & (ang < np.pi / 9)
                bad = v & (term != oracle)
                if np.any(bad):
                    assert np.all(
                        (abs(pos - 20) < 0.0002) | (abs(ang - np.pi / 9) < 0.00001) | (~bad)
                    ), p
                focus = moved(t)
                block = v & (np.linalg.norm(delta[:, :, 2:4], axis=2) < 20) & (ang < np.pi / 9)
                assert not np.any(hit & ~block.any(1)), p
            else:
                focus = np.zeros(50, bool)
            h25 = (v[:, :25] & term[:, :25]).any(1)
            z = dict(
                ok=hit,
                h25=h25,
                grp=t["group"],
                index=t["rows"],
                s=np.full(50, s),
                steps=v.sum(1),
                cost=v[:, ::25].sum(1) * r * 1500,
                box=out.sum(1),
                hard=focus,
            )
            rows.append(z)
            if e == "pusht":
                z.update(block=block.any(1), block25=block[:, :25].any(1))
            each.append(
                dict(
                    **common,
                    seed=s,
                    hits=int(hit.sum()),
                    at25=int(h25.sum()),
                    executed=v.sum(),
                    over_box=out.sum(),
                    predictions=int(d["evals"]),
                    seconds=float(d["duration"]),
                )
            )
            for j in range(50):
                allraw.append(
                    dict(
                        **common,
                        seed=s,
                        index=t["rows"][j],
                        group=int(t["group"][j]),
                        hit=int(hit[j]),
                        first25=int(h25[j]),
                        steps=z["steps"][j],
                        n_out=int(z["box"][j]),
                        predictions=z["cost"][j],
                        object_change=int(focus[j]) if e == "pusht" else "",
                    )
                )
        z = {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}
        rec[key] = z
        g = z["grp"]
        ok = z["ok"]
        focus = z["hard"]
        agg.append(
            dict(
                **common,
                n=len(g),
                clusters=len(np.unique(g)),
                distinct_rows=len(np.unique(z["index"])),
                hits=ok.sum(),
                success=100 * ok.mean(),
                ref42=(100 * ok[z["s"] == 42].mean() if 42 in seeds else ""),
                at25=100 * z["h25"].mean(),
                mean_steps=z["steps"].mean(),
                mean_predictions=z["cost"].mean(),
                steps=z["steps"].sum(),
                over_box=z["box"].sum(),
                episodes_over_box=(z["box"] > 0).sum(),
            )
        )
        if e == "pusht":
            for label, idx in [("all", np.ones_like(focus)), ("moves", focus), ("small", ~focus)]:
                poses.append(
                    dict(
                        **common,
                        subset=label,
                        n=idx.sum(),
                        joint=ok[idx].sum(),
                        block_only=(z["block"] & ~ok)[idx].sum(),
                        missed=(~z["block"])[idx].sum(),
                        block_pct=100 * z["block"][idx].mean(),
                        block_first25=100 * z["block25"][idx].mean(),
                    )
                )
            for label, idx in [("moves", focus), ("small", ~focus)]:
                coverage.append(
                    dict(
                        **common,
                        subset=label,
                        n=idx.sum(),
                        hits=ok[idx].sum(),
                        success=100 * ok[idx].mean(),
                        at25=100 * z["h25"][idx].mean(),
                    )
                )
    if strict and missing:
        raise RuntimeError((len(missing), missing[:3]))
    contrasts = [
        ("delay_project", "cem"),
        ("delay_project", "project"),
        ("delay_pfi_proj", "pfi"),
        ("delay_pfi_proj", "pfi_proj"),
        ("delay_full_pfi_proj", "full_pfi"),
        ("delay_full_pfi_proj", "full_pfi_proj"),
        ("delay_full_pfi_proj", "full_bc"),
        ("full_pfi_proj", "full_pfi"),
        ("full_pfi", "full_bc"),
        ("full_pfi_proj", "full_bc"),
        ("combined", "full_pfi"),
        ("full_pfi", "cem"),
        ("project", "cem"),
        ("lookup", "cem"),
        ("combined", "cem"),
        ("combined", "lookup"),
        ("combined", "project"),
        ("project", "lookup"),
        ("project", "icem"),
        ("project", "mppi"),
        ("project", "sfa"),
        ("project", "pfi"),
        ("pfi_proj", "pfi"),
        ("pfi_proj", "prior"),
        ("pfi", "prior"),
        ("combined", "pfi"),
        ("combined", "sfa"),
        ("project", "direct"),
        ("project", "first"),
        ("project", "settle"),
        ("project", "sum"),
        ("box_project", "box_cem"),
        ("box_combined", "box_lookup"),
        ("box_combined", "box_cem"),
        ("box_project", "iwide"),
    ]
    cases = sorted(set(k[:4] for k in rec))
    for root, e, spec, r in cases:
        if not r:
            continue
        checks = [(a, r, b, r if b not in ("direct", "full_bc") else 0) for a, b in contrasts]
        if r == 3:
            checks.extend([(a, 3, "cem", 30) for a in ("project", "combined", "pfi_proj")])
        for a, ra, b, rb in checks:
            x = rec.get((root, e, spec, ra, a))
            y = rec.get((root, e, spec, rb, b))
            if x is None or y is None:
                continue
            for k in ("index", "s", "grp"):
                np.testing.assert_array_equal(x[k], y[k])
            if a.startswith("delay_") and (b.endswith("pfi") or b == "cem"):
                limit = 75 if e == "tworooms" else 25
                for seed in np.unique(x["s"]):
                    t1, t2 = [load(R / root / e / str(r) / arm / f"{seed}.npz") for arm in (a, b)]
                    ix = t1["active"][:, :limit] & t2["active"][:, :limit]
                    np.testing.assert_array_equal(
                        t1["actions"][:, :limit][ix], t2["actions"][:, :limit][ix]
                    )
                    if root == "paired":
                        np.testing.assert_array_equal(t1["active"][:, :25], t2["active"][:, :25])
                        np.testing.assert_array_equal(t1["state"][:, :25][ix], t2["state"][:, :25][ix])
            masks = [("all", np.ones(len(x["s"]), bool))]
            if e == "pusht" and (a, b) in [
                ("project", "cem"),
                ("combined", "lookup"),
                ("combined", "cem"),
                ("pfi_proj", "pfi"),
                ("full_pfi_proj", "full_pfi"),
                ("delay_pfi_proj", "pfi"),
                ("delay_full_pfi_proj", "full_pfi"),
                ("box_project", "box_cem"),
                ("box_combined", "box_lookup"),
            ]:
                masks += [("moves", x["hard"]), ("small", ~x["hard"])]
                for label, ix in masks:
                    for metric in ("block", "block25"):
                        obs = 100.0 * (x[metric][ix].astype(float) - y[metric][ix])
                        lo, hi = ci(obs, x["grp"][ix])
                        pose_pairs.append(
                            dict(
                                run=root,
                                scenario=spec,
                                subset=label,
                                arm=a,
                                rounds=ra,
                                ref=b,
                                ref_rounds=rb,
                                n=ix.sum(),
                                metric=metric,
                                pp=obs.mean(),
                                low=lo,
                                high=hi,
                                fix=(obs > 0).sum(),
                                breaks=(obs < 0).sum(),
                            )
                        )
            for mask, ix in masks:
                delta = 100.0 * (x["ok"][ix].astype(float) - y["ok"][ix])
                lo, hi = ci(delta, x["grp"][ix])
                sg = np.unique(x["s"][ix])
                per = np.array([delta[x["s"][ix] == u].mean() for u in sg])
                pairs.append(
                    dict(
                        run=root,
                        task=e,
                        scenario=spec,
                        subset=mask,
                        arm=a,
                        rounds=ra,
                        ref=b,
                        ref_rounds=rb,
                        n=ix.sum(),
                        clusters=len(np.unique(x["grp"][ix])),
                        pp=delta.mean(),
                        low=lo,
                        high=hi,
                        fix=(delta > 0).sum(),
                        breaks=(delta < 0).sum(),
                        wins=(per > 0).sum(),
                        ties=(per == 0).sum(),
                        seeds=len(sg),
                        seed_sd=per.std(ddof=1),
                        budget_ratio=x["cost"][ix].mean() / y["cost"][ix].mean() if rb else "",
                    )
                )
    for k, v in [
        ("summary", agg),
        ("seeds", each),
        ("rows", allraw),
        ("pairs", pairs),
        ("object", coverage),
        ("block", poses),
        ("block_pairs", pose_pairs),
    ]:
        savecsv(k, v)
    (OUT / "hashes.json").write_text(json.dumps(files, indent=1))
    (OUT / "pending.json").write_text(json.dumps(missing))
    print("complete files in complete cohorts", len(files), "individual files left", len(missing))


def legacy():
    d = [load(R / f"legacy/{s}.npz") for s in range(1441, 1444)]
    for q in d:
        np.testing.assert_array_equal(q["score"], np.nanmax(q["reward"], 1))
        np.testing.assert_array_equal(q["envseed"], 100000 + np.arange(50))
        assert np.all((q["score"] == 1) == q["hit"])
        assert np.all(np.isfinite(q["reward"]).sum(1)[~q["hit"]] == 300)
        np.testing.assert_array_equal(q["actions"][:50, :8], q["actions"][50:, :8])
    rows = []
    for key in ("score", "hit"):
        vals = np.stack([q[key].reshape(2, 50) for q in d]).astype(float)
        for k, row in enumerate([*vals, vals.mean(0)]):
            delta = row[1] - row[0]
            lo, hi = ci(delta, np.arange(50))
            rows.append(
                dict(
                    metric=key,
                    seed=k + 1441 if k < 3 else "pooled",
                    dp=row[0].mean(),
                    blend=row[1].mean(),
                    delta=delta.mean(),
                    low=lo,
                    high=hi,
                )
            )
    savecsv("legacy", rows)


if __name__ == "__main__":
    summary("--strict" in sys.argv)
    legacy()
