"""Decompose search, predictor adaptation and distillation on the same initial observations."""

from horizon.report import *
import functools


def ids(spec):
    return range(501, 511) if spec == "held" else range(1, 11)


def file(spec, seed, p, pi, arm="pfi", n=30):
    return (
        A
        / f"eval/P{p}-pi{pi}-{arm}-{0 if arm in ('bc', 'clip_bc') else n}-pair"
        / ("off" if spec == "held" else spec)
        / f"{seed}.npz"
    )


@functools.lru_cache(maxsize=100)
def read(spec, p, pi, arm="pfi", n=30):
    paths = [file(spec, i, p, pi, arm, n) for i in ids(spec)]
    if not all(f.is_file() for f in paths):
        return None
    data = [load(f) for f in paths]
    d = dict(
        hit=np.concatenate([t["hit"] for t in data]).astype(float),
        first=np.concatenate([t["term"][:, :25].any(1) for t in data]).astype(float),
        digest=np.stack([t["digest"][0] for t in data]),
        calls=np.concatenate(
            [
                np.bincount(t["ids"][np.isfinite(t["anchor_score"])], minlength=50)
                if "anchor_score" in t
                else np.zeros(50)
                for t in data
            ]
        ),
    )
    if arm not in ("bc", "clip_bc"):
        sd = []
        for t in data:
            keep = t["k"] == 0
            a = np.full(50, np.inf)
            a[t["ids"][keep]] = t["std"][keep].mean((1, 2))
            sd.append(a)
        d["sd"] = np.concatenate(sd)
    return d


def groups(spec):
    return np.concatenate(
        [
            np.full(50, s)
            if spec == "cross"
            else task(s, "off" if spec == "held" else spec)["group"]
            for s in ids(spec)
        ]
    )


def matched():
    out = []
    detail = []
    for r in (0, 9):
        paths = [A / f"matched/{r}/{i}.npz" for i in ids("off")]
        if not all(f.exists() for f in paths):
            continue
        g = groups("off")
        a = stack(
            [
                {k: v for k, v in load(A / f"audit/{r}/off/{s}.npz").items() if k != "names"}
                for s in ids("off")
            ]
        )
        m = np.concatenate([load(f)["hit"] for f in paths]).astype(float)
        b = read("off", r, r, "bc")["hit"]
        p = read("off", r, r)["hit"]
        np.testing.assert_array_equal(a["bc"], b)
        np.testing.assert_array_equal(a["pfi"], p)
        u = read("off", r, r, "splice")
        v = read("off", r, r, "splice_proj")
        items = {"BC_then_BC": b, "CEM_then_BC": m, "CEM_then_CEM": p}
        if u is not None:
            items.update(BC_then_CEM=u["hit"])
        if v is not None:
            items.update(BC_then_projected_CEM=v["hit"])
        for name, x in items.items():
            k = int(name.startswith("CEM")) * 3
            out.append(
                dict(
                    round=r,
                    method=name,
                    rate=x.mean(),
                    first=a["first"][:, k].mean(),
                    win=int((x > b).sum()),
                    loss=int((x < b).sum()),
                    **delta(x - b, g),
                )
            )
        better = a["true"][:, 3] < a["true"][:, 0]
        both = ~(a["first"][:, 0] | a["first"][:, 3])
        selectors = {
            "all": np.ones(len(g), bool),
            "lower_real_cost": better,
            "higher_real_cost": ~better,
            "neither_solved_at_25": both,
            "both_lower_and_unsolved": better & both,
            "improved_block_distance": a["block"][:, 3] < a["block"][:, 0],
            "improved_pusher_worse_block": (a["agent"][:, 3] < a["agent"][:, 0])
            & (a["block"][:, 3] >= a["block"][:, 0]),
        }
        for lab, i in selectors.items():
            if i.any():
                detail.append(
                    dict(
                        round=r,
                        subset=lab,
                        n=i.sum(),
                        bc=b[i].mean(),
                        switch=m[i].mean(),
                        drift=(m[i] != a["completed"][i, 3]).sum(),
                        **delta(m[i] - b[i], g[i]),
                    )
                )
    publish("switch", out)
    publish("conditional", detail)


def factorial():
    rows = []
    for spec in ["off", "cross"]:
        g = groups(spec)
        ref = [read(spec, p, pi) for p, pi in [(0, 0), (9, 0), (0, 9), (9, 9)]]
        if any(x is None for x in ref):
            continue
        for d in ref[1:]:
            np.testing.assert_array_equal(ref[0]["digest"], d["digest"])
        a, b, c, d = [y["hit"] for y in ref]
        for k, diff in {
            "predictor_pi0": b - a,
            "predictor_pi9": d - c,
            "distill_P0": c - a,
            "distill_P9": d - b,
            "interaction": d - b - c + a,
            "total": d - a,
            "predictor_average": (d - c + b - a) / 2,
            "distill_average": (d - b + c - a) / 2,
        }.items():
            rows.append(dict(spec=spec, effect=k, **delta(diff, g)))
    publish("factorial", rows)


def route():
    out = []
    for spec in ["off", "cross", "far", "p3", "p10", "held"]:
        g = groups(spec)
        proj = read(spec, 0, 0, "splice_proj")
        if proj is None:
            continue
        base = read(spec, 0, 0)
        for r in [0, 9]:
            pfi = read(spec, r, r)
            if pfi is None:
                continue
            np.testing.assert_array_equal(proj["digest"], pfi["digest"])
            choose = base["sd"] <= 0.30
            y = np.where(choose, proj["hit"], pfi["hit"])
            out.append(
                dict(
                    spec=spec,
                    fallback=r,
                    committed=choose.sum(),
                    rate=y.mean(),
                    reference=pfi["hit"].mean(),
                    projected=proj["hit"].mean(),
                    transitions=np.where(choose, proj["calls"], pfi["calls"]).mean() * 45000,
                    **delta(y - pfi["hit"], g),
                )
            )
    publish("route", out)


if __name__ == "__main__":
    matched()
    factorial()
    route()
