"""Validation-only shrinkage by lead. No policy rollouts or new protocol claims."""

import numpy as np
import sys
from benchmark.feedback import split, arms, R, D
from benchmark.stats import load, savecsv, ci


def prepare(s, label):
    d = load(R / "data.npz")
    tr, va, te = split(d, s)
    ids = np.r_[va, te]
    val = len(va)
    data = load(R / (label + ".npz"))
    np.testing.assert_array_equal(te, data["index"])
    arrays = {k: [] for k in ["state", "goal", "pair", "chart"]}
    for i in range(3):
        for a in ("state", "goal"):
            q = load(R / f"{s}-{a}-{i}.npz")
            np.testing.assert_array_equal(ids, q["ids"])
            arrays[a].append(q["pred"][:, :, arms])
        q = load(R / f"pair-{s}-{i}.npz")
        np.testing.assert_array_equal(ids, q["ids"])
        arrays["pair"].append(q["delta"])
        q = load(D / f"charts/{label}-dino-{i}.npz")
        np.testing.assert_array_equal(te, q["index"])
        np.testing.assert_array_equal(va, q["va"])
        f = np.concatenate((q["valid"], q["coordinates"])) * q["unit"]
        arrays["chart"].append(f[:, 3] - f[:, 2])
    out = dict(
        nval=val,
        unit=data["unit"][arms],
        target=d["u"][ids, 15:20][:, :, arms],
        anchor=d["u"][ids, 14][:, arms],
    )
    for k, v in arrays.items():
        out[k] = np.mean(v, axis=0)
    np.savez_compressed(R / f"prefix-{label}.npz", **out)


def run():
    rows = []
    stats = []
    weights = []
    for label in ("within", "unseen"):
        d = load(R / f"prefix-{label}.npz")
        src = load(R / f"{label}.npz")
        n = int(d["nval"])
        y = d["target"].astype(float)
        unit = d["unit"].astype(float)
        np.testing.assert_array_equal(y[n:], src["target"][:, :, arms])
        np.testing.assert_array_equal(d["anchor"][n:], src["hold"][:, 0, arms])

        def correct(name, base, change):
            a = (y[:n] - base[:n]) / unit
            b = change[:n] / unit
            scale = np.clip((a * b).sum((0, 2)) / (b * b).sum((0, 2)), 0, 1)
            weights.append(
                dict(split=label, method=name, **{f"w{i + 1}": w for i, w in enumerate(scale)})
            )
            return base + change * scale[None, :, None]

        u = d["state"].astype(float)
        g = d["goal"].astype(float)
        mix = correct("blend", u, g - u)
        options = {"linear": src["goal_project"][:, :, arms].astype(float), "state": u[n:]}
        for name, base in [("goal", g), ("blend", mix)]:
            options[name] = base[n:]
            for k in ("pair", "chart"):
                target = d["anchor"].astype(float) + d[k]
                offset = (target - base[:, -1])[:, None, :]
                options[name + "_" + k] = correct(name + "_" + k, base, offset)[n:]
        loss = {}
        for k, v in options.items():
            err = (((v - y[n:]) / unit) ** 2).mean(2)
            loss[k] = np.cumsum(err, axis=1) / np.arange(1, 6)
            rows.append(
                dict(
                    split=label,
                    method=k,
                    **{f"first_{i + 1}": w for i, w in enumerate(loss[k].mean(0))},
                )
            )
        for a, b in [
            ("goal_chart", "goal"),
            ("goal_chart", "linear"),
            ("goal_chart", "goal_pair"),
            ("blend", "goal"),
            ("blend_chart", "blend"),
            ("blend_chart", "blend_pair"),
            ("blend_chart", "linear"),
            ("blend_chart", "state"),
        ]:
            gap = (loss[a] - loss[b]).reshape(-1, 32, 5).mean(1)
            for i in (0, 1, 2, 3, 4):
                lo, hi = ci(gap[:, i], src["episode"])
                stats.append(
                    dict(
                        split=label,
                        method=a,
                        ref=b,
                        steps=i + 1,
                        delta=gap[:, i].mean(),
                        low=lo,
                        high=hi,
                        lower_error=int((gap[:, i] < 0).sum()),
                    )
                )
    savecsv("prefix", rows)
    savecsv("prefix_pairs", stats)
    savecsv("prefix_weights", weights)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        for s, label in enumerate(("within", "unseen")):
            prepare(s, label)
    run()
