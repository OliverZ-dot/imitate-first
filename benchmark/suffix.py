"""Logged prefix diagnostics. Measure disagreement and command changes, with no device access."""

from benchmark.stats import R, load, ci, savecsv
import sys
import numpy as np
from benchmark.feedback import split, arms

F = R / "feedback"


def prepare():
    d = load(F / "data.npz")
    values = {}
    for s, name in enumerate(("within", "unseen")):
        tr, va, te = split(d, s)
        u = d["u"][
            tr,
            14:20,
            :,
        ][:, :, arms]
        values[name] = np.quantile(np.abs(np.diff(u, axis=1)), 0.99, axis=(0, 1))
        assert np.all(values[name] > 0)
    np.savez(F / "increments.npz", **values)


def summarize():
    rows = []
    paired = []
    for name in ("within", "unseen"):
        cutoff = load(F / "increments.npz")[name]
        d = load(F / (name + ".npz"))
        pred = {
            k: d[k].astype(float)[:, :, arms]
            for k in (
                "hold",
                "open",
                "shift",
                "state",
                "goal",
                "state_project",
                "goal_project",
                "target",
            )
        }
        pred["pair_project"] = load(F / ("control-" + name + ".npz"))["pred"].astype(float)
        target = pred["target"]
        anchor = pred["hold"][:, 0:1]
        unit = d["unit"][arms]
        mismatch = pred["shift"] - pred["open"]
        np.testing.assert_allclose(mismatch, np.repeat(mismatch[:, :1], 5, axis=1), atol=2.0e-6)
        dev = ((mismatch[:, 0] / unit) ** 2).mean(1)
        high = dev >= np.quantile(dev, 0.75)
        ep = np.repeat(d["episode"], 32)
        assert np.array_equal(ep, d["index"] // 32)
        errors = {}
        for k, v in pred.items():
            assert v.shape == target.shape
            err = (((v - target) / unit) ** 2).mean(2)
            errors[k] = err
            jumps = np.abs(np.diff(np.concatenate((anchor, v), axis=1), axis=1))
            over = jumps > cutoff
            worst = np.sort(err.mean(1))[-len(err) // 20 :]
            rows.append(
                dict(
                    split=name,
                    method=k,
                    **{f"step_{i + 1}": x for i, x in enumerate(err.mean(0))},
                    mean=err.mean(),
                    highest5=worst.mean(),
                    large_mismatch=err[high].mean(),
                    typical_mismatch=err[~high].mean(),
                    increment_exceed=100 * over.mean(),
                    windows_exceed=100 * over.any((1, 2)).mean(),
                )
            )
        for b in ("goal", "pair_project", "state_project"):
            gap = errors["goal_project"] - errors[b]
            for label, v, ix in [
                ("first", gap[:, 0], np.ones_like(high)),
                ("last", gap[:, -1], np.ones_like(high)),
                ("all", gap.mean(1), np.ones_like(high)),
                ("large", gap.mean(1), high),
                ("other", gap.mean(1), ~high),
            ]:
                lo, hi = ci(v[ix], ep[ix])
                paired.append(
                    dict(
                        split=name,
                        ref=b,
                        subset=label,
                        n=ix.sum(),
                        episodes=len(np.unique(ep[ix])),
                        delta=v[ix].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    savecsv("suffix", rows)
    savecsv("suffix_pairs", paired)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    summarize()
