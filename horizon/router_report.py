"""Predefined controls and paired checks. CPU-only, no fitting."""

from horizon.report import *
from horizon.jobs import scenarios
from horizon.effects import groups


def summaries():
    router = A / "routing"
    model = load(router / "rule.npz")
    assert set(np.unique(model["seed"])) == set(range(101, 311))
    cohorts = {"fresh": [(scenarios[i // 2], 601 + i) for i in range(10)]}
    cohorts.update({spec: [(spec, i) for i in range(1, 11)] for spec in scenarios})
    cohorts["held"] = [("off", i) for i in range(501, 511)]
    arms = ["basic", "suffix", "adaptive"]
    allrows = []
    drift = []
    details = []
    pairs = []
    for name, tests in cohorts.items():
        by = {k: [] for k in arms}
        for spec, seed in tests:
            q = task(seed, spec)
            w = SPECS[spec][2]
            ts = {arm: load(router / f"{arm}/{spec}/{seed}.npz") for arm in arms}
            baseline = ts["basic"]
            for arm, t in ts.items():
                assert int(t["rounds"]) == 3 and str(t["arm"]) == arm and bool(t["fixed"])
                assert t["digest"][0] == baseline["digest"][0]
                np.testing.assert_array_equal(t["perm"], q["perm"])
                np.testing.assert_array_equal(t["rows"], q["rows"])
                np.testing.assert_allclose(t["logit"], baseline["logit"], equal_nan=True, atol=1e-5)
                live = t["active"]
                term = t["term"] & live
                np.testing.assert_array_equal(t["hit"], term.any(1))
                np.testing.assert_array_equal(live[:, 1:], live[:, :-1] & ~term[:, :-1])
                error = t["state"] - q["goal_state"][:, None]
                joint = (np.linalg.norm(error[:, :, :4], axis=2) < 20) & (
                    np.abs(np.angle(np.exp(1j * error[:, :, 4]))) < np.pi / 9
                )
                np.testing.assert_array_equal(term, joint & live)
                assert np.isfinite(t["actions"][live]).all()
                expected = np.where(
                    live[:, w],
                    (t["logit"] >= 0).astype(int) if arm == "adaptive" else int(arm == "suffix"),
                    -1,
                )
                np.testing.assert_array_equal(t["route"], expected)
                due = SPECS[spec][0] - 25
                calls = np.where(
                    expected == 1, live[:, w + due :: 25].sum(1), live[:, w::25].sum(1)
                )
                np.testing.assert_array_equal(t["spent"], calls)
                if arm == "adaptive":
                    # For step one the random stream, order and initial observations are paired across controllers.
                    for i, ref in enumerate(arms[:2]):
                        mask = t["route"] == i
                        alt = ts[ref]
                        common = live & alt["active"]
                        u = np.abs(t["actions"] - alt["actions"])
                        gap = np.where(common[:, :, None], u, 0.0)[mask, w : w + 25].max((1, 2))
                        if i == 1:
                            # Imitation is independent of CEM sub-batch shape.
                            np.testing.assert_array_equal(gap, 0)
                        # Compare to the actual single-policy outcomes separately. Random
                        # streams diverge after a hit, and the first CEM matrix size changes.
                        d = t["hit"][mask].astype(int) - alt["hit"][mask].astype(int)
                        drift.append(
                            dict(
                                cohort=name,
                                spec=spec,
                                seed=seed,
                                branch=ref,
                                n=mask.sum(),
                                delta_count=(gap > 2.0e-5).sum(),
                                max_delta=gap.max(initial=0),
                                actual=t["hit"][mask].sum(),
                                matched=alt["hit"][mask].sum(),
                                outcome_changes=(d != 0).sum(),
                            )
                        )
                hit = t["hit"].astype(float)
                by[arm].append(
                    dict(
                        hit=hit,
                        calls=calls,
                        project=(expected == 1),
                        active=live[:, w],
                        excess=(live & (abs(t["actions"]) > 1).any(2)).any(1),
                    )
                )
                details.append(
                    dict(
                        cohort=name,
                        spec=spec,
                        seed=seed,
                        arm=arm,
                        hits=int(hit.sum()),
                        projected=int((expected == 1).sum()),
                        predictions=calls.mean() * 4500,
                    )
                )
        allm = {k: stack(v) for k, v in by.items()}
        for arm, t in allm.items():
            allrows.append(
                dict(
                    cohort=name,
                    arm=arm,
                    n=len(t["hit"]),
                    rate=t["hit"].mean(),
                    projected=t["project"].sum(),
                    decisions=t["active"].sum(),
                    outside=t["excess"].mean(),
                    transitions=t["calls"].mean() * 4500,
                )
            )
        for method, ref in [("adaptive", "basic"), ("adaptive", "suffix"), ("suffix", "basic")]:
            d = allm[method]["hit"] - allm[ref]["hit"]
            if name == "fresh":
                # Retain the exact scenario proportions. Two seeds per scenario, sampling two with replacement.
                seed_means = d.reshape(5, 2, 50).mean(2)
                choices = np.array(list(itertools.product([0, 1], repeat=10))).reshape(-1, 5, 2)
                z = seed_means[np.arange(5)[None, :, None], choices].mean((1, 2))
                lo, hi = np.percentile(z, [2.5, 97.5])
                interval = dict(delta=d.mean(), low=lo, high=hi)
            else:
                interval = delta(d, groups(name))
            pairs.append(
                dict(
                    cohort=name,
                    arm=method,
                    ref=ref,
                    gained=int((d > 0).sum()),
                    lost=int((d < 0).sum()),
                    **interval,
                )
            )
    publish("router_drift", drift)
    publish("router", allrows)
    publish("router_seeds", details)
    publish("router_pairs", pairs)
    print("All 210 runs, assignments, budgets and paired first plans checked.")


if __name__ == "__main__":
    summaries()
