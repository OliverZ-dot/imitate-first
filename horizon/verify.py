"""No learned inference needed. Validate provenance, saved traces and the empirical claims."""

from horizon.report import *
from horizon.finish import cases
from horizon.effects import file, ids
from horizon.withheld import sample, eligible
from horizon import jobs


def baseline():
    for f, meta in json.loads((R / "upstream.json").read_text()).items():
        content = (R / "vendor" / f).read_bytes()
        assert (
            hashlib.sha1(("blob %d\0" % len(content)).encode() + content).hexdigest() == meta["sha"]
        ), f

    def check(label, rows):
        assert len(rows) == len(set(map(tuple, rows)))
        assert json.loads((C / f"{label}.json").read_text()) == rows, label

    old = jobs.commit
    try:
        jobs.commit = check
        jobs.lists()
    finally:
        jobs.commit = old
    for seed, rows in sample():
        d = task(seed, "off")
        np.testing.assert_array_equal(rows, d["rows"])
        assert np.isin(d["ep"], eligible()).all()
    m = load(B / "cache/pusht/meta.npz")
    idx = np.repeat(np.arange(len(m["off"])), m["lens"])
    step = np.arange(len(idx)) - m["off"][idx]
    possible = {k: np.flatnonzero(step <= m["lens"][idx] - k - 1) for k in (25, 50, 75)}
    for spec, s in samples():
        q = task(s, spec)
        k = int(q["offset"])
        a = possible[k]
        rows = np.sort(np.random.default_rng(s).choice(a[:-1], 50, replace=False))
        np.testing.assert_array_equal(rows, q["rows"])
        np.testing.assert_array_equal(idx[rows], q["ep"])
        np.testing.assert_array_equal(idx[rows + k], q["ep"])
        np.testing.assert_array_equal(step[rows], q["steps"])
        np.testing.assert_array_equal(m["group"][idx[rows]], q["group"])
    print("Source blobs, run lists and query selection verified.", flush=True)


def check_saved(partial):
    expected = set(cases())
    expected.update(
        file("off", s, r, r, "clip_" + a, 0 if a == "bc" else 30)
        for r, a in [(0, "bc"), (0, "pfi"), (9, "pfi"), (0, "splice"), (0, "splice_proj")]
        for s in range(1, 11)
    )
    present = set((A / "eval").glob("*/*/*.npz"))
    assert present <= expected, present - expected
    if not partial:
        assert len(expected) == len(present) == 911, (
            len(present),
            next(iter(expected - present), None),
        )
    hashes = {}
    counts = defaultdict(int)
    offline = []
    for f in sorted(present):
        d = load(f)
        spec = f.parent.name
        arm = str(d["arm"])
        s = int(f.stem)
        pred, pi = int(d["predictor"]), int(d["prior"])
        mode = "pair" if d["fixed"] else "native"
        budget = int(d["rounds"])
        assert f.parents[1].name == f"P{pred}-pi{pi}-{arm}-{budget}-{mode}"
        assert str(d["spec"]) == spec and int(d["seed"]) == s
        q = task(s, spec)
        for k in ["rows", "perm"]:
            np.testing.assert_array_equal(d[k], q[k])
        warm = SPECS[spec][2]
        cap = int(q["cap"])
        active = d["active"]
        assert active.shape == (50, cap) and active[:, 0].all()
        assert np.isfinite(d["actions"][active]).all() and np.isfinite(d["state"][active]).all()
        term = d["term"] & active
        np.testing.assert_array_equal(term.any(1), d["hit"])
        np.testing.assert_array_equal(active[:, 1:], active[:, :-1] & ~term[:, :-1])
        err = d["state"] - q["goal_state"][:, None]
        test = (np.linalg.norm(err[:, :, :4], axis=2) < 20) & (
            np.abs(np.angle(np.exp(1j * err[:, :, 4]))) < np.pi / 9
        )
        np.testing.assert_array_equal(test & active, term)
        if d["fixed"]:
            h = hashes.setdefault((spec, s), d["digest"][0])
            assert d["digest"][0] == h
        if arm.startswith("clip_"):
            assert np.max(abs(d["actions"][active])) <= 1
        when, env = np.nonzero(active[:, warm::25].T)
        np.testing.assert_array_equal(when, d["k"])
        np.testing.assert_array_equal(env, d["ids"])
        assert len(env) == int(d["solves"])
        assert np.isfinite(d["selected"]).all()
        actions = d["selected"].reshape(-1, 25, 2).copy()
        actions *= q["sd"]
        actions += q["mu"]
        if arm.startswith("clip_"):
            np.clip(actions, -1, 1, out=actions)
        pos = warm + when[:, None] * 25 + np.arange(25)
        sel = active[env[:, None], pos]
        np.testing.assert_allclose(actions[sel], d["actions"][env[:, None], pos][sel], atol=2.0e-6)
        skip = (when + 1) * 25 < SPECS[spec][0] if "splice" in arm else np.zeros(len(when), bool)
        assert int(d["search_calls"]) == (np.sum(~skip) if budget else 0)
        if budget:
            np.testing.assert_array_equal(~skip, np.isfinite(d["anchor_score"]))
            np.testing.assert_array_equal(d["selected"][skip], d["anchor"][skip])
            if "splice_proj" in arm or arm in ["flow", "tube", "bridge", "delay"]:
                later = (when + 1) * 25 >= SPECS[spec][0]
                np.testing.assert_allclose(actions[later, -1], 0, atol=2e-6)
        if "splice" in arm and pred == pi and not arm.startswith("clip"):
            bc = file(spec, s, pred, pi, "bc")
            if bc.is_file():
                b = load(bc)
                stop = warm + SPECS[spec][0] - 25
                for k in ["actions", "active", "term", "state"]:
                    np.testing.assert_allclose(
                        d[k][:, :stop], b[k][:, :stop], equal_nan=True, atol=1.0e-6
                    )
        if (
            spec == "off"
            and s <= 10
            and d["fixed"]
            and not pred
            and not pi
            and arm in ["bc", "pfi"]
            and budget in [0, 30]
        ):
            old = load(B / f"paired/pusht/{budget}/full_{arm}/{s}.npz")
            offline.append(
                dict(
                    arm=arm,
                    seed=s,
                    old=old["hit"].sum(),
                    new=d["hit"].sum(),
                    changed=(old["hit"] != d["hit"]).sum(),
                )
            )
        counts[mode] += 50
    publish("previous", offline)
    print("Checked", len(present), "batches", dict(counts), flush=True)


def checks_other():
    for r in [0, 9]:
        for s in range(1, 11):
            m = load(A / f"matched/{r}/{s}.npz")
            q = load(file("off", s, r, r))
            for k in ["term", "active", "actions", "state"]:
                np.testing.assert_allclose(m[k][:, :25], q[k][:, :25], equal_nan=True, atol=1.0e-6)
            sim = load(A / f"audit/{r}/off/{s}.npz")
            np.testing.assert_array_equal(sim["selected_replay_first"], False)
            np.testing.assert_array_equal(sim["anchor_replay_first"], False)
            np.testing.assert_array_equal(sim["pfi"], q["hit"])
            assert np.isfinite(sim["true"]).all()
    tests = []
    for j in range(6):
        v = load(A / f"servo/fold{j}.npz")
        t = load(A / f"follow/fold{j}.npz")
        np.testing.assert_array_equal(t["episode"], v["test"] // 32)
        np.testing.assert_array_equal(v["test"], np.flatnonzero(np.repeat(v["part"], 32) == 2))
        if j:
            tests.extend(v["test"])
        assert all(np.isfinite(x).all() for x in v.values()) and all(
            np.isfinite(x).all() for x in t.values()
        )
    np.testing.assert_array_equal(np.sort(tests), np.arange(16000))
    print("Verified first-plan substitutions and all held-family windows.", flush=True)


if __name__ == "__main__":
    baseline()
    checks_other()
    check_saved("--partial" in sys.argv)
