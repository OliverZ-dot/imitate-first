"""Ledger of simulator calls, optimizer schedules and data access for each round."""

from horizon.report import *
from horizon.withheld import sample, eligible


def logs(k, r):
    return [json.loads(t) for t in (D / k / str(r) / "log.jsonl").read_text().splitlines()]


def trace_account(check=False):
    rows = []
    training = []
    collected = []
    chosen = 0
    for r, jobs in plan().items():
        for spec, s in jobs:
            home = D / f"collect/r{r}_{spec}_s{s}"
            t = load(home / "trace.npz")
            q = task(s, spec)
            np.testing.assert_array_equal(t["rows"], q["rows"])
            np.testing.assert_array_equal(t["perm"], q["perm"])
            assert not t["fixed"] and int(t["rounds"]) == 30
            np.testing.assert_array_equal((t["active"] & t["term"]).any(1), t["hit"])
            w = SPECS[spec][2]
            n = int(t["solves"])
            assert n == t["active"][:, w::25].sum()
            chosen += n
            collected.extend(q["ep"])
            rows.append(
                dict(
                    round=r,
                    spec=spec,
                    seed=s,
                    predictor=r - 1,
                    prior=r - 1 if r > 4 else 0,
                    successes=t["hit"].sum(),
                    live_steps=t["active"].sum(),
                    warm_steps=t["active"][:, :w].sum(),
                    replans=n,
                    replay_steps=9 * n * 25,
                    world_transitions=n * 30 * 300 * 5,
                    seconds=t["elapsed"],
                )
            )
            if check:
                v = load(home / "onpolicy.npz")
                mask = v["chosen"]
                assert mask.sum() == n and len(mask) == 9 * n and np.isfinite(v["z"]).all()
                assert (
                    np.isnan(v["pred_cost"][mask]).all()
                    and np.isfinite(v["pred_cost"][~mask]).all()
                )
                i, k = np.nonzero(t["active"][:, w::25])
                np.testing.assert_array_equal(
                    np.sort(i * 100 + k), np.sort(v["env"][mask] * 100 + v["k"][mask])
                )
                env = v["env"][mask, None]
                sg = v["k"][mask, None] * 25 + np.arange(25) + w
                keep = t["active"][env, sg]
                np.testing.assert_allclose(
                    t["actions"][env, sg][keep], v["act"][mask][keep], atol=1.0e-6
                )
        ad = json.loads((D / f"data/segments{r}/onpolicy.json").read_text())
        aj = json.loads((D / f"data/trajectories{r}/onpolicy.json").read_text())
        assert (
            ad["executed"] == chosen
            and ad["segments"] == 9 * chosen
            and aj["rows"] - aj["trajectories"] == 25 * chosen
        )
        assert ad["files"] == len(rows) == aj["files"]
        m = json.loads((D / f"predictor/{r}/meta.json").read_text())
        pp = logs("predictor", r)
        a = m["args"]
        assert (
            pp[-1]["step"] == m["total_steps"] == 30344
            and a["batch"] == 128
            and a["mix2"] == 0.25
            and a["epochs"] == 2
            and a["lr"] == 2.0e-4
        )
        cur = [t for t in rows if t["round"] == r]
        u = dict(
            round=r,
            sessions=len(jobs),
            episodes=50 * len(jobs),
            executed=sum(x["replans"] for x in cur),
            live_steps=sum(x["live_steps"] for x in cur),
            replay_steps=sum(x["replay_steps"] for x in cur),
            cumulative_plans=chosen,
            segments=ad["segments"],
            trajectories=aj["trajectories"],
            predictor_steps=pp[-1]["step"],
            demo_mse0=pp[0]["val_mse"],
            demo_mse=pp[-1]["val_mse"],
            replay_mse0=pp[0]["val2_mse"],
            replay_mse=pp[-1]["val2_mse"],
            predictor_seconds=float((D / f"predictor/{r}/DONE").read_text()),
        )
        if r > 3:
            pi = logs("prior", r)
            a = json.loads((D / f"prior/{r}/config.json").read_text())
            assert (
                pi[-1]["step"] == 40000
                and a["kmax"] == 75
                and a["kmax2"] == 200
                and a["mix2"] == 0.5
            )
            u.update(
                prior_steps=pi[-1]["step"],
                prior_demo_mse=pi[-1]["val_mse"],
                prior_replay_mse=pi[-1]["val2_mse"],
                prior_seconds=pi[-1]["elapsed_s"],
            )
        training.append(u)
    publish("training", training)
    publish("collection", rows)
    counts = {
        k: int(np.sum([x[k] for x in rows]))
        for k in ["live_steps", "warm_steps", "replans", "replay_steps", "world_transitions"]
    }
    print(counts)
    (T / "budget.json").write_text(json.dumps(counts, indent=2))
    visits = []
    ep_len = load(B / "cache/pusht/meta.npz")["lens"]
    n = len(ep_len)
    train = np.random.default_rng(0).permutation(n)[int(n * 0.02) :]
    for s, rows in sample():
        q = task(s, "off")
        assert np.isin(q["ep"], eligible()).all()
        np.testing.assert_array_equal(q["rows"], rows)
    for lab in ["off", "far", "held"]:
        settings = "off" if lab == "held" else lab
        raw = [task(s, settings) for s in (range(501, 511) if lab == "held" else range(1, 11))]
        ep = np.concatenate([q["ep"] for q in raw])
        g = np.concatenate([q["group"] for q in raw])
        visits.append(
            dict(
                spec=lab,
                n=len(ep),
                unique_eps=len(set(ep)),
                groups=len(set(g)),
                prior_train=np.isin(ep, train).sum(),
                collection_ep=np.isin(ep, collected).sum(),
                unique_rows=len(set(np.concatenate([q["rows"] for q in raw]))),
            )
        )
    publish("exposure", visits)


if __name__ == "__main__":
    trace_account("--deep" in sys.argv)
