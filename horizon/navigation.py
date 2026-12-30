"""Check the same decision rule on long TwoRoom navigation with the earlier matched prior."""

from horizon.layout import *
import time


def run(slot):
    from horizon.engine import init
    from benchmark.run import Cost, make, swm, task, StandardScaler, Visual, evaluate, torch

    dev = init(slot)
    e = "tworooms"
    net = make(e, dev)
    for s in range(1, 4):
        t = task(e, s)
        assert int(t["offset"]) == 100
        sc = StandardScaler()
        sc.mean_ = t["mu"]
        sc.scale_ = t["sd"]
        sc.n_features_in_ = 2
        sc.var_ = sc.scale_**2
        for arm in ["splice", "splice_proj"]:
            dest = A / f"navigation/{arm}/{s}.npz"
            if dest.exists():
                continue
            with torch.inference_mode():
                c = Cost(e, net, dev, "pfi_proj" if arm == "splice_proj" else "pfi", 30, sc, s)
                solver = swm.planning.CEMSolver(
                    cost=c, batch_size=1, num_samples=300, n_steps=30, topk=30, seed=s, device=dev
                )
                c.change.setup(solver)
                search = solver.solve

                def solve(info_dict, init_action=None):
                    if c.change.plans * 25 < 100:
                        idx = info_dict["id"].long()
                        return dict(actions=c.change.mean[idx].cpu(), costs=[0.0] * len(idx))
                    return search(info_dict, init_action=init_action)

                solver.solve = solve
                policy = Visual(c, solver, sc)
                start = time.monotonic()
                y = evaluate(e, s, policy, 50)
                assert c.ns == int(y["active"][:, 75::25].sum()) * 45000
                bc = load(B / f"runs/{e}/0/bc/{s}.npz")
                for k in ["active", "actions", "state", "term"]:
                    np.testing.assert_allclose(
                        y[k][:, :75], bc[k][:, :75], equal_nan=True, atol=1e-5
                    )
                save(
                    dest,
                    **y,
                    sha=net.checksum,
                    emb=np.stack(policy.enc),
                    digest=policy.digest,
                    evals=c.ns,
                    arm=arm,
                    seed=s,
                    duration=time.monotonic() - start,
                )
                print(arm, s, y["hit"].sum(), round(time.monotonic() - start), flush=True)


def report():
    from horizon.report import publish, delta

    rows = []

    def files(m):
        return [
            load(
                A / f"navigation/{m}/{s}.npz"
                if m.startswith("splice")
                else B / f"runs/tworooms/{0 if m == 'bc' else 30}/{m}/{s}.npz"
            )
            for s in range(1, 4)
        ]

    ref = files("pfi")
    b = np.concatenate([t["hit"] for t in ref])
    g = np.concatenate([load(B / f"cache/tworooms/{s}.npz")["group"] for s in range(1, 4)])
    for m in ["bc", "pfi", "pfi_proj", "delay_pfi_proj", "splice", "splice_proj"]:
        xs = files(m)
        for x, y in zip(xs, ref):
            np.testing.assert_array_equal(x["rows"], y["rows"])
            np.testing.assert_array_equal(x["digest"][0], y["digest"][0])
        h = np.concatenate([t["hit"] for t in xs])
        rows.append(
            dict(
                arm=m,
                success=h.mean(),
                hits=h.sum(),
                n=len(h),
                predictions=sum(t["evals"] for t in xs) / len(h),
                **delta(h.astype(float) - b, g),
            )
        )
    publish("navigation", rows)
    alt = files("splice_proj")
    base = files("splice")
    blocks = []
    for j, (a, b) in enumerate(zip(base, alt), 1):
        q = load(B / f"cache/tworooms/{j}.npz")
        for k in ["state", "actions", "term", "active"]:
            np.testing.assert_allclose(a[k][:, :75], b[k][:, :75], equal_nan=True, atol=1.0e-6)
        x = a["state"][:, 74, 0]
        goal = q["goal_pos_agent"][:, 0]
        for i in range(50):
            lab = (
                "already_hit"
                if not a["active"][i, 75]
                else "opposite"
                if (x[i] - 112) * (goal[i] - 112) < 0
                else "same"
            )
            blocks.append(
                dict(
                    seed=j, index=i, subset=lab, plain=int(a["hit"][i]), projected=int(b["hit"][i])
                )
            )
    publish("navigation_location", blocks)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]))
    report()
