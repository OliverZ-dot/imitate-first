"""Compute both world models' errors on the identical plans and simulator outcomes."""

from horizon.report import *


def infer(slot):
    from horizon.engine import init, Controller, torch

    dev = init(slot)
    with torch.inference_mode():
        for source in (0, 9):
            xs = [
                load(A / f"eval/P{source}-pi{source}-pfi-30-pair/off/{i}.npz") for i in range(1, 11)
            ]
            a = [load(A / f"audit/{source}/off/{i}.npz") for i in range(1, 11)]
            names = a[0]["names"]
            z, g = torch.tensor(np.concatenate([t["emb"][0] for t in xs]), device=dev).unbind(1)
            u = torch.tensor(
                np.concatenate([np.stack([t[k][:50] for k in names], 1) for t in xs]), device=dev
            )
            costs = {}
            for k in (0, 1, 3, 4, 6, 9):
                m = Controller(dev, k, 0, "pfi", 30, 1, "off")
                sc = m.score(z, g, u).cpu().numpy()
                assert np.isfinite(sc).all()
                if k == source:
                    np.testing.assert_allclose(
                        sc, np.concatenate([t["pred"] for t in a]), atol=0.0005, rtol=0.001
                    )
                costs[f"p{k}"] = sc
            save(
                A / f"rescore/{source}.npz",
                **costs,
                names=names,
                true=np.concatenate([v["true"] for v in a]),
                group=np.concatenate([v["group"] for v in a]),
            )


def summarize():
    rows = []
    for source in (0, 9):
        raw = load(A / f"rescore/{source}.npz")
        true = raw["true"]
        for k in (0, 1, 3, 4, 6, 9):
            pred = raw[f"p{k}"]
            for j, name in enumerate(raw["names"]):
                err = abs(pred[:, j] - true[:, j])
                ref = abs(raw["p0"][:, j] - true[:, j])
                rows.append(
                    dict(
                        source=source,
                        predictor=k,
                        plan=name,
                        mae=err.mean(),
                        mean_score=pred[:, j].mean(),
                        optimism=(true[:, j] - pred[:, j]).mean(),
                        rank_error=((pred[:, j] < pred[:, 0]) != (true[:, j] < true[:, 0])).mean(),
                        **delta(err - ref, raw["group"]),
                    )
                )
    publish("rescore", rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        infer(int(sys.argv[1]))
    summarize()
