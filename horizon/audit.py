"""Offline intervention on the first plan only. Neither simulation nor oracle labels go to a planner."""

from horizon.policy import *
from benchmark.visual import tr

NAMES = ["anchor", "at3", "at10", "selected", "best"]


def out_file(r, spec, s):
    return A / "audit" / str(r) / spec / f"{s}.npz"


def encode(ctrl, frames):
    # The same per-image encoder as the execution policy.
    imgs = torch.stack([tr(i) for i in frames]).to(ctrl.dev)
    net = ctrl.net
    return torch.cat(
        [
            net.projector(net.encoder(im, interpolate_pos_encoding=True).last_hidden_state[:, 0])
            for im in imgs.split(1)
        ]
    )


@torch.inference_mode()
def intervention(dev, r, spec, s):
    out = out_file(r, spec, s)
    if out.exists():
        return
    paths = [path(r, r, a, 0 if a == "bc" else 30, True, spec, s) for a in ("pfi", "bc")]
    if not all(p.exists() for p in paths):
        return
    start = time.time()
    t, bc = map(load, paths)
    assert SPECS[spec][2] == 0
    ctrl = Controller(dev, r, r, "pfi", 30, s, spec)
    to = lambda x: torch.as_tensor(x, device=dev)
    q = ctrl.q
    z, g = to(t["emb"][0]).unbind(1)
    np.testing.assert_array_equal(t["emb"][0], bc["emb"][0])
    assert (t["k"][:50] == 0).all() and (t["ids"][:50] == np.arange(50)).all()
    plans = np.stack([t[k][:50] for k in NAMES], axis=1)
    np.testing.assert_allclose(plans[:, 0], bc["selected"][:50], atol=1e-5)
    n, m = plans.shape[:2]
    cost, pred = ctrl.score(z, g, to(plans), True)
    raw = ctrl.sc.inverse_transform(plans.reshape(-1, 2)).reshape(n, m, 25, 2)
    data = dict(
        names=np.array(NAMES),
        pred=cost.cpu().numpy(),
        norm_delta=np.sqrt(((plans - plans[:, :1]) ** 2).mean((2, 3))),
        prior_delta=np.sqrt((((plans - plans[:, :1]) / t["std"][:50, None]) ** 2).mean((2, 3))),
        net_move=np.linalg.norm(raw.sum(2) - raw[:, :1].sum(2), axis=-1),
        group=q["group"],
        rows=t["rows"],
    )
    goal = q["goal_state"]
    startpos = t["phys"][:50]
    envs = [sim._make_env() for _ in range(n)]
    for i, e in enumerate(envs):
        sim.set_phys(e, unpack(startpos[i]))
        e.goal_state = goal[i]
    # Re-render the exact current pose to measure the difference from logged RGB.
    startframes = np.stack([e.render() for e in envs])
    data["start_obs_gap"] = (
        torch.linalg.vector_norm(z - encode(ctrl, startframes), dim=-1).cpu().numpy()
    )
    results = []
    for j, name in enumerate(NAMES):
        state = []
        for i, e in enumerate(envs):
            sim.set_phys(e, unpack(startpos[i]))
            e.goal_state = goal[i]
        u = raw[:, j]
        when = np.full(n, 999, dtype=int)
        first = {}
        for k in range(0, int(q["cap"]), 25):
            if k:
                live = np.where(when == 999)[0]
                if not len(live):
                    break
                h = encode(ctrl, np.stack([envs[i].render() for i in live]))
                y = ctrl.prior(h, g[live])[0]
                y = (y.view(-1, 25, 2) * ctrl.scale + ctrl.loc - ctrl.mu) / ctrl.sd
                u = np.zeros_like(u)
                u[live] = ctrl.sc.inverse_transform(y.cpu().numpy().reshape(-1, 2)).reshape(
                    len(live), 25, 2
                )
            for i, e in enumerate(envs):
                if when[i] <= k:
                    continue
                for step, a in enumerate(u[i]):
                    _, _, hit, _, _ = e.step(a)
                    if hit:
                        when[i] = min(when[i], k + step + 1)
            if not k:
                st = np.stack([e._get_obs() for e in envs])
                true = encode(ctrl, np.stack([e.render() for e in envs]))
                sfa = lambda a: ((a @ ctrl.P) ** 2).sum(-1).cpu().numpy()
                delta = st - goal
                block = np.linalg.norm(delta[:, 2:4], axis=1)
                angle = np.abs(np.angle(np.exp(1j * delta[:, 4])))
                first.update(
                    state=st,
                    agent=np.linalg.norm(delta[:, :2], axis=1),
                    block=block,
                    angle=angle,
                    block_hit=(block < 20) & (angle < np.pi / 9),
                    true=sfa(true - g),
                    sfa_error=sfa(pred[:, j, -1] - true),
                    latent_error=torch.linalg.vector_norm(pred[:, j, -1] - true, dim=-1)
                    .cpu()
                    .numpy(),
                )
        results.append(dict(**first, first=when <= 25, completed=when < 999, when=when))
    for e in envs:
        e.close()
    for k in results[0]:
        data[k] = np.stack([v[k] for v in results], axis=1)
    for a, trace, j in [("anchor", bc, 0), ("selected", t, 3)]:
        active = trace["active"][:, :25]
        data[a + "_act_delta"] = np.max(
            np.abs(raw[:, j] - trace["actions"][:, :25]) * active[:, :, None], axis=(1, 2)
        )
        data[a + "_replay_first"] = data["first"][:, j] != (trace["term"][:, :25] & active).any(1)
        data[a + "_state_drift"] = np.where(
            active[:, 24],
            np.linalg.norm(data["state"][:, j] - trace["state"][:, 24], axis=-1),
            np.nan,
        )
    data["anchor_replay_final"] = data["completed"][:, 0] != bc["hit"]
    data["bc"] = bc["hit"]
    data["pfi"] = t["hit"]
    assert np.isfinite(data["true"]).all()
    print(
        r,
        spec,
        s,
        "first",
        data["first"].sum(0),
        "end",
        data["completed"].sum(0),
        "drift",
        [
            (k, np.nansum(v) if "replay" in k else np.nanmax(v))
            for k, v in data.items()
            if "replay" in k or "drift" in k or "act_delta" in k
        ],
        round(time.time() - start, 1),
        flush=True,
    )
    save(out, **data)


if __name__ == "__main__":
    dev = init(sys.argv[1])
    for spec in sys.argv[3:]:
        for s in range(1, 11):
            intervention(dev, int(sys.argv[2]), spec, s)
