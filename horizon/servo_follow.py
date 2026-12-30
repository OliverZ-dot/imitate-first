"""Follow a protected nominal plan, using an independent linear follower as a reference.
The current follower state in an intervention is predicted by the test plant from issued commands.
The logged post-decision state is used only for scoring and training or validation on distinct episodes.
"""

from horizon.servo import *
from horizon.report import delta, publish


def work_follow(i):
    torch.set_num_threads(1)
    dest = A / f"follow/fold{i}.npz"
    if dest.exists():
        return
    old = load(SV / f"fold{i}.npz")
    d = load(B / "feedback/data.npz")
    dense = load(C / "servo.npz")
    z = np.load(B / "feedback/rgb.npy")
    tr, va, te = [np.flatnonzero(np.repeat(old["part"], 32) == j) for j in range(3)]
    np.testing.assert_array_equal(te, old["test"])
    step = dynamics(d, dense, tr, va, 3181 + i)
    coord = np.mean([chart(d, z, tr, va, 4735 + j) for j in range(3)], 0)
    nets = [proposal(d, z, tr, va, 5301 + j, "goal") for j in range(3)]
    print(i, "fit completed", time.ctime(), flush=True)

    def predict(*args):
        return np.mean([net(*args) for net in nets], axis=0)

    def initial(ids):
        return predict(
            0, d["x"][ids, 11:16], d["v"][ids, 11:16], d["u"][ids, 10:15], z[ids, 3], z[ids, 4]
        )

    a = initial(va)
    end = d["u"][va, 14] + coord[va]
    unit = old["scale"]
    err = (d["u"][va, 15:] - a) / unit
    residual = ((end - a[:, -1]) / unit)[:, None]
    ramps = {
        "ramp": np.arange(1, 6, dtype="float32") / 5,
        "defer": np.arange(-1, 4, dtype="float32").clip(0) / 3,
    }
    plans = {"open": initial(te)}
    np.testing.assert_allclose(plans["open"], old["linear_clean_goal_open_u"], atol=2.0e-5)
    res = {"episode": te // 32, "family": old["family"]}
    for name, wt in ramps.items():
        dlt = residual * wt[None, :, None]
        b = np.clip((err * dlt)[:, :, ARM].sum() / np.square(dlt[:, :, ARM]).sum(), 0, 1)
        res[name + "_alpha"] = b
        u = plans["open"].copy()
        u[:, :, ARM] += b * wt[None, :, None] * (old["u0"] + coord[te] - u[:, -1])[:, None, ARM]
        plans[name] = u
    # A fixed offset during tests, with magnitude calibrated solely on training motions.
    sign = np.random.default_rng(720069).choice([-1, 1], (500, 14)).astype("float32")
    bias = 0.25 * np.diff(d["u"][tr, 14:], axis=1).std((0, 1)) * sign[te // 32]
    bias[:, GRIP] = 0.0

    def run(u, plant, stress, ref=None):
        x, v, prev = d["x"][te, 15], d["v"][te, 15], d["u"][te, 14]
        out = []
        sent = []
        tail = prev
        for j in range(5):
            a = u[:, j].copy()
            if ref is not None and j > 0:
                bound = 0.5 * old["support"]
                a[:, ARM] += np.clip(0.5 * (ref[:, j - 1] - x), -bound, bound)[:, ARM]
            segment = (
                prev[:, None]
                + np.linspace(1 / 6, 1, 6, dtype=np.float32)[None, :, None] * (a - prev)[:, None]
            )
            if stress == "offset":
                segment += bias[:, None]
            if stress == "lag":
                # A true two-tick FIFO. Save the pending final two commands to carry over to the next chunk.
                if j == 0:
                    pending = np.repeat(prev[:, None], 2, axis=1)
                buf = np.concatenate([pending, segment], axis=1)
                segment, pending = buf[:, :6], buf[:, 6:]
            x, v = step(x, v, tail, segment, plant)
            tail = segment[:, -1]
            prev = a
            out.append(x)
            sent.append(a)
        return np.stack(out, 1), np.stack(sent, 1)

    for k, u in plans.items():
        target, _ = run(u, "linear", "clean")
        for plant in ("linear", "mlp"):
            for stress in ("clean", "lag", "offset"):
                for correct in [False, True]:
                    tag = f"{plant}_{stress}_{k}" + ("_fb" if correct else "")
                    x, sent = run(u, plant, stress, target if correct else None)
                    if k == "open" and not correct and stress == "clean":
                        np.testing.assert_allclose(
                            x, old[plant + "_clean_goal_open_x"], atol=5.0e-5
                        )
                    res[tag + "_track"] = (((x - old["refx"]) / unit) ** 2)[:, :, ARM].mean((1, 2))
                    res[tag + "_command"] = (((sent - old["refu"]) / unit) ** 2)[:, :, ARM].mean(
                        (1, 2)
                    )
                    res[tag + "_terminal"] = (((x[:, -1] - old["refx"][:, -1]) / unit) ** 2)[
                        :, ARM
                    ].mean(1)
                    res[tag + "_departure"] = (((x - target) / unit) ** 2)[:, :, ARM].mean((1, 2))
                    assert np.isfinite(x).all()
    save(dest, **res)
    print(i, "saved", time.ctime(), res["defer_alpha"], res["ramp_alpha"], flush=True)


def stats():
    folds = [load(A / f"follow/fold{i}.npz") for i in range(6)]
    totals = []
    pairs = []
    publish(
        "follower_weights",
        [
            dict(fold=i, alpha=float(d["defer_alpha"]), ramp=float(d["ramp_alpha"]))
            for i, d in enumerate(folds)
        ],
    )
    for k, arr in [("within", folds[:1]), ("unseen", folds[1:2]), ("rotation", folds[1:])]:
        ep = np.concatenate([f["episode"] for f in arr])

        def vals(key):
            return np.concatenate([d[key] for d in arr]).reshape(-1, 32).mean(1)

        for key in sorted(x for x in arr[0] if x.endswith("_track")):
            label = key[:-6]
            model, mode, policy = label.split("_", 2)
            v = vals(key)
            totals.append(
                dict(
                    part=k,
                    plant=model,
                    stress=mode,
                    policy=policy,
                    episodes=len(v),
                    track=v.mean(),
                    p95=np.percentile(v, 95),
                    terminal=vals(label + "_terminal").mean(),
                    departure=vals(label + "_departure").mean(),
                    commands=vals(label + "_command").mean(),
                )
            )
            if policy != "open":
                for ref in dict.fromkeys(
                    ["open"] + ([policy[:-3]] if policy.endswith("_fb") else [])
                ):
                    w = vals(f"{model}_{mode}_{ref}_track")
                    pairs.append(
                        dict(
                            part=k,
                            plant=model,
                            stress=mode,
                            policy=policy,
                            ref=ref,
                            **delta(v - w, ep[::32], 5000),
                        )
                    )
    publish("follower", totals)
    publish("follower_pairs", pairs)


if __name__ == "__main__":
    if "--tables" not in sys.argv:
        with ProcessPoolExecutor(6) as pool:
            list(pool.map(work_follow, range(6)))
    stats()
