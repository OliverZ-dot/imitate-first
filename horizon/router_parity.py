"""Reproduce every adaptive first solve with its actual partition and original random stream."""

from horizon.routing import *
from horizon.report import publish


@torch.inference_mode()
def check(slot):
    dev = init(slot)
    rows = []
    ctrl = Routed(dev, 1, "off", "adaptive")
    for spec, s in conditions():
        t = load(trial(spec, s, "adaptive"))
        ctrl.spec = spec
        ctrl.seed = s
        ctrl.random = torch.Generator(device=dev).manual_seed(s)
        ctrl.k = 0
        ctrl.rule.fill(-1)
        ctrl.spent.fill(0)
        w = SPECS[spec][2]
        live = t["active"][:, w]
        ids = torch.as_tensor(np.flatnonzero(live), device=dev)
        z, g = torch.as_tensor(t["emb"][0, live], device=dev).unbind(1)
        res = ctrl.solve(dict(id=ids, z=z, g=g))
        act = ctrl.sc.inverse_transform(res["actions"].numpy().reshape(-1, 2)).reshape(-1, 25, 2)
        keep = t["active"][live, w : w + 25]
        err = np.max(np.abs(t["actions"][live, w : w + 25][keep] - act[keep]))
        np.testing.assert_array_equal(ctrl.rule, t["route"])
        np.testing.assert_allclose(t["actions"][live, w : w + 25][keep], act[keep], atol=2e-6)
        rows.append(dict(spec=spec, seed=s, n=len(ids), max_delta=err))
    publish("router_replay", rows)
    print("checked", len(rows), "batches")


if __name__ == "__main__":
    check(int(sys.argv[1]))
