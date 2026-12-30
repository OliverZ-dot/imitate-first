"""Re-run the exact environment from the original episode for a one-plan substitution."""

from horizon.policy import *
from horizon.audit import out_file


class Switch(Controller):
    def solve(self, info_dict, init_action=None):
        result = super().solve(info_dict, init_action)
        if self.k == 1:
            np.testing.assert_array_equal(info_dict["id"].cpu().numpy(), np.arange(50))
            result["actions"] = torch.tensor(self.ref["selected"][:50])
        return result


def main(dev, r):
    for seed in range(1, 11):
        dest = A / f"matched/{r}/{seed}.npz"
        if dest.exists():
            continue
        ctrl = Switch(dev, r, r, "bc", 0, seed, "off")
        ctrl.ref = load(path(r, r, "pfi", 30, True, "off", seed))
        t = ctrl.execute(True)
        for k in ["active", "term", "actions", "state"]:
            np.testing.assert_allclose(t[k][:, :25], ctrl.ref[k][:, :25], equal_nan=True, atol=1e-6)
        if out_file(r, "off", seed).exists():
            idx = load(out_file(r, "off", seed))["completed"][:, 3]
            print(
                "switch",
                r,
                seed,
                t["hit"].sum(),
                "disagreement",
                (t["hit"] != idx).sum(),
                flush=True,
            )
        save(dest, **t)
        ctrl.policy = None
        import gc

        del ctrl, t
        gc.collect()


if __name__ == "__main__":
    main(init(sys.argv[1]), int(sys.argv[2]))
