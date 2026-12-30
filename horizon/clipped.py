"""Matched sensitivity test. Clip actual sent commands for all controllers, preserving the objective."""

from horizon.policy import *


def main(slot):
    dev = init(slot)
    for s in range(1, 11):
        for p, pi, arm, n in [
            (0, 0, "bc", 0),
            (0, 0, "pfi", 30),
            (9, 9, "pfi", 30),
            (0, 0, "splice", 30),
            (0, 0, "splice_proj", 30),
        ]:
            dest = path(p, pi, "clip_" + arm, n, True, "off", s)
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.with_suffix(".lock").open("a") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if dest.exists():
                    continue
                c = Experiment(dev, p, pi, arm, n, s, "off", False)
                c.box = True
                t = c.execute(True)
                assert np.max(np.abs(t["actions"][t["active"]])) <= 1
                t["arm"] = np.array("clip_" + arm)
                save(dest, **t, predictor=p, prior=pi)
                print("clipped", s, p, arm, t["hit"].sum(), flush=True)
                c.policy = None
                import gc

                del c, t
                gc.collect()


if __name__ == "__main__":
    main(int(sys.argv[1]))
