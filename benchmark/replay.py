"""Independent replay using World.evaluate with stored commands, no calls to the network."""

from benchmark.world import *
import hashlib, sys, fcntl


class Playback:
    def __init__(self, d):
        self.d = d
        self.t = 0

    def set_env(self, w):
        self.w = w

    def get_action(self, info):
        if self.t % 25 == 0:
            x = np.stack([info["pixels"][:, -1], info["goal"][:, -1]], 1)
            assert hashlib.sha256(x.tobytes()).hexdigest() == self.d["digest"][self.t // 25], self.t
        cmd = self.d["actions"][:, self.t].copy()
        self.t += 1
        return cmd


def replay(p):
    d = load(p)
    y = evaluate(str(d["env"]), int(d["seed"]), Playback(d))
    print("reward differences", np.sum(y["reward"] != d["reward"]), flush=True)
    for k in ("hit", "term", "active", "state", "actions", "rows"):
        np.testing.assert_array_equal(y[k], d[k], err_msg=str(p))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    for e in sys.argv[1:]:
        group = "paired" if e == "pusht" else "runs"
        if e == "pusht":
            os.environ["SWM_PRE_RESET"] = "zero"
        for p in sorted((R / group / e).glob("*/*/*.npz")):
            step, a, seed = p.relative_to(R / group / e).parts
            if a not in ("cem", "project", "lookup", "combined") or int(step) not in (3, 30):
                continue
            if int(seed.split(".")[0]) < 42:
                continue
            if e in ("cube", "reacher") and (a != "cem" or seed != "42.npz"):
                continue
            out = (R / "replay" / p.relative_to(R / group)).with_suffix(".sha256")
            out.parent.mkdir(exist_ok=True, parents=True)
            if out.exists():
                continue
            with out.with_suffix(".lock").open("a") as l:
                try:
                    fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if out.exists():
                    continue
                print("replaying", p, flush=True)
                h = replay(p)
                out.write_text(h + "\n")
                if e in ("cube", "reacher"):
                    os._exit(0)


if __name__ == "__main__":
    main()
