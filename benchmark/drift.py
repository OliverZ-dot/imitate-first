"""Audit the effects of unseeded native world resets before the dataset overwrite."""

from benchmark.world import *
import hashlib


class Stored:
    def __init__(self, d):
        self.d = d
        self.i = 0

    def set_env(self, w):
        self.w = w

    def get_action(self, info):
        if self.i % 25 == 0:
            x = np.stack([info["pixels"][:, -1], info["goal"][:, -1]], 1)
            print(
                "digest equal",
                self.i,
                hashlib.sha256(x.tobytes()).hexdigest() == self.d["digest"][self.i // 25],
                flush=True,
            )
        self.i += 1
        return np.nan_to_num(self.d["actions"][:, self.i - 1].copy())


def diagnostic(e, arm, r):
    d = load(R / f"runs/{e}/{r}/{arm}/42.npz")
    for i in range(3):
        q = evaluate(e, 42, Stored(d))
        diff = (q["state"] != d["state"]).any(2)
        print(
            e,
            arm,
            i,
            "first/any drift",
            diff[:, 0].sum(),
            diff.any(1).sum(),
            "outcome changes",
            (q["hit"] != d["hit"]).sum(),
            flush=True,
        )
        if diff.any():
            j = np.flatnonzero(diff.any(1))[0]
            print("example", j, d["state"][j, 0], q["state"][j, 0], flush=True)


if __name__ == "__main__":
    for e in ["pusht", "tworooms"]:
        diagnostic(e, "cem", 3)
