"""Independent evaluations on GPUs free between collection phases."""

from horizon.jobs import *
from horizon.policy import path, run, init
import time, sys


def usable(r, pi):
    return (r == 0 or (D / f"predictor/{r}/DONE").exists()) and (
        pi == 0 or (D / f"prior/{pi}/DONE").exists()
    )


def available(slot):
    for r in range(1, 10):
        if not usable(r, 0 if r < 4 else r):
            if not (D / f"data/segments{r}/meta.h5").exists():
                return False
            if slot == 0:
                return False
            if slot == 1 and r >= 4 and not (D / f"prior/{r}/DONE").exists():
                return False
            return True
    return False


def jobs(slot):
    if available(slot):
        tag = ["priority", "offline"] + [f"intermediate{r}" for r in (1, 3, 4, 6)] + ["followup"]
    elif usable(9, 9):
        tag = ["final", "challenge", "extra", "offline"] + [
            f"intermediate{r}" for r in (1, 3, 4, 6)
        ]
    else:
        return
    for name in tag:
        f = C / f"{name}.json"
        if not f.exists():
            continue
        for job in json.loads(f.read_text()):
            if usable(*job[:2]) and not path(*job).exists():
                yield job


def main(slot):
    dev = None
    while not (C / "STOP").exists():
        for j in jobs(slot):
            if dev is None:
                dev = init(slot)
            if run(dev, j):
                break
        else:
            if usable(9, 9) and (C / "queue_closed").exists():
                break
            time.sleep(8)


if __name__ == "__main__":
    main(int(sys.argv[1]))
