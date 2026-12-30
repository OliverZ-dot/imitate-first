"""Resumable coordinator. Collection for round k reads only the completed P_{k-1}, pi_{k-1}."""

from horizon.layout import *
import time, subprocess, fcntl, concurrent.futures


def done(r):
    return all((D / f"collect/r{r}_{q}_s{s}/onpolicy.npz").is_file() for q, s in plan()[r])


def run(args, f):
    print(time.ctime(), f, args[:5], flush=True)
    with (R / f"logs/{f}.log").open("a") as fp:
        subprocess.run(list(map(str, args)), stdout=fp, stderr=fp, check=True)


def build(r, key):
    folder = D / "data" / f"{key}{r}"
    if not (folder / "meta.h5").exists():
        assert done(r)
        run(
            [
                sys.executable,
                "-um",
                "pfi.onpolicy",
                key,
                "--inputs",
                *[D / f"collect/r{k}_*/onpolicy.npz" for k in range(1, r + 1)],
                "--block",
                5,
                "--out",
                folder,
            ],
            key + str(r),
        )
    meta = json.loads((folder / "onpolicy.json").read_text())
    assert meta["files"] == sum(len(j) for k, j in plan().items() if k <= r)
    if key == "segments":
        assert meta["segments"] == 9 * meta["executed"]


def train(r, key, slot):
    if (D / key / str(r) / "DONE").is_file():
        return
    run([sys.executable, "-um", "horizon.train", r, key, slot], key + str(r))
    assert (D / key / str(r) / "DONE").is_file()


def main():
    for r in range(1, 10):
        print("round", r, time.ctime(), flush=True)
        if r == 1 and "--wait" in sys.argv:
            while not done(r):
                time.sleep(10)
        if not done(r):
            run(["bash", "horizon/pool.sh", r], "pool" + str(r))
        assert done(r)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda key: build(r, key), ["segments", "trajectories"]))
            jobs = [pool.submit(train, r, "predictor", 0)]
            if r >= 4:
                jobs.append(pool.submit(train, r, "prior", 1))
            for j in jobs:
                j.result()
        print("complete", r, time.ctime(), flush=True)
    print("all nine rounds done", time.ctime(), flush=True)


if __name__ == "__main__":
    with (C / "coordinator.lock").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
