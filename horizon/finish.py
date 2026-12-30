"""Wait on completed evaluation artifacts, run the actuator check, rebuild all tables and release workers."""

from horizon.layout import *
import time, subprocess, fcntl


def cases():
    for label in [
        "offline",
        "intermediate1",
        "intermediate3",
        "intermediate4",
        "intermediate6",
        "final",
        "challenge",
        "extra",
    ]:
        for p, pi, a, n, f, s, i in json.loads((C / f"{label}.json").read_text()):
            yield A / f"eval/P{p}-pi{pi}-{a}-{n}-{'pair' if f else 'native'}/{s}/{i}.npz"


def finish():
    jobs = set(cases())
    n = -1
    while True:
        u = sum(1 for p in jobs if not p.exists())
        if n != u:
            print("remaining", u, time.ctime(), flush=True)
        n = u
        if not u:
            break
        time.sleep(30)
    (C / "queue_closed").touch()
    subprocess.run(["bash", "horizon/clip.sh"], check=True)
    for mod, params in [
        ("report", []),
        ("effects", []),
        ("account", []),
        ("rescore", []),
        ("servo_follow", ["--tables"]),
    ]:
        if mod == "rescore" and not (A / "rescore/9.npz").exists():
            continue
        if mod == "servo_follow" and not all(
            (A / f"follow/fold{i}.npz").exists() for i in range(6)
        ):
            continue
        subprocess.run([sys.executable, "-um", "horizon." + mod, *params], check=True)
    print("Final tables rebuilt", time.ctime(), flush=True)


if __name__ == "__main__":
    with (C / "finish.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finish()
