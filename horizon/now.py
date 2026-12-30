import datetime
from horizon.layout import *


def progress():
    print(datetime.datetime.utcnow().strftime("%F %T UTC"))
    for name in ("challenge", "extra", "confirm"):
        if not (C / f"{name}.json").exists():
            continue
        jobs = json.loads((C / f"{name}.json").read_text())

        def exists(j):
            p, pi, a, n, f, s, i = j
            return (
                A / f"eval/P{p}-pi{pi}-{a}-{n}-{'pair' if f else 'native'}/{s}/{i}.npz"
            ).is_file()

        done = list(map(exists, jobs))
        print(
            name,
            sum(done),
            "/",
            len(done),
            "next",
            next((j for j, k in zip(jobs, done) if not k), "-"),
        )
    for k in ["audit", "matched", "follow", "routing"]:
        print(k, len(list((A / k).rglob("*.npz"))), end=" ")
    print("clipped", len(list((A / "eval").glob("*clip_*/*/*.npz"))))
    for f in sorted((R / "logs").glob("*.log")):
        e = [
            x
            for x in f.read_text(errors="ignore").splitlines()
            if ("Error:" in x and not "Warning:" in x) or "Traceback (most recent" in x
        ]
        if e:
            print("check", f.name, e[-1][:150])


if __name__ == "__main__":
    progress()
