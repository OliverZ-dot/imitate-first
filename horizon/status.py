"""Progress is inferred from complete artifacts and append-only logs."""

from horizon.layout import *
from collections import Counter
from datetime import datetime


def status():
    print(datetime.utcnow().isoformat(timespec="seconds"), "UTC")
    out = []
    errs = []
    for r, jobs in plan().items():
        d = sum((D / f"collect/r{r}_{spec}_s{s}/onpolicy.npz").exists() for spec, s in jobs)
        if not d and r > 1 and not (D / f"predictor/{r - 1}/DONE").exists():
            break
        row = [f"R{r} {d}/{len(jobs)}"]
        for kind in ["predictor", "prior"]:
            home = D / kind / str(r)
            if (home / "DONE").exists():
                row.append(kind + " done " + (home / "DONE").read_text().strip() + "s")
            elif (home / "log.jsonl").exists() and (home / "log.jsonl").stat().st_size:
                t = json.loads((home / "log.jsonl").read_text().splitlines()[-1])
                row.append(
                    kind
                    + " step "
                    + str(t["step"])
                    + " "
                    + str(round(t.get("steps_s", t.get("elapsed_s", 0)), 2))
                )
        out.append(" ".join(row))
    print(" | ".join(out[-3:]))
    for f in sorted((R / "logs").glob("*.log")):
        v = f.read_text(errors="ignore").splitlines()
        for s in v:
            if "Error:" in s and not "Warning:" in s:
                errs.append((f.name, s[:120]))
    if errs:
        print("log errors", errs[-4:])
    co = Counter([x.parents[1].name for x in (A / "eval").glob("*/*/*.npz")])
    if co:
        print("eval", sum(co.values()), dict(co.most_common(15)))


if __name__ == "__main__":
    status()
