"""Run the PushT protocol only, using project-relative inputs. Invoke with python -m scripts.pusht."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check_inputs():
    files = (ROOT / "INPUTS.sha256").read_text().splitlines()
    for row in files:
        sha, path = row.split("  ", 1)
        print("Checking", path, flush=True)
        h = hashlib.sha256()
        with (ROOT / path).open("rb") as handle:
            for part in iter(lambda: handle.read(8 << 20), b""):
                h.update(part)
        if h.hexdigest() != sha:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    if not (ROOT / "benchmark/vendor/swm/scripts/plan/config/pusht.yaml").exists():
        raise FileNotFoundError("Check out Stable WorldModel as described in REPRODUCE.md")


def prepare():
    from benchmark.prep import build
    from benchmark.far import build_more
    from benchmark.fit import train
    check_inputs()
    for d in ["confirm/cache", "confirm/official", "benchmark/cache/pusht", "benchmark/logs",
              "horizon/logs", "horizon/results", "horizon/cache"]:
        (ROOT / d).mkdir(exist_ok=True, parents=True)
    build("pusht")
    build_more("pusht", 50, 100, range(1, 11))
    run("confirm.corpus", "pusht")
    run("confirm.released", "0", "pusht")
    for fold in range(5):
        for seed in (1100, 1101):
            train(("pusht", fold, seed))
    subprocess.run(["bash", "benchmark/dense.sh"], check=True, cwd=ROOT)
    for module in ("layout", "withheld", "jobs"):
        run("horizon." + module)


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)


def evaluate(ckpt, slot):
    from horizon.policy import run as evaluate_one, init
    dev = init(slot)
    for n in (3, 30):
        for mode in ("pfi", "splice", "splice_proj"):
            for seed in range(1, 11):
                evaluate_one(dev, [ckpt, ckpt, mode, n, True, "off", seed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "prepare", "train", "evaluate"])
    parser.add_argument("--round", type=int, choices=[0, 9], default=9)
    parser.add_argument("--slot", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "check":
        check_inputs()
    elif args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        run("horizon.rounds")
    else:
        evaluate(args.round, args.slot)

