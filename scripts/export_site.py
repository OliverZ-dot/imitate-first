"""Rebuild the offline website from the paper's trial ledger and recorded poses."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
data = root / "study" / "data"
out = root / "docs" / "assets"
out.mkdir(exist_ok=True)
trials = dict(np.load(data / "trials.npz"))
scenes = np.load(data / "scenes.npz")
domains = np.load(data / "domains.npz")


def metrics(names):
    a = trials[names[0]]
    result = []
    for name in names:
        b = trials[name]
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        delta = b[:, 2] - a[:, 2]
        result.append(dict(n=len(b), hits=int(b[:, 2].sum()), work=int(b[:, 4].mean()),
                           gains=int((delta > 0).sum()), losses=int((delta < 0).sum())))
    return result


def tag(r, budget, mode):
    return f"P{r}-pi{r}-{mode}-{budget}-pair"


scores = {f"{r}-{b}": metrics([tag(r, b, m) for m in ("pfi", "splice", "splice_proj")])
          for r in (0, 9) for b in (3, 30)}
curves = {}
for short, name in (("direct", tag(0, 0, "bc")), ("swap", "swap0")):
    a = trials[name]
    curves[short] = [round(100 * np.mean((a[:, 2] == 1) & (a[:, 3] <= k)), 1)
                     for k in range(101)]
episodes = {}
with (data / "scenes.csv").open() as f:
    for row in csv.DictReader(f):
        q = row["panel"]
        if q == "opening":
            continue
        seq = {k: scenes[q + "_" + k].astype(float).round(5).tolist()
               for k in ("start", "goal", "base", "ours")}
        assert len(seq["base"]) > len(seq["ours"])
        seq.update({k: int(row[k]) for k in ("seed", "index", "row")})
        episodes[q] = seq
distances = []
for i in range(2):
    for j, im in enumerate(domains[f"cube{i}_images"]):
        Image.fromarray(im).save(out / f"cube-{i}-{j}.png", optimize=True)
    distances.append((domains[f"cube{i}_dist"] * 100).round(1).tolist())
results = dict(episodes=episodes, scores=scores, curves=curves, distances=distances,
               cube=metrics(["cubecem", "cubeproject"]), mixed=metrics(["basic", "adaptive"]),
               short=metrics(["short_cem_3", "short_project_3"]))
(out / "study.js").write_text("window.STUDY=" + json.dumps(results, separators=(",", ":")) + ";\n")
print("Exported", len(episodes), "paired rollouts and", len(scores), "budget comparisons.")
