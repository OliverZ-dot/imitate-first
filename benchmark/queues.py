"""Prespecified counts for comparisons. Run from repo root."""

from pathlib import Path
import json


def write(name, jobs):
    (Path(__file__).parent / (name + ".json")).write_text(json.dumps(list(jobs)))


push = list(range(42, 52))
far = list(range(1, 11))
rooms = [42, 43, 44]
big = [1, 2, 3]
base = ["cem", "project", "lookup", "combined"]
write(
    "policy",
    [
        (e, s, a, 0)
        for e, seeds in [("pusht", push + far), ("tworooms", rooms + big)]
        for s in seeds
        for a in ["bc", "direct", "knn"]
    ],
)
write(
    "matched",
    [
        ("pusht", s, a, r)
        for r, seeds in [(3, push), (30, push), (30, far)]
        for s in seeds
        for a in ["pfi", "pfi_proj", "sfa"]
    ]
    + [("tworooms", s, a, 30) for s in rooms + big for a in ["pfi", "pfi_proj", "sfa"]]
    + [("tworooms", s, a, 30) for s in big for a in base],
)
write("ablate", [("pusht", s, a, 3) for s in push for a in ["sum", "settle", "first", "prior"]])
write(
    "box",
    [
        ("pusht", s, a, 30)
        for s in push
        for a in ["box_cem", "box_project", "box_lookup", "box_combined", "iwide"]
    ],
)
write("paired", [("pusht", s, a, r) for r in (3, 30) for s in push for a in base + ["pfi", "pfi_proj"]])
write(
    "full",
    [
        ("pusht", s, a, r)
        for r, seeds in [(0, push + far), (3, push), (30, push + far)]
        for s in seeds
        for a in (["full_bc"] if r == 0 else ["full_pfi", "full_pfi_proj"])
    ],
)
write(
    "transfer",
    [(e, s, a, 3) for s in rooms for a in ("cem", "project") for e in ("cube", "reacher")]
    + [
        (e, s, a, 30)
        for s in rooms
        for a in ("box_cem", "box_project")
        for e in ("cube", "reacher", "tworooms")
    ],
)
write(
    "strictlong",
    [
        ("pusht", s, a, 30)
        for s in far
        for a in ("box_cem", "box_project", "box_lookup", "box_combined")
    ],
)
write("delay", [("pusht", s, "delay_pfi_proj", 30) for s in far])
write("delayfull", [("pusht", s, "delay_full_pfi_proj", 30) for s in far])
write("delayroom", [("tworooms", s, a, 30) for s in big for a in ("delay_project", "delay_pfi_proj")])
