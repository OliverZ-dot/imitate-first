"""Deterministic lists, no score-based early termination."""

from horizon.layout import *

scenarios = ["off", "p3", "p10", "cross", "far"]


def table(p, pi, arms, specs, ids, fixed=True, n=30):
    return [
        [p, pi, a, 0 if a == "bc" else n, fixed, s, j] for j in ids for s in specs for a in arms
    ]


def commit(label, rows):
    assert len(rows) == len(set(map(tuple, rows)))
    tmp = C / f"{label}.tmp"
    tmp.write_text(json.dumps(rows))
    tmp.replace(C / f"{label}.json")


def lists():
    jobs = []
    jobs += table(0, 0, ["bc", "pfi"], ["off"], range(1, 11))
    jobs += table(0, 0, ["bc"], ["p3", "p10", "cross", "far"], range(1, 11))
    jobs += table(
        0,
        0,
        ["bc", "pfi", "splice", "delay", "tube", "bridge", "flow", "sigma", "radius"],
        ["off", "far", "cross"],
        range(401, 404),
    )
    jobs += table(0, 0, ["pfi"], ["cross", "far", "p3", "p10"], range(1, 11))
    jobs += table(0, 0, ["splice", "splice_proj", "delay"], ["off"], range(1, 11))
    commit("offline", jobs)
    for r in (1, 3, 4, 6):
        pi = r if r >= 4 else 0
        jobs = table(r, pi, ["pfi"], ["off", "cross"], range(1, 11))
        if r >= 4:
            jobs += table(r, pi, ["bc"], ["off", "cross"], range(1, 11))
        commit("intermediate" + str(r), jobs)
    jobs = table(9, 9, ["bc", "pfi"], scenarios, range(1, 11))
    jobs += table(9, 9, ["pfi"], scenarios, range(1, 11), False)
    commit("final", jobs)
    # Follow-ups were queued on 30 December. PLAN.md records selection and ordering.
    ids = range(1, 11)
    crossed = table(9, 0, ["pfi"], ["off", "cross"], ids) + table(
        0, 9, ["pfi"], ["off", "cross"], ids
    )
    other = table(0, 0, ["splice_proj"], scenarios, ids)
    other += table(0, 0, ["splice_proj"], ["off"], ids, n=3)
    other += table(9, 9, ["splice_proj"], ["off"], ids)
    held = []
    tail = []
    for r in [0, 9]:
        held += table(r, r, ["bc", "pfi", "splice_proj"], ["off"], range(501, 511))
        tail += table(r, r, ["splice"], scenarios, ids)
        tail += table(r, r, ["flow"], ["off"], ids)
        tail += table(r, r, ["pfi", "splice"], ["off"], ids, n=3)
    held += table(0, 0, ["splice"], ["off"], range(501, 511))
    last = table(9, 0, ["splice_proj"], ["off"], ids)
    commit("extra", other + held + last)
    matched = table(9, 9, ["splice_proj"], scenarios[1:], ids)
    matched += table(9, 9, ["splice_proj"], ["off"], ids, n=3)
    commit("challenge", crossed + held + other + last + matched + tail)


if __name__ == "__main__":
    lists()
