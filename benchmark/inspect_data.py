"""Populate the trajectory inspector with the actual active steps and endpoints."""

from pathlib import Path
import json, csv, numpy as np, sys, base64, struct
from benchmark.stats import R, OUT, load


def table(n):
    with (OUT / (n + ".csv")).open() as f:
        return list(csv.DictReader(f))


def packed(x):
    b = bytearray()
    for row in x:
        u, v, p, q = [round(float(k) * 2) + 1536 for k in row[:4]]
        assert max(u, v, p, q) < 4096 and min(u, v, p, q) >= 0, row
        b.extend((u + (v << 12) + (p << 24) + (q << 36)).to_bytes(6, "little"))
        b.extend(struct.pack("<h", round(float(row[4]) * 1000)))
    return base64.b64encode(b).decode()


def cases(r, where="paired"):
    data = []
    for s in range(42, 52):
        d = load(R / f"cache/pusht/{s}.npz")
        a, b = [load(R / f"{where}/pusht/{r}/{tag}/{s}.npz") for tag in ("cem", "project")]

        def state(x):
            return np.round(x[:5].astype(float), 3).tolist()

        for i, row in enumerate(d["rows"]):

            def seq(k):
                y = k["state"][i, k["active"][i]]
                return [len(y), int(k["hit"][i]), packed(y)]

            data.append([s, int(row), state(d["state"][i]), state(d["goal_state"][i]), seq(a), seq(b)])
    return data


def write(dest, preview=False):
    summary = table("summary")
    pairs = table("pairs")
    names = {
        "cem": "LeWM + CEM",
        "mppi": "MPPI",
        "icem": "iCEM",
        "project": "CEM 加约束",
        "delay_project": "CEM 延后约束",
        "lookup": "检索初始化",
        "combined": "检索加约束",
        "sfa": "慢特征代价",
        "pfi": "模仿先验与慢特征",
        "pfi_proj": "先验与慢特征加约束",
        "delay_pfi_proj": "先验与慢特征延后约束",
        "box_cem": "限幅 CEM",
        "box_project": "限幅 CEM 加约束",
        "box_combined": "限幅检索加约束",
        "box_lookup": "限幅检索",
        "iwide": "物理限幅 iCEM",
        "full_pfi": "全量先验与慢特征",
        "full_pfi_proj": "全量先验与慢特征加约束",
        "delay_full_pfi_proj": "全量先验与慢特征延后约束",
        "full_bc": "全量先验直接执行（无搜索）",
    }
    opts = [
        ("PushT · 25 步 · 原版重置", "runs", "pusht", "default"),
        ("PushT · 25 步 · 固定重置", "paired", "pusht", "default"),
        ("PushT · 50 步 · 原版重置", "runs", "pusht", "long"),
        ("PushT · 50 步 · 固定重置", "paired", "pusht", "long"),
        ("TwoRoom · 25 步", "runs", "tworooms", "default"),
        ("TwoRoom · 100 步", "runs", "tworooms", "long"),
        ("Cube · 25 步", "runs", "cube", "default"),
        ("Reacher · 25 步", "runs", "reacher", "default"),
    ]
    groups = {}
    for label, z, e, spec in opts:
        g = {}
        for r in ("3", "30"):

            def ok(x):
                return (x["run"], x["task"], x["scenario"], x["rounds"]) == (z, e, spec, r)

            rows = {x["arm"]: x for x in summary if ok(x)}
            full = z == "paired" and spec == "long"
            arm, base = ("delay_full_pfi_proj", "full_pfi") if full else ("project", "cem")
            for x in summary:
                if (x["run"], x["task"], x["scenario"], x["arm"]) == (z, e, spec, "full_bc"):
                    rows["full_bc"] = x
            pair = next(
                (
                    t
                    for t in pairs
                    if ok(t)
                    and t["ref_rounds"] == r
                    and t["arm"] == arm
                    and t["ref"] == base
                    and t["subset"] == "all"
                ),
                None,
            )
            if not pair:
                continue
            desc = f"{pair['seeds']} 组 × 50 个起点 · {pair['clusters']} 个来源组 · 每次规划 {int(r) * 300:,} 个候选"
            if "full_bc" in rows:
                desc += " · 全量先验与评测轨迹有重合"
            label_gap = "延后约束相对于全量先验与慢特征" if full else "约束对 CEM 的影响"
            interval = label_gap + "　{:+.1f} 个百分点　95% 区间 [{:+.1f}, {:+.1f}]".format(
                *(float(pair[k]) for k in ("pp", "low", "high"))
            )
            arr = [
                [
                    label2,
                    float(rows[k]["at25"]),
                    float(rows[k]["success"]),
                    int(rows[k]["hits"]),
                    int(k == arm),
                ]
                for k, label2 in names.items()
                if k in rows
            ]
            g[r] = dict(desc=desc, interval=interval, entries=arr)
        if g:
            groups[z + "-" + e + "-" + spec] = dict(label=label, budget=g)
    data = dict(groups=groups, cases={r: cases(r, "runs" if preview else "paired") for r in (3, 30)})
    out = (
        (R / "inspect.template")
        .read_text()
        .replace("DATA_SLOT", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    )
    assert len(out.encode()) < 1000000, len(out.encode())
    Path(dest).write_text(out)
    print(len(out.encode()), len(groups))


if __name__ == "__main__":
    write(sys.argv[1], "--preview" in sys.argv)
