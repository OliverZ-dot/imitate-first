from benchmark.drift import *
from benchmark.world import *

d = load(R / "runs/cube/30/cem/42.npz")
a = evaluate("cube", 42, Stored(d))
ok = d["active"] & a["active"]
dev = np.abs(d["state"] - a["state"]).max(2)
print(
    "first/any change",
    (dev[:, 0] != 0).sum(),
    (dev * ok).max(),
    (d["hit"] != a["hit"]).sum(),
    flush=True,
)
save(R / "fits/cube-replayed.npz", **a)
os._exit(0)
