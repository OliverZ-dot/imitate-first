import numpy as np, torch, json
from benchmark.fit import chart, folds, split, R, ENVS


@torch.no_grad()
def test(e):
    base = "tworooms" if e == "twolong" else e
    d = np.load(R / f"fits/{base}/bank.npz")
    out = []
    for k in folds(e):
        tr, va, _ = split(e, d["groups"], k)
        n = 3 if e == "cube" else 2
        z = torch.tensor(np.stack([d["z"][va], d["goal"][va]], 1)).float()
        models = []
        for s in (1100, 1101):
            m = chart(n)
            m.load_state_dict(
                torch.load(R / f"fits/{e}/{k}-{s}.pt", map_location="cpu", weights_only=True)["model"]
            )
            models.append(m.eval())
        f = torch.stack([m(z) for m in models]).mean(0).numpy()
        delta = f[:, 1] - f[:, 0]
        y = d["u"][:, :, :n].sum(1)
        err = np.mean((y[va] - delta) ** 2, axis=0)
        den = np.mean((y[va] - y[tr].mean(0)) ** 2, axis=0)
        skill = 1 - err / den
        print(e, k, len(va), skill, flush=True)
        out.append(dict(fold=k, nval=len(va), skill=skill.tolist(), enable=bool(np.min(skill) > 0.5)))
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    (R / "fits/gate.json").write_text(json.dumps({e: test(e) for e in ENVS + ["twolong"]}, indent=2))
