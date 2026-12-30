"""Bounded multi-GPU job queue, with atomic checkpoints and independent data RNG."""
import argparse
import json
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from revision.data import ROOT, FRAMES, TRAIN, SCALE, ACTION_DIM, DATA_SEED, read
from revision.model import ARMS, World
from ti_jepa.sigreg import SIGReg


def dataset(name, device):
    f = torch.from_numpy(read(name, "frames")[:TRAIN]).to(device).flatten(0, 1)
    a = torch.from_numpy(read(name, "actions")[:TRAIN]).to(device).flatten(0, 1) / SCALE[name]
    return f, a


def run(cfg, device, f, a, path, world_cls=World):
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(100000 + seed)
    horizon = cfg["horizon"]
    net = world_cls(cfg["arm"], ACTION_DIM[cfg["env"]]).to(device)
    reg = SIGReg().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.)
    offsets = torch.arange(horizon + 3, device=device)
    t = time.monotonic()
    trace = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, cfg["steps"]+1):
        sample = rng.integers(0, TRAIN*(FRAMES-horizon-2), cfg["batch"])
        ep, start = np.divmod(sample, FRAMES-horizon-2)
        frame_idx = torch.from_numpy(ep*FRAMES + start).to(device)
        act_idx = torch.from_numpy(ep*(FRAMES-1) + start + 2).to(device)
        frames = f[frame_idx[:, None] + offsets]
        acts = a[act_idx[:, None] + offsets[:horizon]]
        loss, pose, sig, std = net.loss(frames, acts, reg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in (1, 10, cfg["steps"]) or step % 200 == 0:
            vals = [float(x.detach()) for x in (loss, pose, sig, std)]
            if not all(map(math.isfinite, vals)):
                raise FloatingPointError(vals)
            peak = torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else 0
            trace.append(dict(step=step, loss=vals[0], mse=vals[1], sig=vals[2],
                              std=vals[3], seconds=time.monotonic()-t, peak_gib=peak))
            print(path.stem, trace[-1], flush=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(config=cfg, model=net.state_dict(), trace=trace), tmp)
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(dict(
        config=cfg, trace=trace, params=sum(p.numel() for p in net.parameters()),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__)), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--envs", nargs="+", choices=SCALE, default=["pendulum", "inertia_ball", "cartpole"])
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11,22,33,44,55])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--lr", type=float, default=.001)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    out = ROOT / "checkpoints" / args.tag
    out.mkdir(exist_ok=True, parents=True)
    device = torch.device("cpu" if args.cpu else "cuda:"+str(args.slot))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    here = Path(__file__).parent
    code_hash = hashlib.sha256(b"".join((here/p).read_bytes() for p in
        ["model.py", "train.py", "data.py", "../ti_jepa/models.py", "../ti_jepa/sigreg.py"])).hexdigest()
    jobs = [(env, arm, seed) for env in args.envs for seed in args.seeds for arm in args.arms]
    current = None
    for env, arm, seed in jobs[args.slot::args.workers]:
        cfg = dict(env=env, arm=arm, seed=seed, data_seed=DATA_SEED, steps=args.steps, batch=args.batch,
                   horizon=args.horizon, lr=args.lr, code_hash=code_hash)
        path = out / f"{env}-{arm}-{seed}.pt"
        if path.exists() and path.with_suffix(".json").exists():
            if json.loads(path.with_suffix(".json").read_text())["config"] != cfg:
                raise ValueError(f"configuration changed, use a new tag for {path}")
            continue
        if current != env:
            f, a = dataset(env, device)
            current = env
        run(cfg, device, f, a, path)
    print("COMPLETE", args.slot, flush=True)


if __name__ == "__main__":
    main()
