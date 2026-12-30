"""Direct score and solver checks against public classes included with the benchmark."""

from horizon.engine import *
import gymnasium as gym
from benchmark.visual import tr
from pfi.sfa import install_sfa_cost


@torch.inference_mode()
def parity(dev, p=0, pi=0):
    c = Controller(dev, p, pi, "pfi", 30, 1, "off")
    x = np.load(C / "frames/50_1.npy")[:10]
    z, g = exact(c.net, x, dev).unbind(1)
    net = install_sfa_cost(c.net, c.P)
    a = torch.randn(
        (10, 300, 5, 10), generator=torch.Generator(device=dev).manual_seed(28), device=dev
    )
    cost = c.score(z, g, a)
    ref = []
    for i, (s, t) in enumerate(x):
        info = {
            k: tr(img)[None, None, None].to(dev).expand(1, 300, 1, 3, 224, 224)
            for k, img in zip(["pixels", "goal"], [s, t])
        }
        info["action"] = torch.zeros((1, 300, 1, 10), device=dev)
        ref.append(net.get_cost(info, a[i : i + 1]))
    ref = torch.cat(ref)

    def overlap(a, b):
        return np.mean(
            [
                len(set(x.tolist()) & set(y.tolist())) / 30
                for x, y in zip(
                    a.topk(30, largest=False).indices, b.topk(30, largest=False).indices
                )
            ]
        )

    d = dict(
        mean_abs_score_delta=float((ref - cost).abs().mean()),
        max_abs_score_delta=float((ref - cost).abs().max()),
        top30_overlap=overlap(ref, cost),
        reference_mean=float(ref.mean()),
    )
    solver = swm.planning.CEMSolver(
        cost=c, batch_size=1, num_samples=300, n_steps=30, topk=30, seed=1, device=dev
    )
    solver.configure(
        action_space=gym.spaces.Box(-1, 1, (10, 2)),
        n_envs=10,
        config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5),
    )
    mu = c.prior(z, g)[0]
    m = ((mu.view(-1, 25, 2) * c.scale + c.loc - c.mu) / c.sd).view(-1, 5, 10)
    res = c.solve(dict(z=z, g=g, id=torch.arange(10, device=dev)))["actions"].cpu()
    out = solver.solve(dict(z=z, g=g), init_action=m.clone())["actions"].cpu()
    d.update(
        mean_abs_action_delta=float((res - out).abs().mean()),
        max_abs_action_delta=float((res - out).abs().max()),
        bitwise_plans=int((res == out).all(2).all(1).sum()),
    )

    def terminal(x):
        return c.score(z, g, x[:, None].to(dev)).squeeze(1)

    d.update(
        swm_mean=float(terminal(out).mean()),
        batched_mean=float(terminal(res).mean()),
        max_terminal_delta=float((terminal(out) - terminal(res)).abs().max()),
    )
    print(d)
    (R / "tables").mkdir(exist_ok=True)
    (R / f"tables/parity{p}.json").write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    parity(init(sys.argv[1]), *map(int, sys.argv[2:]))
