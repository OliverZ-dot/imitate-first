"""NumPy reference for a single PushT solve. See horizon/policy.py for batched training and evaluation."""
import numpy as np


def project(actions, target):
    """Project raw physical commands onto a displacement and terminal stop.

    actions has shape (..., L, D) with L >= 2. target may broadcast over the
    leading axes. The preceding command is assumed to be zero.
    """
    out = np.array(actions, dtype=float, copy=True)
    if out.ndim < 2 or out.shape[-2] < 2:
        raise ValueError("A plan needs at least two commands")
    m = out.shape[-2] - 1
    head = out[..., :m, :]
    residual = np.asarray(target) - head.sum(axis=-2)
    head += residual[..., None, :] / m
    out[..., -1, :] = 0.0
    return out


def solve(prior, displacement, score, *, executed, gap, mu, sd, iterations=3,
          seed=0, population=300, elites=30, defer=True, project_paths=True):
    """Plan from the current image and a goal image, using an external cost.

    prior is the standardized prior mean (25, 2). mu, sd are the physical
    action statistics (2,). displacement is in physical units. score takes
    standardized candidates (population, 25, 2) and returns one cost each.
    Return a physical plan and the number of predicted model transitions.
    """
    mean = np.asarray(prior, dtype=float)
    mu, sd = np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
    if mean.shape != (25, 2) or mu.shape != (2,) or sd.shape != (2,) or np.any(sd <= 0):
        raise ValueError("Expected a 25 by 2 prior and two positive action scales")
    if iterations < 1 or not 2 <= elites <= population:
        raise ValueError("Invalid CEM budget")
    if defer and executed + 25 < gap:
        return mean * sd + mu, 0
    rng = np.random.default_rng(seed)
    spread = np.ones_like(mean)
    for _ in range(iterations):
        u = mean + rng.standard_normal((population, *mean.shape)) * spread
        u[0] = mean
        if project_paths:
            u = (project(u * sd + mu, displacement) - mu) / sd
        costs = np.asarray(score(u))
        if costs.shape != (population,) or not np.isfinite(costs).all():
            raise ValueError("Expected one finite cost per candidate")
        best = u[np.argsort(costs)[:elites]]
        mean, spread = best.mean(0), best.std(0, ddof=1)
    return mean * sd + mu, iterations * population * 5


if __name__ == "__main__":
    # A deterministic example with a toy energy cost. No simulator is used.
    for t in (0, 25):
        plan, work = solve(np.zeros((25, 2)), [4., -2.], lambda x: (x*x).sum((1, 2)),
                           executed=t, gap=50, mu=[0., 0.], sd=[1., 1.])
        print(f"After {t} commands, displacement {plan.sum(0)}, transitions {work:,}")

