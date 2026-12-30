import unittest
import numpy as np
from reference import project, solve


class ProjectionTest(unittest.TestCase):
    def test_constraints_and_nearest_feasible_path(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(17, 25, 2))
        d = rng.normal(size=(17, 2))
        y = project(x, d)
        np.testing.assert_allclose(y.sum(1), d, atol=1e-12)
        np.testing.assert_allclose(y[:, -1], 0)
        np.testing.assert_allclose(project(y, d), y, atol=1e-12)
        v = project(rng.normal(size=x.shape), [0, 0])
        np.testing.assert_allclose(((x-y)*v).sum((1, 2)), 0, atol=1e-12)

    def test_schedule_and_repeated_projection(self):
        prior = np.arange(50).reshape(25, 2)/100
        mu, sd = np.array([0.2, -0.5]), np.array([0.1, 0.3])
        d = np.array([5., -3.])
        calls = []

        def score(u):
            raw = u * sd + mu
            np.testing.assert_allclose(raw.sum(1), np.tile(d, (300, 1)), atol=1e-12)
            np.testing.assert_allclose(raw[:, -1], 0, atol=1e-12)
            calls.append(1)
            return np.square(u).sum((1, 2))

        for gap, t in [(50, 0), (75, 25)]:
            actions, cost = solve(prior, d, score, executed=t, gap=gap, mu=mu, sd=sd)
            np.testing.assert_allclose(actions, prior*sd + mu)
            self.assertEqual(cost, 0)
        self.assertEqual(len(calls), 0)
        for gap, t in [(25, 0), (50, 25), (75, 50)]:
            actions, cost = solve(prior, d, score, executed=t, gap=gap, mu=mu, sd=sd)
            np.testing.assert_allclose(actions.sum(0), d)
            self.assertEqual(cost, 4500)
        self.assertEqual(len(calls), 9)

    def test_unconstrained_baseline(self):
        path, count = solve(np.ones((25, 2)), None, lambda u: np.arange(len(u)),
                            executed=0, gap=50, mu=[0, 0], sd=[1, 1], iterations=30,
                            defer=False, project_paths=False)
        self.assertEqual(count, 45000)
        self.assertGreater(np.linalg.norm(path[-1]), 0)


if __name__ == "__main__":
    unittest.main()

