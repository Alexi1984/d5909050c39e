import unittest

import numpy as np
import torch
from torch import nn

from f7vt25v5.toy_scene_metric.metric import SceneMetric
from f7vt25v5.toy_scene_metric.t2b_model import FlowMapMLP, phi, flow_map_losses, endpoint_penalty, flow_map_sample
from f7vt25v5.toy_scene_metric.t2b_statistics import choose_setting, toy_gate, paired, METRIC_ARMS, binomial_se


class ConstantMap(nn.Module):
    def __init__(self, value=2.):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))
        self.action_scale = 1.
        self.calls = 0

    def forward(self, action, s, r, condition):
        self.calls += 1
        return torch.ones_like(action) * self.value


class LinearField(ConstantMap):
    def forward(self, action, s, r, condition):
        return self.value * action


class FlowMapTests(unittest.TestCase):
    def test_handmade_anchor_consistency_and_stop_gradient(self):
        model = ConstantMap()
        a = torch.ones(1, 1, 2)
        s, r, c = torch.tensor([0.]), torch.tensor([1.]), torch.zeros(1, 2)
        anchor, consistency = flow_map_losses(model, a, s, r, c, torch.ones_like(a))
        self.assertEqual(anchor.item(), 1.)
        self.assertEqual(consistency.item(), 0.)
        anchor.backward()
        self.assertEqual(model.value.grad.item(), 2.)
        field = LinearField(value=1.)
        anchor, consistency = flow_map_losses(field, a, s, r, c, a)
        self.assertEqual(anchor.item(), 0.)
        # One jump = 2; two midpoint jumps = 2.25. Difference / (r-s) = -.25.
        self.assertEqual(consistency.item(), .0625)
        consistency.backward()
        self.assertAlmostEqual(field.value.grad.item(), -.5)
        with torch.no_grad():
            target = phi(field, phi(field, a, s, (s+r)/2, c), (s+r)/2, r, c)
        explicit = ((phi(field, a, s, r, c) - target) / (r-s)[:, None, None]).square().mean()
        self.assertAlmostEqual(explicit.item(), consistency.item())

    def test_diagonal_is_velocity_and_phi_is_identity(self):
        torch.manual_seed(3)
        model = FlowMapMLP(4, horizon=2, hidden_dim=8, depth=2, action_scale=1.).double()
        a, c = torch.randn(3, 2, 2, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
        s = torch.full((3,), .3, dtype=torch.float64)
        self.assertTrue(torch.equal(phi(model, a, s, s, c), a))
        eps = 1e-6
        derivative = (phi(model, a, s, s+eps, c)-a) / eps
        torch.testing.assert_close(derivative, model(a, s, s, c), atol=1e-6, rtol=1e-6)

    def test_jump_counts_shapes_and_midpoints(self):
        for steps in (1, 2, 5, 10):
            model = ConstantMap()
            a, c = torch.zeros(3, 8, 2), torch.zeros(3, 4)
            endpoint, probes = flow_map_sample(model, a, c, steps)
            self.assertEqual(model.calls, steps)
            self.assertEqual(endpoint.shape, a.shape)
            self.assertEqual(len(probes), steps)
            torch.testing.assert_close(endpoint, torch.full_like(a, 2.))
            for s, value in probes.items():
                torch.testing.assert_close(value, torch.full_like(a, 2*s))
        with self.assertRaises(ValueError):
            flow_map_sample(ConstantMap(), a, c, 0)


class EndpointPenaltyTests(unittest.TestCase):
    def test_value_gradient_and_inactive_circle(self):
        metric = SceneMetric([[0., 0.]], [[[.1, 0., .02], [0., 0., 0.]]], [[True, False]],
                             robot_radius=0., action_scale=1.)
        endpoint = torch.tensor([[[.06, 0.]]], dtype=torch.float64, requires_grad=True)
        loss = endpoint_penalty(endpoint, metric)
        self.assertAlmostEqual(loss.item(), .36)
        loss.backward()
        self.assertAlmostEqual(endpoint.grad[0, 0, 0].item(), 24.)
        self.assertAlmostEqual(endpoint.grad[0, 0, 1].item(), 0.)
        eps = 1e-6
        plus = endpoint.detach().clone(); plus[0, 0, 0] += eps
        minus = endpoint.detach().clone(); minus[0, 0, 0] -= eps
        self.assertAlmostEqual(((endpoint_penalty(plus, metric)-endpoint_penalty(minus, metric))/(2*eps)).item(), 24., places=6)

    def test_gradient_reaches_network_output(self):
        metric = SceneMetric([[0., 0.]], [[[.1, 0., .02]]], [[True]], robot_radius=0., action_scale=1.)
        network = ConstantMap(value=.06)
        a = torch.zeros(1, 1, 2)
        # Only the x channel contributes in this constructed example.
        endpoint = network(a, torch.zeros(1), torch.ones(1), torch.zeros(1, 1)) * torch.tensor([1., 0.])
        endpoint_penalty(endpoint, metric).backward()
        self.assertAlmostEqual(network.value.grad.item(), 24., places=4)


class SelectionTests(unittest.TestCase):
    def test_tuning_feasibility_ties_fallback(self):
        rows = [dict(setting=1, iid_reach=.89, shift_collision=.05),
                dict(setting=2, iid_reach=.92, shift_collision=.2),
                dict(setting=3, iid_reach=.93, shift_collision=.2)]
        self.assertEqual(choose_setting(rows, .94)["selected"]["setting"], 3)
        result = choose_setting(rows, .99)
        self.assertEqual(result["selected"]["setting"], 3)
        self.assertFalse(result["constraint_satisfied"])
        self.assertTrue(choose_setting([rows[1]], .94)["constraint_satisfied"])

    def test_gate_validation_winner_paired_se_and_three_tests(self):
        val = {a: [.4, .4, .4] for a in METRIC_ARMS}
        val["directional-soft"] = [.1, .1, .1]
        test = {a: dict(collision=[.3, .3, .3], reach=[.9, .9, .9]) for a in (*METRIC_ARMS, "straight", "same-information")}
        test["straight"]["collision"] = [.5, .6, .7]
        result = toy_gate(val, test)
        self.assertEqual(result["winner"], "directional-soft")
        self.assertAlmostEqual(result["collision_reduction"]["se"], .1/np.sqrt(3))
        self.assertTrue(result["passed"])
        test["same-information"]["collision"] = [.29]*3
        self.assertFalse(toy_gate(val, test)["checks"]["no_worse_than_same_information"])
        test["directional-soft"]["reach"] = [.89]*3
        self.assertFalse(toy_gate(val, test)["checks"]["reach_noninferiority"])
        test["directional-soft"]["collision"] = test["straight"]["collision"]
        self.assertFalse(toy_gate(val, test)["checks"]["collision_reduction"])
        self.assertAlmostEqual(binomial_se(.5, 100), .05)
        self.assertAlmostEqual(paired([.5]*3, [.5]*3)["se"], 0.)


if __name__ == "__main__":
    unittest.main()
