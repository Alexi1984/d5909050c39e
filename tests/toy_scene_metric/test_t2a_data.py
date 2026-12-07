import json
from pathlib import Path
import unittest

import numpy as np
import torch

from f7vt25v5.toy_scene_metric.data import build_pairs, noise_library
from f7vt25v5.toy_scene_metric.evaluation import model_policy
from f7vt25v5.toy_scene_metric.geometry import Scene, point_segment_distance, trajectory_clearance
from f7vt25v5.toy_scene_metric.model import VelocityMLP
from f7vt25v5.toy_scene_metric.paths import DiscretePath
from f7vt25v5.toy_scene_metric.scenes import make_split


class NoiseTests(unittest.TestCase):
    def setUp(self):
        scene = Scene([0.1, 0.5], [0.3, 0.5], [], layout_id="noise-test")
        self.pairs = build_pairs([scene], [np.array([[0.1, 0.5], [0.2, 0.5], [0.3, 0.5]])])

    def test_library_identity_determinism_and_network_seed_independence(self):
        torch.manual_seed(1)
        a = noise_library(self.pairs, 0.035)
        torch.manual_seed(999)
        b = noise_library(self.pairs, 0.035)
        torch.testing.assert_close(a.a0, b.a0, rtol=0, atol=0)
        self.assertEqual(len(a.a0), 24)
        self.assertEqual(len(set(a.sample_ids)), 24)
        self.assertEqual(a.sample_ids[9], "noise-test:t=1:noise=1")
        np.testing.assert_array_equal(a.noise_ids, np.tile(np.arange(8), 3))
        self.assertFalse(torch.equal(a.a0[0], a.a0[1]))
        c = noise_library(self.pairs, 0.035, sigma=0)
        torch.testing.assert_close(c.a0, c.history, rtol=0, atol=0)

    def test_library_prefix_does_not_depend_on_library_size(self):
        a = noise_library(self.pairs, 0.035, count=8)
        b = noise_library(self.pairs, 0.035, count=9)
        torch.testing.assert_close(a.a0.reshape(3, 8, 8, 2), b.a0.reshape(3, 9, 8, 2)[:, :8], rtol=0, atol=0)

    def test_discrete_endpoints_must_match_noisy_source(self):
        a = noise_library(self.pairs, 0.035)
        path = DiscretePath.from_linear(a.a0, a.a1, a.sample_ids)
        path.validate_pairs(a.a0, a.a1, a.sample_ids)
        with self.assertRaises(ValueError):
            path.validate_pairs(a.history, a.a1, a.sample_ids)

    def test_deployment_fresh_per_generation_common_across_nfe_and_models(self):
        first = VelocityMLP(16, hidden_dim=16, depth=1)
        second = VelocityMLP(16, hidden_dim=16, depth=1)
        a = model_policy(first, 1, (0.25,), 0.5, 123, "layout:1")
        b = model_policy(second, 10, (0.25,), 0.5, 123, "layout:1")
        c = model_policy(first, 1, (0.25,), 0.5, 123, "layout:2")
        history, condition = np.zeros((8, 2), np.float32), np.zeros(16, np.float32)
        sources = []
        for _ in range(3):
            a(history, condition)
            b(history, condition)
            c(history, condition)
            np.testing.assert_array_equal(a.last_source, b.last_source)
            self.assertFalse(np.array_equal(a.last_source, c.last_source))
            sources.append(a.last_source)
        self.assertFalse(np.array_equal(sources[0], sources[1]))


class HabitLayoutTests(unittest.TestCase):
    def test_training_distribution_clear_route_and_nonoverlapping_circles(self):
        config = json.loads((Path(__file__).resolve().parents[2] / "configs/toy_scene_metric/t2a_b1.json").read_text())
        scenes, demos, _ = make_split("unit", 71, 24, config["scene"], config["planner"])
        for scene, demo in zip(scenes, demos):
            delta = scene.goal - scene.start
            for j, (cx, cy, radius) in enumerate(scene.circles):
                center = np.array([cx, cy])
                fraction = (center - scene.start) @ delta / (delta @ delta)
                gap = point_segment_distance(center, scene.start, scene.goal) - radius - scene.robot_radius
                self.assertGreaterEqual(fraction, 0.2 - 1e-12)
                self.assertLessEqual(fraction, 0.8 + 1e-12)
                self.assertGreaterEqual(gap, -1e-12)
                self.assertLessEqual(gap, 0.1 + 1e-12)
                for other in scene.circles[j + 1:]:
                    self.assertGreater(np.linalg.norm(center - other[:2]), radius + other[2])
            self.assertGreater(trajectory_clearance(scene, scene.start, [delta]), 0)
            self.assertGreaterEqual(trajectory_clearance(scene, scene.start, np.diff(demo, axis=0)), config["planner"]["margin"])


if __name__ == "__main__":
    unittest.main()
