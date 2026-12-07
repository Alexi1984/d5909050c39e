import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from f7vt25v5.toy_scene_metric.data import TrainingPairs, build_pairs, history_block
from f7vt25v5.toy_scene_metric.evaluation import affected_training_pairs, aggregate, rollout
from f7vt25v5.toy_scene_metric.geometry import (
    Scene, collides, observation, point_segment_distance, segment_clearance, trajectory_clearance,
)
from f7vt25v5.toy_scene_metric.model import VelocityMLP, euler_sample
from f7vt25v5.toy_scene_metric.paths import DiscretePath, LinearPath
from f7vt25v5.toy_scene_metric.planning import plan, resample_polyline
from f7vt25v5.toy_scene_metric.run import validate_config, write_json
from f7vt25v5.toy_scene_metric.scenes import assert_disjoint, make_shifted, make_split
from f7vt25v5.toy_scene_metric.training import train


CONFIG = Path(__file__).resolve().parents[2] / "configs/toy_scene_metric/t1_smoke.json"


def configuration():
    return json.loads(CONFIG.read_text())


def fixture_scene():
    return Scene([0.1, 0.5], [0.9, 0.5], [[0.5, 0.5, 0.1]], 0.02, layout_id="fixture")


class GeometryTests(unittest.TestCase):
    def test_point_segment_and_degenerate_segment(self):
        np.testing.assert_allclose(point_segment_distance([[0.5, 1], [-1, 0], [2, 0]], [0, 0], [1, 0]), [1, 1, 1])
        self.assertAlmostEqual(float(point_segment_distance([3, 4], [0, 0], [0, 0])), 5)

    def test_segment_tunneling_even_when_endpoints_are_free(self):
        scene = fixture_scene()
        self.assertGreater(segment_clearance(scene, scene.start, scene.start), 0)
        self.assertGreater(segment_clearance(scene, scene.goal, scene.goal), 0)
        self.assertAlmostEqual(segment_clearance(scene, scene.start, scene.goal), -0.12)
        self.assertTrue(collides(scene, scene.start, [[0.8, 0]]))

    def test_tangency_and_positive_gap(self):
        scene = fixture_scene()
        self.assertTrue(collides(scene, [0.2, 0.62], [[0.6, 0]]))
        self.assertAlmostEqual(segment_clearance(scene, [0.2, 0.65], [0.8, 0.65]), 0.03)

    def test_initial_point_zero_action_and_workspace_wall(self):
        scene = fixture_scene()
        self.assertTrue(collides(scene, [0.5, 0.5], []))
        self.assertTrue(collides(scene, [0.5, 0.5], [[0, 0]]))
        self.assertTrue(collides(scene, [0.1, 0.1], [[-0.2, 0]]))

    def test_observation_padding_mask_and_deterministic_order(self):
        scene = Scene([0.1, 0.1], [0.9, 0.9], [[0.7, 0.5, 0.1], [0.3, 0.4, 0.08]])
        result = observation(scene, [0.2, 0.2], 3)
        self.assertEqual(result.shape, (16,))
        np.testing.assert_allclose(result[:4], [0.2, 0.2, 0.9, 0.9])
        np.testing.assert_allclose(result[4:8], [0.3, 0.4, 0.08, 1])
        np.testing.assert_array_equal(result[-4:], 0)
        with self.assertRaises(ValueError):
            observation(scene, scene.start, 1)

    def test_rejects_nonfinite_geometry_and_actions(self):
        with self.assertRaises(ValueError):
            Scene([float("nan"), 0], [1, 1], [])
        with self.assertRaises(ValueError):
            trajectory_clearance(fixture_scene(), [0.1, 0.1], [[float("nan"), 0]])
        with self.assertRaises(ValueError):
            trajectory_clearance(fixture_scene(), [float("nan"), 0.1], [[0, 0]])

    def test_vectorized_clearance_matches_individual_swept_segments(self):
        scene = fixture_scene()
        rng = np.random.default_rng(20)
        for _ in range(20):
            actions = rng.normal(0, 0.06, (8, 2))
            actions[3] = 0
            vertices = np.vstack((scene.start, scene.start + np.cumsum(actions, axis=0)))
            expected = min(segment_clearance(scene, a, b) for a, b in zip(vertices[:-1], vertices[1:]))
            self.assertAlmostEqual(trajectory_clearance(scene, scene.start, actions), expected, places=12)


class PlannerTests(unittest.TestCase):
    def test_route_around_obstacle_has_swept_margin(self):
        scene = fixture_scene()
        positions = plan(scene, margin=0.02, step_size=0.025)
        np.testing.assert_allclose(positions[0], scene.start)
        np.testing.assert_allclose(positions[-1], scene.goal)
        self.assertGreaterEqual(trajectory_clearance(scene, positions[0], np.diff(positions, axis=0)), 0.02)
        self.assertLessEqual(float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max()), 0.025 + 1e-9)
        self.assertGreater(np.max(np.abs(positions[:, 1] - 0.5)), 0.12)

    def test_uniform_arc_length_on_straight_route(self):
        positions = resample_polyline([[0, 0], [0.1, 0]], 0.03)
        np.testing.assert_allclose(np.diff(positions[:, 0]), [0.03, 0.03, 0.03, 0.01])

    def test_rejects_infeasible_start(self):
        scene = fixture_scene()
        scene.start = np.array([0.5, 0.5])
        with self.assertRaises(ValueError):
            plan(scene)

    def test_seeded_demonstrations_have_margin_and_variability(self):
        config = configuration()
        scenes, demos, _ = make_split("test", 9, 8, config["scene"], config["planner"])
        repeated, _, _ = make_split("test", 9, 8, config["scene"], config["planner"])
        self.assertEqual([s.fingerprint() for s in scenes], [s.fingerprint() for s in repeated])
        self.assertGreater(np.std([s.start[1] for s in scenes]), 0.01)
        self.assertGreater(np.std([s.circles[0, 2] for s in scenes]), 0.001)
        for scene, positions in zip(scenes, demos):
            self.assertGreaterEqual(trajectory_clearance(scene, positions[0], np.diff(positions, axis=0)), config["planner"]["margin"])


class DataTests(unittest.TestCase):
    def test_history_zero_padding_and_last_eight_executed_actions(self):
        np.testing.assert_array_equal(history_block([]), np.zeros((8, 2)))
        actions = np.arange(24).reshape(12, 2)
        np.testing.assert_array_equal(history_block(actions[:2])[:6], 0)
        np.testing.assert_array_equal(history_block(actions[:2])[-2:], actions[:2])
        np.testing.assert_array_equal(history_block(actions), actions[-8:])

    def test_pairs_future_padding_terminal_and_condition_alignment(self):
        scene = Scene([0.1, 0.5], [0.4, 0.5], [], layout_id="data")
        positions = np.array([[0.1, 0.5], [0.2, 0.5], [0.3, 0.5], [0.4, 0.5]])
        pairs = build_pairs([scene], [positions])
        self.assertEqual(pairs.a0.shape, (4, 8, 2))
        self.assertEqual(pairs.condition.shape, (4, 16))
        np.testing.assert_array_equal(pairs.a0[0], 0)
        np.testing.assert_array_equal(pairs.a1[3], 0)
        np.testing.assert_allclose(pairs.a0[2, -2:], [[0.1, 0], [0.1, 0]])
        np.testing.assert_allclose(pairs.a1[2, 0], [0.1, 0])
        np.testing.assert_array_equal(pairs.a1[2, 1:], 0)
        np.testing.assert_allclose(pairs.condition[:, :2], positions)
        self.assertEqual(pairs.sample_ids[2], "data:t=2")

    def test_independent_partitions_and_duplicate_detection(self):
        config = configuration()
        partitions = {name: make_split(name, seed, 4, config["scene"], config["planner"])[0]
                      for name, seed in (("train", 17), ("validation", 18), ("test", 19))}
        self.assertEqual(assert_disjoint(partitions), 12)
        partitions["duplicate"] = [partitions["train"][0]]
        with self.assertRaises(ValueError):
            assert_disjoint(partitions)

    def test_shifted_levels_match_measured_reference_distance(self):
        config = configuration()
        levels = config["shifted"]["levels"]
        groups, references, _ = make_shifted("shifted", 31, 3, levels, config["scene"], config["planner"])
        self.assertEqual(assert_disjoint(groups), 12)
        for i, reference in enumerate(references):
            for level in levels:
                scene = groups[str(level)][i]
                self.assertAlmostEqual(reference["levels"][str(level)]["measured_center_distance"],
                                       level * reference["radius"], places=10)
                route = np.asarray(reference["route"])
                self.assertEqual(collides(scene, route[0], np.diff(route, axis=0)), level <= 1)
                self.assertGreater(trajectory_clearance(scene, scene.start, np.diff(plan(scene, **config["planner"]), axis=0)), 0)

    def test_configuration_rejects_reused_split_seeds(self):
        config = configuration()
        validate_config(config)
        config["splits"]["test"]["seed"] = config["splits"]["train"]["seed"]
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_configuration_rejects_unknown_path_source(self):
        config = configuration()
        config["path"]["source"] = "typo"
        with self.assertRaises(ValueError):
            validate_config(config)


class PathTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(4)
        self.a0 = torch.randn(12, 8, 2, generator=generator) * 0.03
        self.a1 = torch.randn(12, 8, 2, generator=generator) * 0.03
        self.ids = np.asarray([f"pair:{i}" for i in range(12)])
        self.direct = LinearPath(self.a0, self.a1)
        self.cached = DiscretePath.from_linear(self.a0, self.a1, self.ids, knots=9)

    def test_direct_and_cached_points_velocities_at_knots_and_between(self):
        for s in (0, 0.01, 0.125, 0.25, 0.333, 0.5, 0.75, 0.99, 1):
            direct = self.direct.sample(torch.arange(12), torch.full((12,), s))
            cached = self.cached.sample(torch.arange(12), torch.full((12,), s))
            for a, b in zip(direct, cached):
                torch.testing.assert_close(a, b, atol=2e-7, rtol=2e-5)

    def test_same_loss_and_parameter_gradients_for_two_sources(self):
        torch.manual_seed(7)
        first = VelocityMLP(16, hidden_dim=32, depth=2)
        second = copy.deepcopy(first)
        condition = torch.randn(12, 16)
        times = torch.linspace(0.01, 0.99, 12)
        losses = []
        for model, path in ((first, self.direct), (second, self.cached)):
            points, target = path.sample(torch.arange(12), times)
            loss = ((model(points, times, condition) - target) / 0.035).square().mean()
            loss.backward()
            losses.append(loss)
        torch.testing.assert_close(losses[0], losses[1], atol=2e-6, rtol=2e-5)
        for a, b in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)

    def test_training_and_sampling_match_for_both_path_sources(self):
        scene = fixture_scene()
        pairs = build_pairs([scene], [plan(scene, margin=0.02, step_size=0.025)])
        direct = LinearPath(pairs.a0, pairs.a1)
        cached = DiscretePath.from_linear(pairs.a0, pairs.a1, pairs.sample_ids)
        config = configuration()
        config["model"] = dict(hidden_dim=32, depth=2)
        config["training"].update(steps=4, batch_size=16, log_every=2, validation_pairs=16)
        models, reports = [], []
        for path in (direct, cached):
            directory = Path(tempfile.mkdtemp(prefix="training-parity-",
                             dir=Path(os.environ["AG_RUN_DIR"]) / "outputs"))
            model, report = train(pairs, pairs, path, path, config, directory)
            models.append(model)
            reports.append(report)
        self.assertEqual(reports[0]["selected_step"], reports[1]["selected_step"])
        self.assertAlmostEqual(reports[0]["normalized_val_mse"], reports[1]["normalized_val_mse"], places=6)
        for a, b in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        for nfe in (1, 2, 5, 10):
            first = euler_sample(models[0], pairs.a0, pairs.condition, nfe)[0]
            second = euler_sample(models[1], pairs.a0, pairs.condition, nfe)[0]
            torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)

    def test_nonuniform_curved_path_velocity_is_actual_derivative(self):
        times = torch.tensor([0.0, 0.3, 1.0])
        points = times.square()[None, :, None, None].expand(1, 3, 8, 2).clone()
        velocities = (2 * times)[None, :, None, None].expand_as(points).clone()
        path = DiscretePath(times, points, velocities, ["curve"])
        s = torch.tensor([0.2, 0.7])
        value, velocity = path.sample([0, 0], s)
        torch.testing.assert_close(value[:, 0, 0], s.square(), atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(velocity[:, 0, 0], 2 * s, atol=1e-6, rtol=1e-5)
        plus, _ = path.sample([0, 0], s + 0.001)
        minus, _ = path.sample([0, 0], s - 0.001)
        torch.testing.assert_close((plus - minus) / 0.002, velocity, atol=2e-4, rtol=1e-4)

    def test_archive_roundtrip_and_no_overwrite(self):
        directory = Path(tempfile.mkdtemp(prefix="path-test-", dir=Path(os.environ["AG_RUN_DIR"]) / "outputs"))
        archive = directory / "paths.npz"
        self.cached.save(archive)
        restored = DiscretePath.load(archive, self.a0, self.a1, self.ids)
        torch.testing.assert_close(restored.points, self.cached.points)
        with self.assertRaises(FileExistsError):
            self.cached.save(archive)
        write_json(directory / "record.json", {"ok": True})
        with self.assertRaises(FileExistsError):
            write_json(directory / "record.json", {"ok": False})

    def test_rejects_misaligned_pairs_and_changed_endpoints(self):
        with self.assertRaises(ValueError):
            self.cached.validate_pairs(self.a0, self.a1, self.ids[::-1])
        with self.assertRaises(ValueError):
            self.cached.validate_pairs(self.a0 + 0.1, self.a1, self.ids)

    def test_rejects_bad_knots_shapes_and_nonfinite_values(self):
        for times in ([0.0, 0.5, 0.5], [0.1, 0.5, 1.0]):
            with self.assertRaises(ValueError):
                DiscretePath(times, torch.zeros(12, 3, 8, 2), torch.zeros(12, 3, 8, 2), self.ids)
        with self.assertRaises(ValueError):
            DiscretePath([0, 1], torch.zeros(12, 3, 8, 2), torch.zeros(12, 3, 8, 2), self.ids)
        with self.assertRaises(ValueError):
            DiscretePath([0, 1], torch.full((12, 2, 8, 2), float("nan")), torch.zeros(12, 2, 8, 2), self.ids)

    def test_rejects_out_of_range_queries(self):
        for path in (self.direct, self.cached):
            for indices, s in (([0], [1.1]), ([-1], [0.5]), ([12], [0.5]), ([0, 1], [0.5])):
                with self.assertRaises(ValueError):
                    path.sample(indices, s)


class SamplingAndMetricTests(unittest.TestCase):
    def test_euler_exact_evaluation_budget_and_dense_output(self):
        class ConstantField:
            calls = 0

            def __call__(self, actions, s, condition):
                self.calls += 1
                return torch.ones_like(actions) * 0.04

        for steps in (1, 2, 5, 10):
            field = ConstantField()
            endpoint, probes = euler_sample(field, torch.zeros(2, 8, 2), torch.zeros(2, 16), steps)
            self.assertEqual(field.calls, steps)
            torch.testing.assert_close(endpoint, torch.full((2, 8, 2), 0.04))
            for s, value in probes.items():
                torch.testing.assert_close(value, torch.full_like(value, s * 0.04))

    def test_collision_uses_full_swept_segment_and_stops_execution(self):
        actions = np.zeros((8, 2))
        actions[0] = [0.8, 0]
        policy = lambda history, condition: (actions, {s: actions * s for s in (0.25, 0.5, 0.75)})
        result, trace = rollout(fixture_scene(), policy, 8, 3, 4, 30, 0.01)
        self.assertTrue(result["collision"])
        self.assertFalse(result["reached"])
        self.assertIsNone(result["steps_to_goal"])
        self.assertEqual(result["executed_steps"], 1)
        self.assertAlmostEqual(result["min_clearance"], -0.12)
        self.assertEqual(result["endpoint_collision_count"], 1)
        self.assertEqual(result["intermediate_collision_count"], {"0.25": 0, "0.5": 1, "0.75": 1})
        self.assertEqual(len(trace["executed_actions"]), 1)

    def test_endpoint_full_block_distinct_from_safe_executed_prefix(self):
        scene = Scene([0.1, 0.5], [0.9, 0.5], [], 0.01)
        actions = np.tile([0.1, 0], (8, 1))
        histories = []

        def policy(history, condition):
            histories.append(history.copy())
            return actions, {s: s * actions for s in (0.25, 0.5, 0.75)}

        result, _ = rollout(scene, policy, 8, 3, 4, 30, 1e-5)
        summary = aggregate([result])
        self.assertTrue(result["reached"])
        self.assertEqual(result["steps_to_goal"], 8)
        self.assertAlmostEqual(result["min_clearance"], 0.09)
        self.assertEqual(summary["episode_collision_rate"], 0)
        self.assertEqual(summary["endpoint_block_collision_rate"], 0.5)
        self.assertEqual(summary["executed_prefix_collision_rate"], 0)
        self.assertEqual(summary["intermediate_block_collision_rate"]["0.75"], 0.5)
        np.testing.assert_array_equal(histories[0], 0)
        np.testing.assert_array_equal(histories[1][:4], 0)
        np.testing.assert_allclose(histories[1][-4:], actions[:4])

    def test_goal_stops_inside_execution_prefix(self):
        scene = Scene([0.1, 0.5], [0.3, 0.5], [], 0)
        actions = np.tile([0.1, 0], (8, 1))
        policy = lambda history, condition: (actions, {s: s * actions for s in (0.25, 0.5, 0.75)})
        result, trace = rollout(scene, policy, 8, 3, 4, 30, 1e-5)
        self.assertEqual(result["steps_to_goal"], 2)
        self.assertEqual(trace["blocks"][0]["executed_steps"], 2)

    def test_timeout_and_no_success_step_average(self):
        scene = Scene([0.1, 0.5], [0.9, 0.5], [], 0.01)
        actions = np.zeros((8, 2))
        policy = lambda history, condition: (actions, {s: actions for s in (0.25, 0.5, 0.75)})
        result, _ = rollout(scene, policy, 8, 3, 4, 7, 0.01)
        self.assertEqual(result["executed_steps"], 7)
        self.assertFalse(result["reached"])
        self.assertIsNone(aggregate([result])["mean_steps_to_goal"])

    def test_initial_goal_has_zero_blocks_and_null_block_rates(self):
        scene = Scene([0.2, 0.2], [0.2, 0.2], [], 0)
        result, _ = rollout(scene, lambda *_: self.fail("No generation expected"), 8, 3, 4, 10, 0.01)
        self.assertEqual(result["steps_to_goal"], 0)
        self.assertIsNone(aggregate([result])["endpoint_block_collision_rate"])

    def test_aggregate_pools_blocks_rather_than_episode_ratios(self):
        first = dict(collision=True, reached=False, min_clearance=-0.1, steps_to_goal=None,
                     executed_steps=1, block_count=1, endpoint_collision_count=1,
                     executed_prefix_collision_count=1,
                     intermediate_collision_count={"0.25": 0, "0.5": 1, "0.75": 1})
        second = dict(first, collision=False, reached=True, min_clearance=0.2, steps_to_goal=12,
                      executed_steps=12, block_count=3, endpoint_collision_count=0,
                      executed_prefix_collision_count=0,
                      intermediate_collision_count={"0.25": 0, "0.5": 0, "0.75": 0})
        result = aggregate([first, second])
        self.assertEqual(result["reach_rate"], 0.5)
        self.assertEqual(result["endpoint_block_collision_rate"], 0.25)
        self.assertEqual(result["mean_steps_to_goal"], 12)
        self.assertAlmostEqual(result["mean_min_clearance"], 0.05)


class AffectedPairTests(unittest.TestCase):
    @staticmethod
    def pairs(scene, positions, a0=None, a1=None):
        count = len(positions)
        if a0 is None:
            a0 = torch.zeros(count, 8, 2)
        if a1 is None:
            a1 = torch.zeros(count, 8, 2)
            a1[:, 0, 0] = 0.8
        return TrainingPairs(a0, a1, torch.zeros(count, 16),
                             np.asarray([f"pair:{i}" for i in range(count)]),
                             np.asarray([scene.layout_id] * count), np.asarray(positions), np.arange(count))

    def test_counts_pairs_with_any_affected_block_and_surface_gap(self):
        scene = fixture_scene()
        pairs = self.pairs(scene, [[0.1, y] for y in (0.5, 0.635, 0.65, 0.68)])
        summary, evidence = affected_training_pairs(pairs, [scene])
        self.assertEqual(summary["pair_count"], 4)
        self.assertEqual(summary["sampled_blocks"], 36)
        self.assertEqual(summary["collision"], dict(count=1, fraction=0.25))
        self.assertEqual(summary["within_r"], dict(count=2, fraction=0.5))
        self.assertEqual(summary["within_2r"], dict(count=3, fraction=0.75))
        np.testing.assert_allclose(evidence["min_obstacle_clearance"], [-0.12, 0.015, 0.03, 0.06], atol=1e-9)
        np.testing.assert_array_equal(evidence["sample_ids"], pairs.sample_ids)
        self.assertEqual(evidence["obstacle_clearances"].shape, (4, 9))
        # Many colliding intermediate blocks still count as one affected pair.
        self.assertGreater(np.count_nonzero(evidence["obstacle_clearances"][0] <= 0), 1)

    def test_safe_endpoint_blocks_can_have_colliding_intermediate_block(self):
        scene = fixture_scene()
        a0, a1 = torch.zeros(1, 8, 2), torch.zeros(1, 8, 2)
        a0[0, 0], a1[0, 0] = torch.tensor([0.8, 0.4]), torch.tensor([0.8, -0.4])
        pairs = self.pairs(scene, [scene.start], a0, a1)
        self.assertFalse(collides(scene, scene.start, a0[0]))
        self.assertFalse(collides(scene, scene.start, a1[0]))
        summary, _ = affected_training_pairs(pairs, [scene])
        self.assertEqual(summary["collision"]["fraction"], 1)

    def test_strict_radius_thresholds(self):
        scene = Scene([0.125, 0.5], [0.875, 0.5], [[0.5, 0.5, 0.125]],
                      robot_radius=0.03125, layout_id="threshold")
        pairs = self.pairs(scene, [[0.125, 0.6875], [0.125, 0.71875]])
        summary, evidence = affected_training_pairs(pairs, [scene])
        np.testing.assert_array_equal(evidence["min_obstacle_clearance"], [0.03125, 0.0625])
        self.assertEqual(summary["within_r"]["count"], 0)
        self.assertEqual(summary["within_2r"]["count"], 1)

    def test_obstacle_free_pairs_exclude_wall_collision(self):
        scene = Scene([0.99, 0.5], [0.5, 0.5], [], 0.02, layout_id="walls")
        pairs = self.pairs(scene, [scene.start])
        self.assertTrue(collides(scene, scene.start, pairs.a1[0]))
        summary, evidence = affected_training_pairs(pairs, [scene])
        for key in ("collision", "within_r", "within_2r"):
            self.assertEqual(summary[key]["count"], 0)
        self.assertTrue(np.isinf(evidence["min_obstacle_clearance"]).all())


if __name__ == "__main__":
    unittest.main()
