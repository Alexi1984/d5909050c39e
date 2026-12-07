import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import unittest

import numpy as np

from f7vt25v5.toy_scene_metric.data import build_pairs
from f7vt25v5.toy_scene_metric.diagnostics import (deviation_causes, group_masks, initialize_worker,
                                                         scan_pairs, scan_summary, solve_batch)
from f7vt25v5.toy_scene_metric.geometry import Scene, trajectory_clearance


class DiagnosticTests(unittest.TestCase):
    def test_spawn_workers_preserve_paths_endpoints_and_solver_status(self):
        config = json.loads((Path(__file__).resolve().parents[2] / "configs/toy_scene_metric/t2a_b1.json").read_text())
        config["metric"]["max_iterations"] = 2
        a0, a1 = np.zeros((1, 8, 2), np.float32), np.zeros((1, 8, 2), np.float32)
        a0[:, 0], a1[:, 0] = [0.8, 0.4], [0.8, -0.4]
        geometry = dict(positions=np.array([[0.1, 0.5]]), circles=np.array([[[0.5, 0.5, 0.1]]]),
                        present=np.array([[True]]), robot_radius=0.015)
        job = config, "conformal", "soft", geometry, a0, a1, np.array([False])
        expected = solve_batch(job)
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(1,)) as pool:
            actual = list(pool.map(solve_batch, [job, job]))
        for points, velocities, info in actual:
            np.testing.assert_array_equal(points[:, 0], a0)
            np.testing.assert_array_equal(points[:, -1], a1)
            np.testing.assert_allclose(points, expected[0], atol=1e-7)
            np.testing.assert_allclose(velocities, expected[1], atol=1e-7)
            for key in info:
                if key != "seconds_per_path":
                    np.testing.assert_allclose(info[key], expected[2][key], atol=1e-7)

    def test_scan_matches_independent_swept_geometry_and_excludes_endpoints(self):
        config = json.loads((Path(__file__).resolve().parents[2] / "configs/toy_scene_metric/t2a_b1.json").read_text())
        scene = Scene([0.1, 0.5], [0.9, 0.5], [[0.5, 0.55, 0.1]], layout_id="scan")
        pairs = build_pairs([scene], [np.array([[0.1, 0.5], [0.3, 0.3], [0.7, 0.3], [0.9, 0.5]])])
        actual = scan_pairs(pairs, [scene], config, batch_size=2)
        for i in range(len(pairs.a0)):
            a0, a1 = pairs.a0[i].double().numpy(), pairs.a1[i].double().numpy()
            gaps = np.array([trajectory_clearance(scene, pairs.positions[i], (1 - s) * a0 + s * a1, False)
                             for s in np.linspace(0, 1, 257)])
            self.assertAlmostEqual(actual["source_gap"][i], gaps[0])
            self.assertAlmostEqual(actual["target_gap"][i], gaps[-1])
            self.assertAlmostEqual(actual["interior_gap"][i], gaps[1:-1].min())
            self.assertLessEqual(actual["lower_bound"][i], gaps.min())

    def test_fallback_uses_union_after_shrink_and_soft_skip_geometry(self):
        arrays = dict(source_gap=np.array([-0.003, -0.005, 0.1]),
                      target_gap=np.array([0.1, 0.1, -0.006]),
                      grid_gap=np.array([-0.003, -0.005, -0.006]),
                      lower_bound=np.array([-0.004, -0.006, -0.007]),
                      interior_gap=np.array([0.06, 0.01, -0.001]))
        settings = dict(shrink=0.004, ell=0.05)
        skip, fallback = group_masks(arrays, settings, "hard")
        np.testing.assert_array_equal(fallback, [False, True, True])
        self.assertFalse(skip.any())
        report = scan_summary(arrays, 0.05)
        self.assertEqual(report["endpoints"]["0.004"]["hard_to_soft"]["count"], 2)
        self.assertEqual(report["endpoints"]["0.008"]["hard_to_soft"]["count"], 0)
        self.assertEqual(report["interior_collision"]["count"], 1)

    def test_large_deviation_association_distinguishes_two_sides_and_bridge(self):
        circles = [[0.45, 0.64, 0.1], [0.55, 0.36, 0.1]]
        scene = Scene([0.1, 0.5], [0.9, 0.5], circles)
        demo = np.array([[0.1, 0.5], [0.5, 0.9], [0.9, 0.5]])
        result = deviation_causes([scene], [demo], 0.06)
        self.assertEqual(result["both_sides_within_guard"]["count"], 1)
        self.assertEqual(result["opposite_guard_discs_overlap"]["count"], 1)
        self.assertEqual(result["large_deviations"]["0.28"]["all"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
