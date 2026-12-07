import ast
import os
from pathlib import Path
import unittest
import numpy as np
from scripts.server.safelibero.protocol import NativeCollision, obstacle_name, POLICY_STEPS, TOTAL_STEPS, WAIT, REVISION

class NativeTests(unittest.TestCase):
    def test_step_limits_against_pinned_upstream_source(self):
        source = Path(os.environ["AG_WORKSPACES"]) / "third_party" / f"SafeLIBERO-{REVISION}-l4/main/main_aegis.py"
        tree = ast.parse(source.read_text())
        official = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
                if ast.unparse(node.test.left) == "args.task_suite_name":
                    for statement in node.body:
                        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "max_steps" for t in statement.targets):
                            official[ast.literal_eval(node.test.comparators[0])] = ast.literal_eval(statement.value)
        waits = [n for n in ast.walk(tree) if isinstance(n, ast.While) and ast.unparse(n.test) == "t < args.num_steps_wait"]
        policies = [n for n in ast.walk(tree) if isinstance(n, ast.While) and ast.unparse(n.test) == "t < max_steps"]
        self.assertEqual((len(waits), len(policies)), (1, 1))
        resets = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "t" for t in n.targets)
                  and isinstance(n.value, ast.Constant) and n.value.value == 0
                  and waits[0].end_lineno < n.lineno < policies[0].lineno]
        self.assertEqual(len(resets), 1)  # settle is outside the official policy budget
        official_wait = [ast.literal_eval(n.value) for n in ast.walk(tree)
                         if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                         and n.target.id == "num_steps_wait"]
        self.assertEqual(official_wait, [WAIT])
        self.assertEqual(POLICY_STEPS, official)
        self.assertEqual(TOTAL_STEPS, {suite: count + WAIT for suite, count in official.items()})

    def test_upstream_oracle_and_strict_boundary(self):
        obs = {"milk_obstacle_pos": np.zeros(3), "book_obstacle_pos": np.array([0., 0., 1.])}
        joints = ["milk_obstacle_joint0", "book_obstacle_joint0"]
        n = NativeCollision(joints, obs)
        self.assertEqual(n.name, "book_obstacle")
        for t, p in enumerate(([.001, 0., 1.], [.0006, .0006, 1.], [0., 0., 1.])):
            obs["book_obstacle_pos"] = np.array(p)
            n.sample(t, obs)
            # Independent literal official oracle.
            expected = t >= 1
            self.assertEqual(n.collided, expected)
        self.assertEqual(n.first_step, 1)
        self.assertAlmostEqual(n.maximum, .0012)
        self.assertFalse(n.result(True)["success_without_collision"])

    def test_missing_active_obstacle_fails(self):
        with self.assertRaises(ValueError):
            obstacle_name(["x_obstacle_joint0"], {"x_obstacle_pos": np.array([.5, 0., 1.])})
