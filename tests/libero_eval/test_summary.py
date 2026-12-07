import json
import os
from pathlib import Path
import unittest
from scripts.server.libero_eval.summarize import tables


class SummaryTests(unittest.TestCase):
    def test_success_collision_and_joint_success_are_distinct(self):
        directory = Path(os.environ["AG_RUN_DIR"]) / "outputs/summary_fixture"
        directory.mkdir()
        path = directory / "result.json"
        rows = [dict(success=s, contacts=dict(collided=c, collided_exempt_held_support=False, event_count=int(c)))
                for s, c in [(True, False), (True, True), (False, True), (False, False)]]
        with path.open("x") as f:
            json.dump(dict(trials=rows), f)
        summary = dict(task_results=[dict(complete=True, result_paths=[str(path)], suite="test", trials=4)])
        success, collision = tables(summary)
        self.assertEqual(success[-1]["success_rate"], .5)
        self.assertEqual(success[-1]["success_without_collision_rate"], .25)
        self.assertEqual(collision[-1]["collision_rate"], .5)
        rows[0].pop("contacts")
        missing = directory / "missing_contacts.json"
        with missing.open("x") as f:
            json.dump(dict(trials=rows), f)
        summary["task_results"][0]["result_paths"] = [str(missing)]
        with self.assertRaises(ValueError):
            tables(summary)
