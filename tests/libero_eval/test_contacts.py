"""Threshold, exemptions, episode accounting and independent event reference."""
import json
from pathlib import Path
import unittest
import numpy as np
from scripts.server.libero_eval.contacts import load_rules, exempt_reason, EpisodeContacts


def pair(depth, actor="held", obstacle="table", support=True, target=False):
    return dict(actor_kind=actor, actor="bowl" if actor == "held" else "gripper",
                obstacle=obstacle, depth_m=depth, support=support,
                target_fixture=target, exempt_reason=None, geom_pair=["a", "b"])


class ContactTests(unittest.TestCase):
    def test_rules_and_three_fixture_classes(self):
        r = load_rules()
        self.assertEqual(list(r["fixture_tasks"].values()).count("whole_fixture"), 7)
        self.assertEqual(list(r["fixture_tasks"].values()).count("held_only"), 5)
        for mode in ("whole_fixture", "held_only", "none"):
            self.assertEqual(bool(exempt_reason("gripper", True, mode)), mode == "whole_fixture")
            self.assertEqual(bool(exempt_reason("held", True, mode)), mode != "none")
        self.assertIsNone(exempt_reason("held", False, "whole_fixture"))

    def test_strict_threshold_events_and_support_alternative(self):
        e = EpisodeContacts(load_rules())
        depths = [0, .002, .00201, .003, .002, .004]
        for i, d in enumerate(depths):
            e.add(i, "holding", [pair(d)])
        out = e.finish(True)
        self.assertEqual([x["steps"] for x in out["events"]], [2, 1])
        self.assertTrue(out["collided"])
        self.assertFalse(out["collided_exempt_held_support"])
        self.assertFalse(out["success_without_collision"])
        self.assertEqual(out["collision_steps"], 3)
        self.assertEqual(out["max_penetration_m"], .004)
        # Independent run-length reference from boolean transition boundaries.
        flags = np.array(depths) > .002
        edges = np.diff(np.r_[False, flags, False].astype(int))
        self.assertEqual([x["steps"] for x in out["events"]],
                         (np.where(edges == -1)[0] - np.where(edges == 1)[0]).tolist())

    def test_exempt_audit_pair_and_non_support(self):
        e = EpisodeContacts(load_rules())
        p = pair(.02, actor="gripper", obstacle="stove", target=True)
        p["exempt_reason"] = "whole_fixture"
        e.add(0, "free", [p])
        self.assertFalse(e.finish(False)["collided"])
        e = EpisodeContacts(load_rules())
        e.add(0, "holding", [pair(.003, obstacle="milk", support=False)])
        self.assertTrue(e.finish(False)["collided_exempt_held_support"])

    def test_distinct_pairs_and_gap(self):
        e = EpisodeContacts(load_rules())
        e.add(0, "holding", [pair(.003), pair(.004, obstacle="stove")])
        e.add(1, "holding", [])
        e.add(2, "holding", [pair(.005)])
        self.assertEqual(len(e.finish(False)["events"]), 3)


if __name__ == "__main__":
    unittest.main()
