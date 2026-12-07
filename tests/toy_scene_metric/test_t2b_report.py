import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from f7vt25v5.toy_scene_metric.evaluation import aggregate
from f7vt25v5.toy_scene_metric.geometry import Scene
from f7vt25v5.toy_scene_metric.run import write_json
from f7vt25v5.toy_scene_metric.t2b_report import ARMS, report


class FormalReportTests(unittest.TestCase):
    def fixture(self, root):
        data, selection = root / "data", root / "selection"
        data.mkdir(); selection.mkdir()
        groups = ["validation", "test"] + [f"shifted_{split}_{level}r"
            for split in ("validation", "test") for level in ("0.0", "0.5", "1.0", "2.0")]
        write_json(data / "layouts.json", dict(partitions={group: [
            Scene([.1, .5], [.9, .5], [[.5, .7, .05]], layout_id=f"{group}:{i}").to_dict()
            for i in range(2)] for group in groups}))
        write_json(selection / "selection.json", dict(selection={arm: dict(selected=dict(setting=None)) for arm in ARMS}))
        directories = []
        for generator in ("euler", "flow-map"):
            for arm in ARMS:
                for seed in range(3):
                    run = root / f"{generator}-{arm}-{seed}"
                    run.mkdir(); (run / "COMMIT").write_text("synthetic-test-commit\n")
                    directory = run / "outputs"; directory.mkdir()
                    write_json(directory / "runtime.json", dict(mode="train", generator=generator, arm=arm,
                        seed=seed, setting=None, run_id=run.name, snapshot="synthetic-test", data_dir=str(data)))
                    write_json(directory / "config.json", dict(training=dict(steps=200000), evaluation=dict(seed=7320)))
                    write_json(directory / "completion.json", {})
                    episodes, rows = [], []
                    for steps in (1, 2, 5, 10):
                        probes = [.25, .5, .75] if generator == "euler" else [(i+.5)/steps for i in range(steps)]
                        for group in groups:
                            records = []
                            for i in range(2):
                                collision = arm == "straight" and i == 0
                                record = dict(layout_id=f"{group}:{i}", group=group, generator=generator,
                                    arm=arm, seed=seed, sampling_steps=steps, collision=collision, reached=not collision,
                                    min_clearance=-.01 if collision else .1, steps_to_goal=None if collision else 20,
                                    executed_steps=20, block_count=2, endpoint_collision_count=1,
                                    executed_prefix_collision_count=int(collision),
                                    intermediate_collision_count={str(s): 0 for s in probes},
                                    endpoint_collision_intermediate_safe_count={str(s): 1 for s in probes})
                                records.append(record); episodes.append(record)
                            rows.append(dict(group=group, sampling_steps=steps, **aggregate(records, probes)))
                        for split in ("validation", "test"):
                            pooled = [e for e in episodes if e["sampling_steps"] == steps and e["group"].startswith(f"shifted_{split}_")]
                            rows.append(dict(group=f"shifted_{split}_pooled", sampling_steps=steps, **aggregate(pooled, probes)))
                    write_json(directory / "metrics.json", dict(rows=rows, noise_seed=7320+seed, test_policy_evaluated=True))
                    with (directory / "episodes.jsonl").open("x") as handle:
                        for episode in episodes:
                            handle.write(json.dumps(episode)+"\n")
                    directories.append(directory)
        return directories, selection

    def test_full_grid_recount_gate_and_joint_block_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directories, selection = self.fixture(root)
            output = root / "report"; output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                report(directories, selection, output)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(result["formal_runs"]), 36)
            self.assertTrue(all(gate["passed"] for gate in result["gates"].values()))
            self.assertTrue(all(row["endpoint_collision_intermediate_safe"]["mean"] == .5
                                for row in result["block_comparison"]))
            self.assertTrue((output / "block_comparison.csv").read_text().startswith("generator,arm,group"))

    def test_missing_cell_and_wrong_layout_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directories, selection = self.fixture(root)
            output = root / "report"; output.mkdir()
            with self.assertRaisesRegex(ValueError, "Formal cell mismatch"):
                report(directories[:-1], selection, output)
            file = directories[0] / "episodes.jsonl"
            records = [json.loads(line) for line in file.read_text().splitlines()]
            records[0]["layout_id"] = "unknown-layout"
            file.write_text("".join(json.dumps(record)+"\n" for record in records))
            with self.assertRaisesRegex(ValueError, "saved layouts"):
                report(directories, selection, output)


if __name__ == "__main__":
    unittest.main()
