import json
from pathlib import Path
import unittest

from f7vt25v5.toy_scene_metric.t2b_queue import validate_jobs


class QueueBudgetTests(unittest.TestCase):
    def test_committed_job_manifests_fit_their_budgets(self):
        files = list(Path("configs/toy_scene_metric").glob("t2b_jobs_*.json"))
        self.assertTrue(files)
        for file in files:
            with self.subTest(manifest=file.name):
                validate_jobs(json.loads(file.read_text()))

    def settings(self):
        return dict(worker_cap=4, thread_cap=16, time_limit_seconds=4200, jobs=[
            dict(name="cache", workers=3, threads=7, estimated_seconds=1000,
                 args=["paths", "--workers", "3", "--threads", "2"]),
            dict(name="model", workers=1, threads=4, estimated_seconds=1000,
                 args=["train", "--train-path", {"outputs_of": "cache"}])])

    def test_dependency_and_actual_resources(self):
        validate_jobs(self.settings())
        for field, bad in (("workers", 2), ("threads", 6)):
            settings = self.settings()
            settings["jobs"][0][field] = bad
            with self.assertRaisesRegex(ValueError, "undercount"):
                validate_jobs(settings)

    def test_independent_formal_jobs_have_a_conservative_parallel_bound(self):
        settings = dict(worker_cap=4, thread_cap=16, time_limit_seconds=4200, jobs=[
            dict(name=f"formal-{i}", workers=1, threads=4, estimated_seconds=1200, args=["train"])
            for i in range(8)])
        budget = validate_jobs(settings)
        self.assertEqual(budget["guaranteed_parallel_jobs"], 4)
        self.assertEqual(budget["estimated_seconds"], 2*1200 + 60 + 8*10)
        settings["thread_cap"] = 4
        with self.assertRaisesRegex(ValueError, "time limit"):
            validate_jobs(settings)

    def test_unknown_cycle_and_time_limits(self):
        settings = self.settings()
        settings["jobs"][0]["depends_on"] = ["unknown"]
        with self.assertRaisesRegex(ValueError, "Unknown"):
            validate_jobs(settings)
        settings["jobs"][0]["depends_on"] = ["model"]
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            validate_jobs(settings)
        settings = self.settings()
        settings["jobs"][0]["estimated_seconds"] = 4201
        with self.assertRaisesRegex(ValueError, "time limit"):
            validate_jobs(settings)
        settings = self.settings()
        for job in settings["jobs"]:
            job["estimated_seconds"] = 2200
        with self.assertRaisesRegex(ValueError, "time limit"):
            validate_jobs(settings)


if __name__ == "__main__":
    unittest.main()
