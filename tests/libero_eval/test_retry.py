import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest


class RetryTests(unittest.TestCase):
    def test_disabled_layout_and_enabled_nonoverwriting_attempts(self):
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location("l4_native_runner", root / "third_party/OpenWAM/benchmarks/libero/run_all_suites.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(libero_python="python", policy_config="config.yml", host="localhost", seed=None, contact_rules=None)
        job = SimpleNamespace(suite="libero_spatial", task_id=0)
        trial = SimpleNamespace(trial_start=0, num_trials=20)
        output = Path(os.environ["AG_RUN_DIR"]) / "outputs/retry_fixture"
        output.mkdir()
        command = module._native_client_command(args, job, trial, 8848, output)
        self.assertEqual(command[-1], str(output / "attempt_01"))
        self.assertNotIn("--contact-rules", command)
        args.contact_rules = "rules.json"
        command = module._native_client_command(args, job, trial, 8848, output)
        first = Path(command[command.index("--result-dir") + 1])
        self.assertFalse(first.exists())  # command construction does not write
        first.mkdir()
        marker = first / "contacts_trial_0.jsonl"
        marker.write_text("preserve me\n")
        command = module._native_client_command(args, job, trial, 8848, output)
        self.assertNotEqual(command[command.index("--result-dir") + 1], str(first))
        self.assertEqual(marker.read_text(), "preserve me\n")
