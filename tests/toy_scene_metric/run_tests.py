"""Standard-library test runner: no package installation and no GPU access."""

import json
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch


def main():
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT"):
        raise RuntimeError("Run tests through the snapshot's launch_run.sh")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Tests must be launched with GPU argument none")
    torch.set_num_threads(2)
    start = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(tests=result.testsRun,
                  passed=result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
                  failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                  seconds=time.monotonic() - start,
                  failure_details=[dict(test=str(test), traceback=detail) for test, detail in result.failures + result.errors],
                  device="cpu", torch=torch.__version__, numpy=np.__version__,
                  cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"])
    destination = Path(os.environ["AG_RUN_DIR"]) / "outputs" / "tests.json"
    with destination.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report), flush=True)
    return 0 if result.wasSuccessful() and result.testsRun > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
