import bootstrap
import json
import os
from pathlib import Path
import sys
import unittest
import torch

torch.set_num_threads(int(os.environ.get('AG_TEST_THREADS','1')))
suite=unittest.defaultTestLoader.discover(str(bootstrap.CODE/'tests/libero_scene_metric'),pattern=sys.argv[1] if len(sys.argv)>1 else 'test_core.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
with (Path(os.environ['AG_RUN_DIR'])/'outputs/tests.json').open('x') as f:
    json.dump(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful()),f)
raise SystemExit(0 if result.wasSuccessful() else 1)
