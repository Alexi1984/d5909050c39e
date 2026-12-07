import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from f7vt25v5.toy_scene_metric.data import build_pairs
from f7vt25v5.toy_scene_metric.geometry import Scene
from f7vt25v5.toy_scene_metric.paths import LinearPath
from f7vt25v5.toy_scene_metric.t2b_training import train, load_model


class TrainingIntegrationTests(unittest.TestCase):
    def test_both_generators_checkpoint_roundtrip(self):
        config = json.loads(Path("configs/toy_scene_metric/t2b_b3.json").read_text())
        config["model"] = dict(hidden_dim=8, depth=1)
        config["training"].update(steps=2, batch_size=2, validation_pairs=4, log_every=1)
        scene = Scene([.1, .5], [.17, .5], [[.2, .57, .025]], layout_id="toy")
        pairs = build_pairs([scene], [np.array([[.1, .5], [.135, .5], [.17, .5]])], 8, 3)
        path = LinearPath(pairs.a0, pairs.a1)
        for generator in ("euler", "flow-map"):
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                model, report = train(copy.deepcopy(config), {k: pairs for k in ("train", "validation")},
                    {k: path for k in ("train", "validation")}, {k: [scene] for k in ("train", "validation")},
                    generator, .1, out)
                restored, checkpoint = load_model(out / "model.pt")
                self.assertEqual(checkpoint["generator"], generator)
                self.assertIn(report["selected_step"], (1, 2))
                for key in model.state_dict():
                    torch.testing.assert_close(model.state_dict()[key], restored.state_dict()[key], atol=0, rtol=0)
                rows = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(np.isfinite(row["validation_objective"]) for row in rows))


if __name__ == "__main__":
    unittest.main()
