import csv
import json
from pathlib import Path
import tempfile
import unittest

from f7vt25v5.toy_scene_metric.t2b_curves import export_training_curves, logged_losses


class TrainingCurveTests(unittest.TestCase):
    def test_reused_t2a_and_flow_components_keep_actual_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = []
            for generator in ("euler", "flow-map"):
                source = root / generator
                source.mkdir()
                records = []
                for step in (1, 100000, 200000):
                    if generator == "euler":
                        row = dict(step=step, normalized_train_mse=.25, normalized_val_mse=.5)
                    else:
                        row = dict(step=step, train_objective=2., validation_objective=3.,
                            train_anchor=.25, validation_anchor=.5, train_consistency=.75,
                            validation_consistency=1., train_penalty=.1, validation_penalty=.15)
                    records.append(row)
                (source / "training.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records))
                (source / "training_summary.json").write_text(json.dumps(dict(selected_step=100000)))
                entries.append(dict(generator=generator, arm="straight", seed=0, checkpoint=str(source / "model.pt")))
            output = root / "report"; output.mkdir()
            manifest = export_training_curves(entries, output)
            self.assertEqual([entry["selected_step"] for entry in manifest], [100000, 100000])
            with (output / "training_curves/losses.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual(float(rows[0]["train_objective"]), .25)
            self.assertEqual(float(rows[0]["train_consistency"]), 0.)
            self.assertEqual(float(rows[-1]["validation_penalty"]), .15)
            self.assertEqual(float(rows[-1]["train_objective"]), 2.)
            for entry in manifest:
                self.assertTrue((output / "training_curves" / entry["curve"]).read_text().endswith("</g></svg>"))

    def test_short_training_log_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "training.jsonl").write_text(json.dumps(dict(step=1000, normalized_train_mse=1., normalized_val_mse=1.))+"\n")
            (source / "training_summary.json").write_text(json.dumps(dict(selected_step=1000)))
            with self.assertRaisesRegex(ValueError, "Incomplete or unordered"):
                logged_losses(source)


if __name__ == "__main__":
    unittest.main()
