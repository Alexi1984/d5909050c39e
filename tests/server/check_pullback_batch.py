"""Exercise a real active/straight pair through the joint RFMP training loss on CPU."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model import build_architecture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('training_config', type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    manifest = json.loads((args.labels / 'manifest.json').read_text())
    settings = manifest['settings']
    assert settings['metric_form'] == 'pullback' and settings['scene_dofs'] == 'arm'
    dataset = LiberoHistoryDataset(settings['dataset'], history_rotation_scale='command_range', noise_draws=manifest['draws'])
    batch, pairs = [], []
    # A partial diagnostic label set only covers the windows explicitly listed in its chunks.
    for path in sorted((args.labels / 'chunks').glob('*.npz')):
        with np.load(path) as chunk:
            for window, slots in zip(chunk['windows'], chunk['slot']):
                active = not batch
                eligible = np.flatnonzero((slots >= 0) == active)
                if not len(eligible):
                    continue
                draw = int(eligible[0])
                dataset.set_epoch(draw)
                sample = dataset[int(window)]
                points = chunk['points'][slots[draw]] if active else np.zeros((settings['knots'], 8, 7), np.float32)
                sample.update(path_points=torch.from_numpy(points), path_active=torch.tensor(active))
                batch.append(sample)
                pairs.append(dict(window=int(window), draw=draw, active=active))
                if len(batch) == 2:
                    break
        if len(batch) == 2:
            break
    assert len(batch) == 2
    cfg = OmegaConf.load(args.training_config)
    model = build_architecture('action_policy_a2a_dit', cfg.model.architecture).cpu().train()
    assert model.flow_geometry == 'so3' and model.num_sampling_steps == model.consistency_train_steps == 2
    assert model.consistency_weight > 0
    loss = model.compute_loss(**model.prepare_inputs(batch))['loss']
    loss.backward()
    norms = [p.grad.norm() for p in model.policy_net.parameters() if p.grad is not None]
    grad_norm = torch.linalg.vector_norm(torch.stack(norms))
    assert torch.isfinite(loss) and torch.isfinite(grad_norm) and grad_norm > 0
    record = dict(pairs=pairs, loss=loss.item(), gradient_norm=grad_norm.item(), consistency_steps=model.consistency_train_steps,
                  seed=42, initialization='random', optimizer_updates=0, training_config=str(args.training_config))
    with (Path(os.environ['AG_RUN_DIR']) / 'outputs/batch.json').open('x') as output:
        json.dump(record, output, indent=2)
    print(record, flush=True)


if __name__ == '__main__':
    main()
