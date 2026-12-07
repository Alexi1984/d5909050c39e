"""Predict terminal controls on paired, rendered histories with the original source noise."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d
from openwam.deploy.server import build_server_from_config
from scripts.server.libero_eval.deploy_config import deploy_config


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('--model', nargs=3, action='append', required=True, metavar=('NAME','STEPS','WEIGHT'))
    parser.add_argument('--recorded-model', required=True)
    args = parser.parse_args()
    cases = json.loads((args.frames/'probe.json').read_text())
    outputs = {row['trial']: {} for row in cases}
    out = Path(os.environ['AG_RUN_DIR'])/'outputs'
    results = []
    for name, steps, filename in args.model:
        weight = Path(filename)
        cfg = deploy_config()
        cfg.inference.denoise_mode = 'sync'
        cfg.optimization.decode_video = False
        server = build_server_from_config(cfg, str(weight.parent), device='cuda:0', ckpt_name=weight.name)
        server._init_policy()
        engine, pre = server.engine, server._obs_preprocessor
        model = engine.architecture
        assert (model.num_sampling_steps, model.solver, model.history_source, model.use_ema) == (
            int(steps), 'euler', 'measured_delta', True)
        assert not pre.multiview
        source = model.source.sample_state
        hashes = []
        def track_start(target, history):
            state = source(target, history)
            hashes.append(hashlib.sha256(b''.join(v.detach().contiguous().cpu().numpy().tobytes() for v in state)).hexdigest())
            return state
        model.source.sample_state = track_start
        for row in cases:
            trial = row['trial']
            with np.load(args.frames/f'trial_{trial:02}.npz') as data:
                for variant in ('original', 'shifted', 'repeat'):
                    frames = data['shifted' if variant == 'shifted' else 'original']
                    history = [pre.preprocess(dict(images={'head_camera': Image.fromarray(image)},
                                                   prompt=row['prompt'], state=state))
                               for image, state in zip(frames, data['state'])]
                    torch.manual_seed(row['seed'])
                    block = engine.generate(dict(observation_history=history, action_history=[], prompt=row['prompt']))['actions']
                    controls = np.stack([native_eef10_to_libero7d(cmd) for cmd in block])
                    assert controls.shape == (8, 7) and hashes[-1] == row['start_hash']
                    if variant == 'repeat':
                        np.testing.assert_array_equal(controls, outputs[trial][name+'_original'])
                    else:
                        outputs[trial][name+'_'+variant] = controls
                a, b = (outputs[trial][name+'_'+s] for s in ('original','shifted'))
                diff = np.abs(a - b)
                result = dict(trial=trial, model=name, translation_mae=float(diff[:, :3].mean()),
                              rotation_mae=float(diff[:, 3:6].mean()), gripper_changes=int((diff[:, 6] > 0).sum()))
                if name == args.recorded_model:
                    result['recorded_max_abs'] = float(np.abs(a - data['recorded']).max())
                    np.testing.assert_allclose(a, data['recorded'], rtol=1e-5, atol=1e-5)
                results.append(result)
        model.source.sample_state = source
        print('CHECKED', name, len(cases), flush=True)
        del server, model, engine, source, track_start
    assert args.recorded_model in [m[0] for m in args.model]
    for trial, blocks in outputs.items():
        with (out/f'trial_{trial:02}.npz').open('xb') as stream:
            np.savez_compressed(stream, **blocks)
    with (out/'actions.json').open('x') as stream:
        json.dump(results, stream, allow_nan=False)


if __name__ == '__main__':
    main()
