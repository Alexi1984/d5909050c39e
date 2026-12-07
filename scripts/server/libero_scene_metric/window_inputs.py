"""Per-window inputs of the labels, computed with the training dataset's own functions, without decoding images.

Window w is (episode, t) with t = 0..L-2, in the order of the training LiberoHistoryDataset (checked against
WindowSceneIndex). For each window: the training history (8x10), the achieved motion of the next eight steps encoded
in the same coordinates (z1), the frame of the exported geometry (dataset row) and the raw future indices.
"""
import bootstrap
import json
from pathlib import Path

import numpy as np

from encoding import conversion, encode_motion
from l2_mapping import A2AScale, increments
from scripts.server.libero_data.window_scene import WindowSceneIndex
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model.action_flow.history import history_measured_delta, pad_start

HORIZON = 8


class Inputs:
    def __init__(self, dataset_dir, draws_seed=None):
        root = Path(dataset_dir)
        self.root = root
        self.ds = LiberoHistoryDataset(str(root), history_rotation_scale='command_range')
        self.index = WindowSceneIndex(root)
        if len(self.ds) != len(self.index):
            raise ValueError(f'{len(self.ds)} dataset windows, {len(self.index)} scene windows')
        self.scale = A2AScale(root / 'meta/libero_history_normalization_stats.npy')
        episodes = sorted(json.loads((root / 'meta/scene_index.json').read_text())['episodes'], key=lambda e: e['episode_index'])
        starts = np.cumsum([0] + [e['length'] for e in episodes])
        self.first = {e['episode_index']: int(s) for e, s in zip(episodes, starts)}
        self.tasks = {e['episode_index']: e['task_index'] for e in episodes}
        self.frames = int(starts[-1])
        self._cache = {}

    def __len__(self):
        return len(self.index)

    def frame(self, window):
        episode, t = self.index.locate(window)
        return self.first[episode['episode_index']] + t

    def history(self, window):
        """history_measured_delta of the dataset's __getitem__, without images."""
        ds = self.ds
        ep_local = int(np.searchsorted(ds._cum_n_starts, window, side='right') - 1)
        t = int(window - ds._cum_n_starts[ep_local])
        row = ds._eps_df.iloc[ep_local]
        length = int(row['length'])
        window_start = t - ds.n_obs_steps + 1
        start = max(0, t - ds.n_obs_steps)
        end = min(length, window_start + ds.horizon)
        table = ds._load_data_table(int(row['data/chunk_index']), int(row['data/file_index']))
        win = table.slice(int(ds._ep_data_row_offset[ep_local]) + start, end - start).to_pandas()
        current = t - start
        obs_start = max(0, t - ds.n_obs_steps + 1)
        states = pad_start(ds._raw_state_eef10(win.iloc[obs_start - start:current + 1]), ds.n_obs_steps)
        return history_measured_delta(states, ds._measured_delta_stats, ds._state_normalization_stats, ds._normalize_mode,
                                      history_rotation_scale=ds.history_rotation_scale, command_stats=ds._command_rotvec_stats)

    def sidecar(self, episode):
        key = episode['episode_index']
        if key not in self._cache:
            with np.load(self.root / episode['sidecar'], allow_pickle=False) as f:
                fingers = f['gripper_qpos']
                grip = np.asarray([conversion.libero_gripper_qpos_to_cmd(np.float32(v[0]) - np.float32(v[1])) for v in fingers])
                self._cache = {key: (f['eef_position'].copy(), f['eef_rotation'].copy(), grip)}   # keep one episode
        return self._cache[key]

    def future(self, window):
        """z1 (8x10 float32): motion of the next eight steps in the coordinates of the history; missing steps repeat the last pose."""
        episode, t = self.index.locate(window)
        position, rotation, grip = self.sidecar(episode)
        n = len(position)
        ids = np.minimum(np.arange(t + 1, t + 9), n - 1)
        delta = increments(np.concatenate((position[t:t + 1], position[ids])), np.concatenate((rotation[t:t + 1], rotation[ids])))
        return encode_motion(self.scale, delta, grip[ids])

    def batch(self, windows):
        histories, ends, frames = [], [], []
        for w in windows:
            histories.append(self.history(int(w)))
            ends.append(self.future(int(w)))
            frames.append(self.frame(int(w)))
        return np.stack(histories).astype(np.float32), np.stack(ends), np.array(frames)
