"""L3 global window index adapter, retaining restored-state provenance.

Uses WindowSceneIndex for split/index semantics, and its sidecar's RESTORED
poses rather than silently treating the final un-restorable recorded obs as a
sim state. Missing future poses repeat the final pose (zero increments) and
remain explicitly invalid. Callers can require all eight restored successors.
This adapter does not choose how a training loss should handle padded rows.
"""
from pathlib import Path
import numpy as np
from scripts.server.libero_data.window_scene import WindowSceneIndex
from l2_mapping import history,increments
from encoding import encode_motion,conversion
from openwam.model.action_flow.history import materialize_history_stats,normalize_eef10


def load_restored_window(index,window_index,scale,*,require_full_future=False):
    payload=index.load(window_index)
    t=payload['current_frame']
    with np.load(index.root/payload['sidecar'],allow_pickle=False) as f:
        pos,rot=f['eef_position'],f['eef_rotation'];n=len(pos)
        future_requested=t+np.arange(1,9);valid=future_requested<n
        if require_full_future and not valid.all():
            raise ValueError('Window lacks eight restored future states; do not label padded poses as measurements')
        future_ids=np.minimum(future_requested,n-1)
        past_ids=np.maximum(np.arange(t-7,t+1),0)
        past=history(increments(pos,rot),t)
        future=increments(np.concatenate((pos[t:t+1],pos[future_ids])),np.concatenate((rot[t:t+1],rot[future_ids])))
        # Use production gripper conversion, not an independent normalization.
        fingers=f['gripper_qpos']
        grip=np.asarray([conversion.libero_gripper_qpos_to_cmd(np.float32(v[0])-np.float32(v[1])) for v in fingers])
        h=encode_motion(scale,past,grip[past_ids]);h[0]=h[1]
        z1=encode_motion(scale,future,grip[future_ids])
        command_ids=np.minimum(np.arange(t,t+8),len(f['action'])-1)
        stats=materialize_history_stats(scale.raw,'min-max',history_rotation_scale='command_range')
        target=normalize_eef10(f['action'][command_ids],stats['eef'],'min-max')
    return dict(context=payload,history=h,z1=z1,target=target,physical_history=past,physical_future=future,
        future_valid=valid,p0=pos[t],r0=rot[t],normalization_sha256=scale.sha256,
        padding='repeat final restored pose; zero unavailable increments; future_valid=False',
        source='L3 restored sidecar, no M3 and no recorded-only terminal pose')
