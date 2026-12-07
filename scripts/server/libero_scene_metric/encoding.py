"""L2 history normalization plus production OpenWAM rotation/gripper encoding."""
import numpy as np
import importlib.util
from pathlib import Path
from openwam.model.action_flow.history import materialize_history_stats,normalize_eef10
from openwam.dataloader.transforms.rotation import convert_rotation,RotationType

_spec=importlib.util.spec_from_file_location('l5_gripper_conversion',Path(__file__).resolve().parents[3]/'third_party/OpenWAM/benchmarks/utils/action_conversion.py')
conversion=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(conversion)


def encode_motion(scale,delta,gripper_open_scale):
    stats=materialize_history_stats(scale.raw,'min-max',history_rotation_scale='command_range')
    _,z=scale.history_center(delta)  # Actual L2 implementation, including clipping.
    command=stats['command_rotvec']
    w=command['min']+.5*(z[...,3:]+1)*(command['max']-command['min'])
    r=convert_rotation(w,RotationType.AXIS_ANGLE,RotationType.ROTATION_6D)
    gripper=normalize_eef10(np.c_[np.zeros((len(z),9)),gripper_open_scale],stats['eef_state'],'min-max')[:,9]
    return np.c_[z[:,:3],r,gripper].astype(np.float32)
