"""Read-only LIBERO loading; all produced artifacts are exclusive new files."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ROOT = Path(os.environ["AG_DATA"]) / "libero-official-hdf5"
OUT = Path(os.environ["AG_RUN_DIR"]) / "outputs"


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=serial, allow_nan=False)
        handle.write("\n")


def save_npz(path, **arrays):
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def demos(data):
    return sorted(data, key=lambda name: int(name.split("_")[-1]))


def summary(values):
    values = np.asarray(values, dtype=float)
    assert values.size and np.isfinite(values).all()
    levels = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    return {"count": values.size, "mean": float(values.mean()),
            "quantiles": {str(p): float(q) for p, q in zip(levels, np.quantile(values, levels))}}


def rebase_xml(xml):
    """Only asset paths change. Reject paths outside this project's two roots."""
    import robosuite
    roots = {"robosuite": Path(robosuite.__file__).parent,
             "libero": Path(os.environ["LIBERO_PATH"]) / "libero" / "libero"}
    # Official recordings predate the chiliocosm -> libero package rename.
    roots["chiliocosm"] = roots["libero"]
    tree = ET.fromstring(xml)
    changes = []
    for node in tree.iter():
        old = node.get("file")
        if old is None:
            continue
        parts = Path(old).parts
        key = next((name for name in roots if name in parts), None)
        if key not in parts:
            raise ValueError(f"Unrecognized asset path: {old}")
        index = max(i for i, part in enumerate(parts) if part == key)
        new = roots[key].joinpath(*parts[index + 1:]).resolve()
        if not new.is_relative_to(roots[key].resolve()) or not new.is_file():
            raise ValueError(f"Asset not in configured asset roots: {new}")
        node.set("file", str(new))
        changes.append({"old": old, "new": str(new)})
    return ET.tostring(tree, encoding="unicode"), changes


def make_env(data, suite, filename):
    from libero.libero.envs import TASK_MAPPING
    from libero.libero.envs.bddl_utils import get_problem_info
    bddl = Path(os.environ["LIBERO_PATH"]) / "libero/libero/bddl_files" / suite / filename.replace("_demo.hdf5", ".bddl")
    assert bddl.is_file(), bddl
    original = json.loads(data.attrs["env_args"])
    kwargs = dict(original["env_kwargs"])
    kwargs.update(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=False,
                  use_camera_obs=False, camera_depths=False, camera_segmentations=None,
                  render_gpu_device_id=-1, ignore_done=True, hard_reset=False)
    env = TASK_MAPPING[get_problem_info(str(bddl))["problem_name"]](**kwargs)
    return env


def load_demo(env, demo):
    xml, changes = rebase_xml(demo.attrs["model_file"])
    env.reset_from_xml_string(xml)
    env.sim.reset()
    env.sim.set_state_from_flattened(demo["states"][0])
    env.sim.forward()
    return changes


def eef_pose(env):
    site = env.robots[0].eef_site_id
    # Match robosuite's eef_pos/eef_quat observables: grip-site position,
    # robot eef-body orientation. The grip site has a fixed 90-degree offset.
    body = env.sim.model.body_name2id(env.robots[0].robot_model.eef_name)
    return env.sim.data.site_xpos[site].copy(), env.sim.data.body_xmat[body].reshape(3, 3).copy()


def object_poses(env):
    ids = [env.obj_body_id[name] for name in sorted(env.obj_body_id)]
    data = env.sim.data
    return np.c_[data.body_xpos[ids], data.body_xquat[ids]]


def attrs(group):
    result = {}
    for key, value in group.attrs.items():
        if key == "model_file":
            raw = value.encode() if isinstance(value, str) else value
            result[key] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        else:
            result[key] = value
    return result
