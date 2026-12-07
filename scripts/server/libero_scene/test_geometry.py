"""Server-only analytic distance, transform, and reference-history checks."""
import importlib.util
from pathlib import Path
import sys
import types
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import OUT, write_json
from geometry import Distances, blocks, integrate


def main():
    # Convex mesh versus box exercises native CCD, including penetration.
    xml = '''<mujoco><option><flag nativeccd="enable"/></option><asset>
      <mesh name="cube" vertex="-.1 -.1 -.1 -.1 -.1 .1 -.1 .1 -.1 -.1 .1 .1 .1 -.1 -.1 .1 -.1 .1 .1 .1 -.1 .1 .1 .1"/>
      </asset><worldbody><geom name="box" type="box" size=".1 .1 .1"/>
      <body pos=".3 0 0"><freejoint/><geom name="moving" type="mesh" mesh="cube" mass="1"/></body>
      </worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    checked = []
    for position, expected in [(.3, .1), (.21, .01), (.199, -.001), (.15, -.05)]:
        data.qpos[0] = position
        mujoco.mj_forward(model, data)
        distance = mujoco.mj_geomDistance(model, data, 0, 1, 10., None)
        assert abs(distance - expected) < 2.e-7, (distance, expected)
        checked.append({"expected": expected, "actual": distance})
    # Direct geom transform must equal full forward kinematics, including rotation.
    data.qpos[:3] = [.4, .2, .1]
    quat = Rotation.from_euler("xyz", [.3, -.5, .2]).as_quat()
    data.qpos[3:] = np.r_[quat[3], quat[:3]]
    mujoco.mj_forward(model, data)
    reference = mujoco.mj_geomDistance(model, data, 0, 1, 10., None)
    pos, mat = data.geom_xpos[1].copy(), data.geom_xmat[1].copy()
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    data.geom_xpos[1], data.geom_xmat[1] = pos, mat
    transformed = mujoco.mj_geomDistance(model, data, 0, 1, 10., None)
    assert abs(reference - transformed) < 1.e-12

    # A held non-target stays frozen for the gripper-only channel, while the
    # union channel carries it and removes it from the obstacle set.
    scene = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="eef"><site name="grip"/><geom name="g0" type="sphere" size=".01"/>
      <geom name="g1" type="sphere" size=".01" pos="0 .04 0"/>
      <geom name="g2" type="sphere" size=".01" pos="0 -.04 0"/></body>
      <geom name="held" type="sphere" size=".02" pos=".04 0 0"/>
      <geom name="wall" type="sphere" size=".01" pos=".20 0 0"/>
      </worldbody></mujoco>''')
    scene_data = mujoco.MjData(scene)
    mujoco.mj_forward(scene, scene_data)
    ns = types.SimpleNamespace
    model_wrapper = ns(_model=scene,
        geom_name2id=lambda n: mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, n),
        body_name2id=lambda n: mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, n))
    data_wrapper = ns(_data=scene_data, site_xpos=scene_data.site_xpos, body_xmat=scene_data.xmat)
    robot = ns(eef_site_id=0, robot_model=ns(eef_name="eef"), gripper=ns(contact_geoms=["g0", "g1", "g2"]))
    fake_env = ns(sim=ns(model=model_wrapper, data=data_wrapper), robots=[robot], obj_of_interest=[],
        objects_dict={"held": ns(contact_geoms=["held"])}, fixtures_dict={"wall": ns(contact_geoms=["wall"])},
        _check_grasp=lambda *_: True)
    distances = Distances(fake_env)
    distances.context()
    distances.place(np.array([.02, 0, 0]), np.eye(3))
    channels = distances.query()
    brute_channels = distances.query(brute=True)
    np.testing.assert_allclose(channels, [-.01, .11], atol=1e-12)
    np.testing.assert_allclose(brute_channels, channels, atol=1e-12)
    distances.restore()

    # Import actual pure OpenWAM helpers without executing model registries.
    root = Path(__file__).resolve().parents[3] / "third_party/OpenWAM/openwam"
    for suffix in ("", ".dataloader", ".dataloader.transforms"):
        name = "openwam" + suffix
        module = types.ModuleType(name)
        module.__path__ = [str(root.joinpath(*suffix.strip(".").split("."))) if suffix else str(root)]
        sys.modules[name] = module
    spec = importlib.util.spec_from_file_location("reference_history", root / "model/action_flow/history.py")
    reference_history = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_history)
    rng = np.random.default_rng(17)
    positions = rng.normal(0, .02, (20, 3)).cumsum(0)
    rotations = Rotation.from_rotvec(rng.normal(0, .1, (20, 3))).as_matrix()
    actions = rng.uniform(-1, 1, (20, 7))
    class Controller:
        @staticmethod
        def scale_action(value):
            return np.clip(value, -1, 1) * np.array([.05] * 3 + [.5] * 3)
    errors = []
    for t in (0, 1, 4, 7, 12, 18):
        past, future = blocks(positions, rotations, actions, t, Controller())
        ids = np.maximum(np.arange(t - 7, t + 1), 0)
        states = np.c_[positions[ids], rotations[ids, :, :2].transpose(0, 2, 1).reshape(-1, 6), np.zeros(8)]
        expected = reference_history.measured_delta_from_eef10(states) * np.array([.05] * 3 + [.5] * 3)
        error = float(np.max(np.abs(past - expected)))
        assert error < 1.e-6, error
        errors.append(error)
        pp, rr = integrate(future, positions[t], rotations[t])
        np.testing.assert_allclose(pp[-1], positions[t] + future[:, :3].sum(0), atol=1.e-14)
        r = rotations[t]
        for increment in future[:, 3:]:
            r = Rotation.from_rotvec(increment).as_matrix() @ r
        np.testing.assert_allclose(rr[-1], r, atol=1.e-14)
    write_json(OUT / "geometry_tests.json", {"mujoco": mujoco.__version__, "analytic_mesh_distances": checked,
                                            "transform_error": abs(reference - transformed),
                                            "actual_openwam_measured_delta_max_error": max(errors),
                                            "held_non_target_channels_m": channels})
    print("GEOMETRY_TESTS_OK", flush=True)


if __name__ == "__main__":
    main()
