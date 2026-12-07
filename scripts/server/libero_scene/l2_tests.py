"""Server-only L2 causality, affine, normalization, and signed-distance tests."""
import importlib.util
from pathlib import Path
import sys
import types

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import OUT, write_json
from geometry import integrate
from l2_calibrate import DEFAULT_STATS
from l2_distance import ThresholdDistances
from l2_native import build_native
from l2_mapping import (A2AScale, NAMES, SCALE, fit_models, history, increments,
                        integrate_batch, predict, response_design)


def main():
    build_native()
    rng = np.random.default_rng(47)
    a2a = A2AScale(DEFAULT_STATS)
    # Known scalar response recovers its gains and offsets without state leakage.
    episodes = []
    for _ in range(3):
        u = rng.normal(size=(100, 6)) * SCALE
        y = u[:-1] * np.array([.23] * 3 + [.31] * 3)
        episodes.append({"u": u, "delta": y})
    models = fit_models(episodes)
    np.testing.assert_allclose(models["M1_gain_position_rotation"], [.23, .31], atol=1e-12)
    np.testing.assert_allclose(np.asarray(models["M2_gain_bias"])[:, 1], 0, atol=1e-12)
    u, v = (rng.normal(size=(5, 8, 6)) * SCALE for _ in range(2))
    prev = rng.normal(size=(5, 6)) * SCALE
    for name in NAMES:
        f = lambda x: predict(name, x, prev, models, a2a)
        np.testing.assert_allclose(f(.37 * u + .63 * v), .37 * f(u) + .63 * f(v), atol=1e-13)
        # Each output k cannot depend on later commands.
        for k in range(7):
            changed = u.copy()
            changed[:, k + 1:] += 123
            np.testing.assert_allclose(f(changed)[:, :k + 1], f(u)[:, :k + 1], atol=1e-13)
    np.testing.assert_allclose(predict("M3", u, prev, models, a2a),
                               u * np.array([.23] * 3 + [.31] * 3), atol=1e-12)
    # Synthetic full-rank response design tests all 56 causal coefficients.
    ux = rng.normal(size=(150, 8, 3))
    px = rng.normal(size=(150, 3))
    x = response_design(ux, px).reshape(-1, 56)
    coef = rng.normal(size=(56, 3))
    estimate = np.linalg.lstsq(x, x @ coef, rcond=None)[0]
    np.testing.assert_allclose(estimate, coef, atol=1e-12)
    p0 = rng.normal(size=(5, 3))
    r0 = Rotation.random(5, random_state=rng).as_matrix()
    p, r = integrate_batch(u, p0, r0)
    for i in range(5):
        pr, rr = integrate(u[i], p0[i], r0[i])
        np.testing.assert_allclose(p[i], pr, atol=1e-13)
        np.testing.assert_allclose(r[i], rr, atol=1e-13)
    # Import the actual pure OpenWAM encoder, bypassing eager registries only.
    root = Path(__file__).resolve().parents[3] / "third_party/OpenWAM/openwam"
    for suffix in ("", ".dataloader", ".dataloader.transforms", ".dataloader.utils"):
        module = types.ModuleType("openwam" + suffix)
        module.__path__ = [str(root.joinpath(*suffix.strip(".").split("."))) if suffix else str(root)]
        sys.modules[module.__name__] = module
    spec = importlib.util.spec_from_file_location("reference_history_l2", root / "model/action_flow/history.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    pp = rng.normal(0, .002, (20, 3)).cumsum(0)
    rr = Rotation.from_rotvec(rng.normal(0, .01, (20, 3))).as_matrix()
    delta = increments(pp, rr)
    stats = reference.materialize_history_stats(a2a.raw, "min-max", history_rotation_scale="command_range")
    largest = 0.
    for t in (0, 1, 4, 7, 13, 18):
        ids = np.maximum(np.arange(t - 7, t + 1), 0)
        states = np.c_[pp[ids], rr[ids, :, :2].transpose(0, 2, 1).reshape(-1, 6), np.zeros(8)]
        encoded = reference.history_measured_delta(states, stats["measured_delta"], stats["eef_state"], "min-max",
            history_rotation_scale="command_range", command_stats=stats["command_rotvec"])
        from openwam.dataloader.transforms.rotation import _rotation_6d_to_matrix, _matrix_to_axis_angle
        h = _matrix_to_axis_angle(_rotation_6d_to_matrix(encoded[:, 3:9].astype(float)))
        z = np.c_[encoded[:, :3], 2 * (h - a2a.act_low[3:]) / a2a.act_span[3:] - 1]
        decoded = a2a.decode_normalized(z)
        center, _ = a2a.history_center(history(delta, t))
        largest = max(largest, float(np.max(np.abs(decoded - center))))
        np.testing.assert_allclose(decoded, center, atol=1e-6, rtol=0)
    noisy, perturb, angle = a2a.noisy_history(history(delta, 13), "unit/test/demo_0/13")
    np.testing.assert_array_equal(noisy, a2a.noisy_history(history(delta, 13), "unit/test/demo_0/13")[0])
    np.testing.assert_allclose(noisy - a2a.history_center(history(delta, 13))[0], perturb, atol=1e-15)
    # A held non-target remains frozen in direct and is removed in union.
    xml = '''<mujoco><worldbody><body name="eef"><site name="grip"/>
      <geom name="g0" type="sphere" size=".01"/><geom name="g1" type="sphere" size=".01" pos="0 .04 0"/>
      <geom name="g2" type="sphere" size=".01" pos="0 -.04 0"/></body>
      <geom name="held" type="sphere" size=".02" pos=".04 0 0"/>
      <geom name="target_fixture" type="box" size=".015 .02 .03" pos=".12 0 0"/>
      <geom name="wall" type="sphere" size=".01" pos=".20 0 0"/></worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ns = types.SimpleNamespace
    wrapper = ns(_model=model, geom_name2id=lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n),
                 body_name2id=lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n))
    env = ns(sim=ns(model=wrapper, data=ns(_data=data, site_xpos=data.site_xpos, body_xmat=data.xmat)),
        robots=[ns(eef_site_id=0, robot_model=ns(eef_name="eef"), gripper=ns(contact_geoms=["g0", "g1", "g2"]))],
        obj_of_interest=["target_fixture"], objects_dict={"held": ns(contact_geoms=["held"])},
        fixtures_dict={"target_fixture": ns(contact_geoms=["target_fixture"]), "wall": ns(contact_geoms=["wall"])},
        _check_grasp=lambda *_: True)
    distance = ThresholdDistances(env)
    distance.context()
    checked = 0
    for _ in range(25):
        poses = rng.uniform([-.1, -.12, -.1], [.3, .12, .1], (11, 3))
        rots = Rotation.random(11, random_state=rng).as_matrix()
        values = distance.classify(poses, rots)
        checked += distance.verify(poses, rots, values)
    write_json(OUT / "l2_tests.json", {"affine_and_causal_maps": list(NAMES), "M3_design_rank": int(np.linalg.matrix_rank(x)),
        "reference_history_max_abs_error": largest, "threshold_reference_pose_checks": checked,
        "M4": a2a.metadata(), "noise_test_max_network_rotvec_norm": angle})
    print("L2_TESTS_OK", checked, largest, flush=True)


if __name__ == "__main__":
    main()
