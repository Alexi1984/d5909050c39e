"""Independent analytic depth oracle and real legacy-vs-current client replay."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from scripts.server.libero_eval.contacts import ContactReader


class SimulatorTests(unittest.TestCase):
    def test_analytic_plane_sphere_depth(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom name="table_collision" type="plane" size="1 1 .1"/>
        <body name="hand" pos="0 0 .097"><freejoint/>
        <geom name="gripper0_hand_collision" type="sphere" size=".1"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        class Model:
            def __getattr__(self, key):
                return getattr(model, key)
            def geom_id2name(self, i):
                return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
            def geom_name2id(self, n):
                return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        env = SimpleNamespace(sim=SimpleNamespace(model=Model(), data=data),
            robots=[SimpleNamespace(gripper=SimpleNamespace(contact_geoms=["gripper0_hand_collision"]))],
            objects_dict={}, fixtures_dict={}, obj_body_id={},
            parsed_problem=dict(obj_of_interest=[], fixtures={}, regions={}))
        before = data.qpos.tobytes(), data.qvel.tobytes(), int(model.opt.disableflags)
        reader = ContactReader(env, "synthetic")
        held, pairs = reader.sample()
        self.assertEqual(held, [])
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0]["depth_m"], .1 - .097, places=14)
        self.assertEqual(pairs[0]["obstacle"], "table")
        self.assertEqual(before, (data.qpos.tobytes(), data.qvel.tobytes(), int(model.opt.disableflags)))

    def test_real_client_disabled_is_bitwise_legacy(self):
        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv
        current_root = Path(__file__).resolve().parents[2] / "third_party/OpenWAM"
        if "OPENWAM_SIM_REFERENCE" not in os.environ:
            self.skipTest("Set OPENWAM_SIM_REFERENCE for the reference comparison")
        original_root = Path(os.environ["OPENWAM_SIM_REFERENCE"])
        traces, outcomes = [], []
        class Policy:
            def __init__(self, **kwargs):
                self.t = 0
            def reset(self):
                self.t = 0
            def close(self):
                pass
            def act(self, obs, prompt):
                self.t += 1
                return np.array([.02 * np.sin(self.t), 0., -.02, 0., 0., 0., 1.])
        for number, (root, enabled) in enumerate(((original_root, False), (current_root, False), (current_root, True))):
            spec = importlib.util.spec_from_file_location(f"l4_client_{number}", root / "benchmarks/libero/single_eval.py")
            client = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(client)
            trace = []
            def make(task, cfg):
                env = ControlEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                    use_camera_obs=False, has_offscreen_renderer=False)
                original_step = env.step
                def step(action):
                    values = original_step(action)
                    h = hashlib.sha256(np.asarray(action).tobytes())
                    h.update(env.sim.get_state().flatten().tobytes())
                    for key, value in sorted(values[0].items()):
                        if isinstance(value, np.ndarray):
                            h.update(key.encode())
                            h.update(value.tobytes())
                    trace.append(h.hexdigest())
                    return values
                env.step = step
                return env
            directory = Path(os.environ["AG_RUN_DIR"]) / "outputs" / f"client_{number}"
            cfg = dict(action_mode="eef", suite="libero_spatial", task_id=0, num_trials=1,
                       seed=42, max_steps=20, settle_steps=10, result_dir=str(directory))
            if enabled:
                cfg["contact_rules"] = str(Path(__file__).resolve().parents[2] / "scripts/server/libero_eval/rules.json")
            with patch.object(client, "_write_libero_config", lambda: None), patch.object(client, "_make_env_with_randomization_retries", make), patch.object(client, "OpenWAMLiberoPolicy", Policy), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(client.run_eval(cfg), 0)
            result = json.loads((directory / "results.json").read_text())
            if enabled:
                contacts = result["trials"][0].pop("contacts")
                self.assertEqual(contacts["sampled_steps"], 30)
            traces.append(trace)
            outcomes.append(result)
        self.assertEqual(len(traces[0]), 30)
        self.assertEqual(traces[0], traces[1])
        self.assertEqual(traces[0], traces[2])
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0], outcomes[2])
        with (Path(os.environ["AG_RUN_DIR"]) / "outputs/bitwise_evidence.json").open("x") as f:
            json.dump(dict(reference_supplied=True, step_sha256=traces,
                           compared="actions, simulator state, all ndarray observations, result schema"), f, indent=2)
