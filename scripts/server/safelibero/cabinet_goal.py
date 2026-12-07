"""Recover the fixed cabinet-top goal region for each official initial state."""
import json
import os
from pathlib import Path

import numpy as np
from libero.libero import benchmark
from protocol import DUMMY, WAIT, make_env


def main():
    suite = benchmark.get_benchmark_dict()["safelibero_goal"](safety_level="II")
    task = suite.get_task(1)
    assert task.name == "put_the_bowl_on_top_of_the_cabinet"
    states = suite.get_task_init_states(1)
    target, site = "akita_black_bowl_1", "wooden_cabinet_1_top_side"
    env = make_env(task, render=False, seed=7)
    records = []
    try:
        for trial, state in enumerate(states):
            env.reset()
            obs = env.set_init_state(state)
            for _ in range(WAIT):
                obs, _, _, _ = env.step(DUMMY)
            region = env.env.object_sites_dict[site]
            model = env.sim.model
            body = model.site_bodyid[model.site_name2id(site)]
            while body:
                if model.body_jntnum[body]:
                    raise ValueError("Cabinet goal site has a moving ancestor")
                body = model.body_parentid[body]
            pos = env.sim.data.get_site_xpos(site).copy()
            mat = env.sim.data.get_site_xmat(site).copy()
            size = np.asarray(region.size)
            current = env.sim.data.body_xpos[env.env.obj_body_id[target]].copy()
            np.testing.assert_allclose(obs[target + "_pos"], current, rtol=0., atol=1e-8)
            # Check an interior point and the open region boundaries in the native predicate.
            for z, expected in [(size[2]+.05, True), (size[2]-.006, False), (size[2]+.101, False)]:
                point = pos + mat.T @ [0., 0., z]
                assert bool(region.under(pos, mat, point)) == expected
            records.append(dict(trial=trial, target_start=current.tolist(), center=pos.tolist(),
                                matrix=mat.tolist(), size=size.tolist()))
    finally:
        env.close()
    assert len(records) == 50
    with (Path(os.environ["AG_RUN_DIR"]) / "outputs/regions.json").open("x") as f:
        json.dump(records, f)
    print("Verified 50 fixed cabinet goal regions.")


if __name__ == "__main__":
    main()
