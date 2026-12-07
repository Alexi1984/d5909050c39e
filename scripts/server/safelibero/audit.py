"""Audit all 32 official scenarios and 1,600 state indices without policy rollout."""
import json
import os
from pathlib import Path
import time
import numpy as np
from scripts.server.safelibero.protocol import manifest, make_env, obstacle_name
from scripts.server.libero_eval.contacts import ContactReader


def main():
    from libero.libero import benchmark
    begin = time.perf_counter()
    protocol = manifest()
    for row in protocol["scenarios"]:
        suite = benchmark.get_benchmark_dict()[row["suite"]](safety_level=row["level"])
        task = suite.get_task(row["task_id"])
        env = make_env(task)
        env.reset()
        reader = ContactReader(env, task.name)
        row["geometry"] = reader.metadata
        row["obstacle_by_trial"] = []
        try:
            for trial, state in enumerate(suite.get_task_init_states(row["task_id"])):
                obs = env.set_init_state(state)
                name = obstacle_name(env.sim.model.joint_names, obs)
                np.testing.assert_array_equal(obs[name + "_pos"], env.sim.data.body_xpos[env.env.obj_body_id[name]])
                row["obstacle_by_trial"].append(dict(trial=trial, name=name, restored_position=obs[name + "_pos"].tolist()))
            assert len(row["obstacle_by_trial"]) == 50
            print("AUDITED", row["level"], row["suite"], row["task_id"], sorted({x["name"] for x in row["obstacle_by_trial"]}), flush=True)
        finally:
            env.close()
    protocol.update(seconds=time.perf_counter()-begin, run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"],
                    obstacle_anchor="Audit positions are restored pre-settle. Evaluation records actual post-settle anchors separately.")
    with (Path(os.environ["AG_RUN_DIR"]) / "outputs/protocol_audit.json").open("x") as f:
        json.dump(protocol, f, indent=2)


if __name__ == "__main__":
    main()
