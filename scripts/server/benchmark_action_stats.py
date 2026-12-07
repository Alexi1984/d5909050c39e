"""Compare rotation coverage and action diversity across LIBERO, VLABench and Robomimic."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

sys.path.append(os.environ["OPENWAM_CODE"])

from openwam.dataloader.utils.oxe_schema import euler7_action_to_arm10  # noqa: E402
from openwam.model.action_flow import so3  # noqa: E402

COLUMNS = {"libero": ("observation.state", "action"), "vlabench": ("state", "actions")}
HORIZONS = (1, 8, 16)
POSITION_SCALE, ROT6D_SCALE, GRIPPER_SCALE = .02, .1, .5  # 近邻特征的单位：2 cm、rot6d 差 0.1、夹爪全程的一半
QUERIES_PER_TASK, NEIGHBORS, CANDIDATES, MOVING_METERS = 800, 20, 300, .005
BAD_STEP_METERS, BAD_STEP_RADIANS = .05, .5
OBJECT_WEIGHT = 3.  # 物体状态按标准差归一后乘的系数：特征差 1 相当于该维标准差的 1/3
VLABENCH_GROUPS = (("pick_poker", r"poker"), ("pick_mahjong", r"mahjong"), ("select_painting", r"painting"),
                   ("take_book", r"take the book"), ("take_solution", r"solution"), ("toy_giftbox", r"giftbox"),
                   ("fruit_plate", r"plate"), ("insert_flower", r"rose|flower|vase|Insert"),
                   ("add_condiment", r"^Add|dish"), ("take_drink", r"^Take out"))


def read_shard(path, state_key, action_key):
    table = pq.read_table(path, columns=[state_key, action_key, "episode_index", "frame_index", "task_index"])
    out = {}
    for key in (state_key, action_key):
        column = table[key].combine_chunks()
        values = np.asarray(column.flatten()).astype(np.float64)
        out[key] = values.reshape(table.num_rows, -1)
    for key in ("episode_index", "frame_index", "task_index"):
        out[key] = table[key].to_numpy()
    return out


def load(name, directory):
    state_key, action_key = COLUMNS[name]
    files = sorted(Path(directory, "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(directory)
    with ThreadPoolExecutor(8) as pool:
        shards = list(pool.map(lambda path: read_shard(path, state_key, action_key), files))
    merged = {key: np.concatenate([shard[key] for shard in shards]) for key in shards[0]}
    order = np.lexsort((merged["frame_index"], merged["episode_index"]))
    state, action = merged[state_key][order], merged[action_key][order]
    episode, frame, task = (merged[key][order] for key in ("episode_index", "frame_index", "task_index"))
    if name == "vlabench":
        state, action = euler7_action_to_arm10(state), euler7_action_to_arm10(action)
    if state.shape[1] != 10 or action.shape[1] != 10 or not (np.isfinite(state).all() and np.isfinite(action).all()):
        raise ValueError(f"{name}: 状态或动作形状、数值不对")
    first = np.r_[True, episode[1:] != episode[:-1]]
    later = np.flatnonzero(~first)
    if (frame[first] != 0).any() or (frame[later] != frame[later - 1] + 1).any():
        raise ValueError(f"{name}: 回合内帧号不连续")
    tasks = pd.read_parquet(Path(directory, "meta", "tasks.parquet"))
    prompts = {int(row.task_index): str(index) for index, row in tasks.iterrows()}
    return {"name": name, "files": len(files), "state": state, "action": action, "episode": episode, "frame": frame,
            "task": task, "prompts": prompts}


def controller_limits(config):
    """在 robosuite 控制器配置里找含 output_max 的那一层（新版嵌套在 body_parts 下）。"""
    if isinstance(config, dict):
        if "output_max" in config:
            return config
        config = list(config.values())
    if isinstance(config, list):
        for value in config:
            found = controller_limits(value)
            if found is not None:
                return found
    return None


def load_robomimic(path, name):
    with h5py.File(path, "r") as file:
        group = file["data"]
        env = json.loads(group.attrs["env_args"])
        limits = controller_limits(env["env_kwargs"]["controller_configs"])
        if limits is None or limits.get("control_delta") is False:
            raise ValueError(f"{name}: 控制器配置不是预期的增量 OSC")
        output_max = [float(v) for v in limits["output_max"]]
        if len(set(output_max[3:])) != 1:
            raise ValueError(f"{name}: 转动上限各轴不同：{output_max}")
        demos = sorted(group, key=lambda key: int(key.split("_")[1]))
        arms = 2 if "robot1_eef_pos" in group[demos[0]]["obs"] else 1
        state, action, episode, frame, task, objects = [], [], [], [], [], []
        for arm in range(arms):
            for index, demo in enumerate(demos):
                obs = group[demo]["obs"]
                raw = group[demo]["actions"][()][:, 7 * arm:7 * arm + 7]
                rotation = Rotation.from_quat(obs[f"robot{arm}_eef_quat"][()]).as_matrix()  # robosuite 四元数顺序 xyzw
                grip = obs[f"robot{arm}_gripper_qpos"][()]
                state.append(np.c_[obs[f"robot{arm}_eef_pos"][()], so3.matrix_to_rot6d(torch.as_tensor(rotation)).numpy(),
                                   grip[:, 0] - grip[:, 1]])
                delta = so3.exp(torch.as_tensor(raw[:, 3:6] * output_max[3], dtype=torch.float64))
                action.append(np.c_[raw[:, :3], so3.matrix_to_rot6d(delta).numpy(), raw[:, 6]])
                length = len(raw)
                episode.append(np.full(length, index * arms + arm))
                frame.append(np.arange(length))
                task.append(np.full(length, arm))
                objects.append(obs["object"][()])
    return {"name": name, "files": 1, "state": np.concatenate(state).astype(np.float64), "action": np.concatenate(action).astype(np.float64),
            "episode": np.concatenate(episode), "frame": np.concatenate(frame), "task": np.concatenate(task),
            "prompts": {arm: f"{name} robot{arm}" for arm in range(arms)}, "object": np.concatenate(objects).astype(np.float64),
            "meta": {"env_name": env["env_name"], "control_freq": env["env_kwargs"].get("control_freq"), "output_max": output_max,
                     "demos": len(demos), "arms": arms}}


def matrices(rot6d):
    return so3.rot6d_to_matrix(torch.as_tensor(rot6d, dtype=torch.float64))


def angle(a, b):
    return so3.log(a.transpose(-1, -2) @ b).norm(dim=-1)


def summary(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("统计需要非空有限值")
    return {"count": int(x.size), "mean": float(x.mean()), "p50": float(np.quantile(x, .5)),
            "p90": float(np.quantile(x, .9)), "p99": float(np.quantile(x, .99)), "max": float(x.max())}


def fractions(x, thresholds=(.25, .5, 1.)):
    return {f"frac_gt_{t}": float((np.asarray(x) > t).mean()) for t in thresholds}


def chordal_mean(rotation):
    u, _, vh = torch.linalg.svd(rotation.sum(0))
    d = torch.sign(torch.det(u @ vh))
    return u @ torch.diag(torch.stack((torch.ones_like(d), torch.ones_like(d), d))) @ vh


def pairs(data, horizon):
    i = np.arange(len(data["frame"]) - horizon)
    return i[(data["episode"][i] == data["episode"][i + horizon]) & (data["frame"][i + horizon] == data["frame"][i] + horizon)]


def bad_steps(data, rotation):
    """返回布尔数组 bad：bad[k] 表示 k 到 k+1 这一步异常，以及连续性统计。"""
    state, i = data["state"], pairs(data, 1)
    step_p = np.linalg.norm(state[i + 1, :3] - state[i, :3], axis=1)
    step_r = angle(rotation[i], rotation[i + 1]).numpy()
    bad = np.zeros(len(state), dtype=bool)
    bad[i[(step_p > BAD_STEP_METERS) | (step_r > BAD_STEP_RADIANS)]] = True
    per_episode = np.bincount(data["episode"][bad]) if bad.any() else np.zeros(1, dtype=int)
    total = len(np.unique(data["episode"]))
    return bad, {"position_step_m": summary(step_p), "rotation_step_rad": summary(step_r), "bad_steps": int(bad.sum()),
                 "episodes_with_bad_steps": int((per_episode > 0).sum()), "episode_fraction": float((per_episode > 0).sum() / total)}


def clean_pairs(data, bad, horizon):
    i = pairs(data, horizon)
    cumulative = np.r_[0, np.cumsum(bad)]
    return i[cumulative[i + horizon] == cumulative[i]]


def gripper_events(data):
    command = data["action"][:, 9]
    closed = command > (command.min() + command.max()) / 2
    same_episode = data["episode"][1:] == data["episode"][:-1]
    changes = pd.Series((closed[1:] != closed[:-1]) & same_episode).groupby(data["episode"][1:]).sum().to_numpy()
    return {"values": sorted(float(v) for v in np.unique(np.round(command, 3))[:8]), "per_episode": summary(changes)}


def diversity(data, rotation, bad, rng, use_object=False):
    i = clean_pairs(data, bad, 8)
    position, r6, grip = data["state"][:, :3], data["state"][:, 3:9], data["state"][:, 9]
    start, end = rotation[i], rotation[i + 8]
    delta_p = (start.transpose(-1, -2).numpy() @ (position[i + 8] - position[i])[..., None])[..., 0]
    delta_w = so3.log(start.transpose(-1, -2) @ end).numpy()
    span = max(grip.max() - grip.min(), 1e-9)
    feature = np.c_[position[i] / POSITION_SCALE, r6[i] / ROT6D_SCALE, (grip[i] - grip.min()) / span / GRIPPER_SCALE]
    object_feature = None
    if use_object:
        scale = data["object"].std(0)
        keep = scale > 1e-9
        object_feature = (data["object"][:, keep] - data["object"][:, keep].mean(0)) / scale[keep] * OBJECT_WEIGHT
        feature = np.c_[feature, object_feature[i]]
    task, episode = data["task"][i], data["episode"][i]
    ratio, spread_p, spread_w, near_p, near_w, disagree, near_o = [], [], [], [], [], [], []
    for value in np.unique(task):
        member = np.flatnonzero(task == value)
        if member.size <= NEIGHBORS:
            continue
        var_p, var_w = delta_p[member].var(0).mean(), delta_w[member].var(0).mean()
        tree = cKDTree(feature[member])
        chosen = rng.choice(member.size, min(QUERIES_PER_TASK, member.size), replace=False)
        _, found = tree.query(feature[member[chosen]], k=min(CANDIDATES, member.size), workers=2)
        for query, candidates in zip(chosen, found):
            other = candidates[episode[member[candidates]] != episode[member[query]]][:NEIGHBORS]
            if other.size < NEIGHBORS:
                continue
            n = member[other]
            p_var, w_var = delta_p[n].var(0, ddof=1).mean(), delta_w[n].var(0, ddof=1).mean()
            ratio.append((p_var / max(var_p, 1e-12) + w_var / max(var_w, 1e-12)) / 2)
            spread_p.append(p_var ** .5)
            spread_w.append(w_var ** .5)
            q = member[query]
            near_p.append(np.linalg.norm(position[i[n]] - position[i[q]], axis=1).mean())
            near_w.append(angle(rotation[i[n]], rotation[i[q]].expand(len(n), 3, 3)).mean().item())
            if object_feature is not None:
                near_o.append(np.abs(object_feature[i[n]] - object_feature[i[q]]).mean() / OBJECT_WEIGHT)
            length = np.linalg.norm(delta_p[n], axis=1)
            moving = length > MOVING_METERS
            if moving.sum() >= 5:
                disagree.append(1 - np.linalg.norm((delta_p[n][moving] / length[moving, None]).mean(0)))
    result = {"queries_used": len(ratio), "conditional_to_task_variance_ratio": summary(ratio),
              "position_spread_m": summary(spread_p), "rotation_spread_rad": summary(spread_w),
              "neighbor_position_distance_m": summary(near_p), "neighbor_rotation_distance_rad": summary(near_w),
              "direction_disagreement": {**summary(disagree), "frac_gt_0.3": float((np.asarray(disagree) > .3).mean())}}
    if near_o:
        result["neighbor_object_distance_std_units"] = summary(near_o)
    return result


def analyze(data):
    state = data["state"]
    rotation, target = matrices(state[:, 3:9]), matrices(data["action"][:, 3:9])
    a1, a2 = torch.as_tensor(state[:, 3:6]), torch.as_tensor(state[:, 6:9])
    orth = {"norm_col0_max_abs_dev": float((a1.norm(dim=-1) - 1).abs().max()),
            "dot_max_abs": float((a1 * a2).sum(-1).abs().max())}
    lengths = pd.Series(data["episode"]).value_counts().to_numpy()
    report = {"files": data["files"], "frames": len(state), "episodes": int(len(lengths)),
              "tasks": int(len(np.unique(data["task"]))), "episode_length": summary(lengths), "state_rot6d_orthonormality": orth,
              "chunk_rotation_rad": {}, "chunk_translation_m": {}, "chunk_rotation_rad_clean": {}, "chunk_translation_m_clean": {},
              "window_fraction_with_bad_steps": {}}
    bad, report["continuity"] = bad_steps(data, rotation)
    for horizon in HORIZONS:
        i, kept = pairs(data, horizon), clean_pairs(data, bad, horizon)
        report["window_fraction_with_bad_steps"][str(horizon)] = 1 - len(kept) / len(i)
        for suffix, index in (("", i), ("_clean", kept)):
            theta = angle(rotation[index], rotation[index + horizon]).numpy()
            report["chunk_rotation_rad" + suffix][str(horizon)] = {**summary(theta), **fractions(theta)}
            report["chunk_translation_m" + suffix][str(horizon)] = summary(
                np.linalg.norm(state[index + horizon, :3] - state[index, :3], axis=1))
    mean_rotation = chordal_mean(rotation)
    report["state_angle_to_dataset_mean_rad"] = summary(angle(rotation, mean_rotation.expand_as(rotation)).numpy())
    report["action_angle_to_identity_rad"] = summary(angle(target, torch.eye(3, dtype=torch.float64).expand_as(target)).numpy())
    report["action_angle_to_dataset_mean_rad"] = summary(angle(target, chordal_mean(target).expand_as(target)).numpy())
    per_task, by_task = [], {}
    i = pairs(data, 8)
    theta8 = angle(rotation[i], rotation[i + 8]).numpy()
    for value in np.unique(data["task"]):
        member = data["task"] == value
        spread = angle(target[member], chordal_mean(target[member]).expand(int(member.sum()), 3, 3)).numpy()
        per_task.append(spread.mean())
        chunk = theta8[data["task"][i] == value]
        by_task[int(value)] = {"prompt": data["prompts"].get(int(value), ""), "chunk8_p50": float(np.quantile(chunk, .5)),
                               "chunk8_p90": float(np.quantile(chunk, .9)), "action_angle_to_task_mean_mean": float(spread.mean())}
    report["action_angle_to_task_mean_rad_per_task"] = summary(per_task)
    report["per_task"] = by_task
    episode_group = pd.Series(data["episode"])
    step = pairs(data, 1)
    step_angle = pd.Series(angle(rotation[step], rotation[step + 1]).numpy()).groupby(data["episode"][step]).sum().to_numpy()
    edges = episode_group.groupby(episode_group).apply(lambda s: (s.index[0], s.index[-1])).tolist()
    net = angle(rotation[[a for a, _ in edges]], rotation[[b for _, b in edges]]).numpy()
    report["episode_total_rotation_rad"], report["episode_net_rotation_rad"] = summary(step_angle), summary(net)
    report["gripper_events"] = gripper_events(data)
    report["diversity_8_steps"] = diversity(data, rotation, bad, np.random.default_rng(0))
    if "object" in data:
        report["diversity_8_steps_with_object"] = diversity(data, rotation, bad, np.random.default_rng(0), use_object=True)
    if "meta" in data:
        report["meta"] = data["meta"]
    if data["name"] == "vlabench":
        group_of = {}
        for value, prompt in data["prompts"].items():
            group_of[value] = next((name for name, pattern in VLABENCH_GROUPS if re.search(pattern, prompt)), "other")
        kept = clean_pairs(data, bad, 8)
        theta_clean = angle(rotation[kept], rotation[kept + 8]).numpy()
        labels, labels_kept = (np.array([group_of[int(v)] for v in data["task"][index]]) for index in (np.arange(len(state)), kept))
        report["groups"] = {}
        for name in sorted(set(group_of.values())):
            chunk, member = theta_clean[labels_kept == name], labels == name
            spread = angle(target[member], chordal_mean(target[member]).expand(int(member.sum()), 3, 3)).numpy()
            report["groups"][name] = {"tasks": sum(v == name for v in group_of.values()), "frames": int(member.sum()),
                                      "chunk8_rotation_rad": {**summary(chunk), **fractions(chunk)},
                                      "action_angle_to_group_mean_rad": summary(spread),
                                      "episodes_with_bad_steps_fraction": float(len(np.unique(data["episode"][bad & member])) / len(np.unique(data["episode"][member])))}
        lag = {}
        for k in range(5):
            j = pairs(data, k) if k else np.arange(len(state))
            lag[str(k)] = {"position_m_p50": float(np.median(np.linalg.norm(data["action"][j, :3] - state[j + k, :3], axis=1))),
                           "rotation_rad_p50": float(np.median(angle(target[j], rotation[j + k]).numpy()))}
        report["action_vs_future_state"] = lag
    return report


def main():
    output = Path(os.environ["AG_RUN_DIR"], "outputs", "action_stats.json")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    results = {}
    loaders = []
    for argument in sys.argv[1:]:
        kind, directory = argument.split("=", 1)
        if kind == "robomimic":
            paths = sorted(Path(directory).glob("*/*/low_dim_v15.hdf5"))
            if not paths:
                raise FileNotFoundError(directory)
            loaders += [(load_robomimic, (p, f"robomimic/{p.parent.parent.name}_{p.parent.name}")) for p in paths]
        else:
            loaders.append((load, (kind, directory)))
    for loader, arguments in loaders:
        data = loader(*arguments)
        name = data["name"]
        results[name] = analyze(data)
        r = results[name]
        print(name, "frames", r["frames"], "episodes", r["episodes"], "tasks", r["tasks"], flush=True)
        c = r["continuity"]
        print(f"  bad steps {c['bad_steps']} episodes {c['episodes_with_bad_steps']} ({c['episode_fraction']:.3f})", flush=True)
        for h, s in r["chunk_rotation_rad_clean"].items():
            print(f"  clean rot h={h:>2s} p50 {s['p50']:.4f} p90 {s['p90']:.4f} p99 {s['p99']:.4f} max {s['max']:.3f} "
                  f">0.5 {s['frac_gt_0.5']:.4f} >1 {s['frac_gt_1.0']:.4f}", flush=True)
        print("  action angle to dataset mean", {k: round(v, 3) for k, v in r["action_angle_to_dataset_mean_rad"].items()}, flush=True)
        d = r["diversity_8_steps"]
        print("  diversity ratio p50", round(d["conditional_to_task_variance_ratio"]["p50"], 4),
              "direction disagreement p50", round(d["direction_disagreement"]["p50"], 4), flush=True)
        if "diversity_8_steps_with_object" in r:
            o = r["diversity_8_steps_with_object"]
            print("  with object: ratio p50", round(o["conditional_to_task_variance_ratio"]["p50"], 4),
                  "direction disagreement p50", round(o["direction_disagreement"]["p50"], 4),
                  ">0.3", round(o["direction_disagreement"]["frac_gt_0.3"], 4), "queries", o["queries_used"], flush=True)
        for name_, g in r.get("groups", {}).items():
            print(f"  {name_:16s} tasks {g['tasks']:3d} frames {g['frames']:6d} chunk8 p50 {g['chunk8_rotation_rad']['p50']:.3f} "
                  f"p90 {g['chunk8_rotation_rad']['p90']:.3f} >0.5 {g['chunk8_rotation_rad']['frac_gt_0.5']:.3f} "
                  f"to-mean {g['action_angle_to_group_mean_rad']['mean']:.3f} bad-ep {g['episodes_with_bad_steps_fraction']:.2f}", flush=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print("STATS_DONE", flush=True)


if __name__ == "__main__":
    main()
