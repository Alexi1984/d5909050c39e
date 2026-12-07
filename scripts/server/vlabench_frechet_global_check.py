"""VLABench 动作姿态 Fréchet 均值的全局检查：多初值 Karcher 迭代，看各驻点的目标值，找出最小的那个。

只读。复用 OpenWAM `scripts/vlabench_rotation_frechet_mean.py` 的读取函数和 Karcher 迭代，
数据、回合选取、换算与它完全相同；这里只是多给初值：全数据弦均值、单位阵、每个 task_index 的弦均值、
若干个 SO(3) 上均匀抽的随机旋转（固定种子）。所有初值都在全量训练数据上迭代。
收敛到的点按转角小于 1e-6 rad 归成一簇，按目标值（平均平方测地距离）排序输出。
用法：launch_run.sh <名称> none -- scripts/server/with_openwam_env.sh python -I \
        scripts/server/vlabench_frechet_global_check.py <VLABench 数据目录> [随机初值个数，默认 64]
结果写到本运行目录 outputs/frechet_global_check.json，不覆盖已有文件。
"""

import importlib.util
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[2]
SCRIPT = CODE / "third_party/OpenWAM/scripts/vlabench_rotation_frechet_mean.py"
spec = importlib.util.spec_from_file_location("vlabench_rotation_frechet_mean", SCRIPT)
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)  # 它自己把 OpenWAM 根目录加进 sys.path

import torch  # noqa: E402

from openwam.model.action_flow import so3  # noqa: E402

AGREE_RAD = 1e-6


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        sys.exit("只用 CPU：CUDA_VISIBLE_DEVICES 须为空")
    dataset_dir = Path(sys.argv[1])
    n_random = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs/frechet_global_check.json"
    if out.exists():
        sys.exit(f"不覆盖 {out}")
    torch.set_num_threads(int(os.environ.get("AG_TORCH_THREADS", "8")))
    rotations, tasks, metadata = fm.load_training_rotations(dataset_dir)
    print("DATA", json.dumps(metadata), flush=True)
    chord = fm.chordal_mean(rotations)

    starts = [("all_data_chordal", chord), ("identity", torch.eye(3, dtype=torch.float64))]
    for task in torch.unique(tasks, sorted=True).tolist():
        starts.append((f"task_{task}_chordal", fm.chordal_mean(rotations[tasks == task])))
    generator = torch.Generator().manual_seed(42)
    for k in range(n_random):
        starts.append((f"random_{k}", so3.uniform(torch.randn(6, dtype=torch.float64, generator=generator))))

    clusters = []  # 每簇：代表点、成员名、各成员到代表点的最大转角
    t0 = time.time()
    for i, (name, initial) in enumerate(starts):
        center, info = fm.karcher_mean(rotations, initial, tolerance=1e-12, max_iterations=512)
        for cluster in clusters:
            gap = fm.angle(cluster["center"], center).item()
            if gap < AGREE_RAD:
                cluster["members"].append(name)
                cluster["max_member_gap_rad"] = max(cluster["max_member_gap_rad"], gap)
                cluster["converged_all"] &= info["converged"]
                break
        else:
            clusters.append({"center": center, "members": [name], "max_member_gap_rad": 0.0,
                             "converged_all": info["converged"], "first_info": info})
        print(f"START {i + 1}/{len(starts)} {name} iterations={info['iterations']} converged={info['converged']} "
              f"clusters={len(clusters)} elapsed={time.time() - t0:.0f}s", flush=True)

    rows = []
    for cluster in clusters:
        summary = fm.rotation_summary(cluster["center"], rotations, chord, 65536)
        rows.append({**summary, "members": cluster["members"], "n_members": len(cluster["members"]),
                     "max_member_gap_rad": cluster["max_member_gap_rad"], "converged_all": cluster["converged_all"]})
    rows.sort(key=lambda r: r["objective_mean_squared_geodesic_rad2"])
    best = rows[0]
    result = {
        "data": metadata,
        "n_starts": len(starts), "n_random_starts": n_random, "random_seed": 42,
        "agreement_tolerance_rad": AGREE_RAD, "n_clusters": len(rows),
        "all_converged": all(r["converged_all"] for r in rows),
        "clusters_by_objective": rows,
        "best_rot6d_17sig": best["rot6d_17sig"],
        "best_objective_rad2": best["objective_mean_squared_geodesic_rad2"],
        "gap_to_second_rad2": (rows[1]["objective_mean_squared_geodesic_rad2"] - best["objective_mean_squared_geodesic_rad2"]
                               if len(rows) > 1 else None),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for r in rows:
        print(f"CLUSTER objective={r['objective_mean_squared_geodesic_rad2']:.12f} n={r['n_members']} "
              f"mean_angle={r['angles_to_center_rad']['mean']:.6f} rot6d={r['rot6d_17sig']}", flush=True)
    print("GLOBAL_CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
