#!/usr/bin/env bash
# Evaluate a reference checkpoint on the four LIBERO suites. Argument: CHECKPOINT.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
ckpt=${1:?用法见文件头}
[[ $ckpt == /* && -f $ckpt ]] || { echo "checkpoint 须是存在的绝对路径：$ckpt" >&2; exit 2; }
ZARR=$AG_ROOT/datasets/ode-policy/data_policy/libero_4suite_50demo.zarr
SUITES=(libero_object libero_spatial libero_goal libero_10)
OUT=$AG_RUN_DIR/outputs
CACHE_KEYS=(AG_CACHE XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME MPLCONFIGDIR TORCH_HOME TORCH_EXTENSIONS_DIR
  HF_HOME TMPDIR PYTHONPYCACHEPREFIX TRITON_CACHE_DIR CUDA_CACHE_PATH __GL_SHADER_DISK_CACHE_PATH NUMBA_CACHE_DIR
  PYTORCH_KERNEL_CACHE_PATH WANDB_DIR)

echo "$(date -u +%FT%TZ) checkpoint $ckpt"
pids=()
for s in "${SUITES[@]}"; do
  D=$OUT/$s
  mkdir "$D"
  (
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    for key in "${CACHE_KEYS[@]}"; do
      p=$D/cache/${key,,}
      mkdir -p "$p"
      export "$key=$p"
    done
    AG_RUN_DIR=$D exec "$CODE/scripts/server/run_ode_upstream.sh" eval_libero.sh "$ckpt" "$s" 20 \
      --zarr_path "$ZARR" --output_json "$OUT/eval_$s.json"
  ) > "$OUT/$s.log" 2>&1 &
  pids+=($!)
  echo "$(date -u +%FT%TZ) 启动 $s（pid $!），日志 $OUT/$s.log"
done

failed=0
for i in "${!SUITES[@]}"; do
  if wait "${pids[$i]}"; then code=0; else code=$?; fi
  echo "$(date -u +%FT%TZ) ${SUITES[$i]} exit=$code"
  [[ $code == 0 ]] || failed=1
done

# 汇总：按回合数计成功率，并核对每个套件 10 个任务 × 20 回合。
python3 -I - "$OUT" "${SUITES[@]}" <<'PY' || failed=1
import json, sys
from pathlib import Path
out, suites = Path(sys.argv[1]), sys.argv[2:]
summary, total_s, total_n, ok = {}, 0, 0, True
for s in suites:
    path = out / f"eval_{s}.json"
    if not path.is_file():
        print(f"SUITE {s} 缺结果文件 {path}"); ok = False; continue
    eps = json.loads(path.read_text())["__episodes__"]
    tasks = {e["task"] for e in eps}
    n, k = len(eps), sum(bool(e["success"]) for e in eps)
    if n != 200 or len(tasks) != 10:
        print(f"SUITE {s} 回合数 {n}、任务数 {len(tasks)}，应为 200、10"); ok = False
    summary[s] = dict(success=k, episodes=n, rate=k / n if n else None)
    total_s, total_n = total_s + k, total_n + n
    print(f"SUITE {s} {k}/{n} = {100 * k / n:.2f}%")
summary["overall"] = dict(success=total_s, episodes=total_n, rate=total_s / total_n if total_n else None)
print(f"OVERALL {total_s}/{total_n} = {100 * total_s / max(total_n, 1):.2f}%")
with (out / "summary.json").open("x") as f:
    json.dump(summary, f, indent=2)
sys.exit(0 if ok else 1)
PY
[[ $failed == 0 ]] && echo EVAL_DONE
exit $failed
