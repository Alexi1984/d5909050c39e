#!/usr/bin/env bash
# Train a LIBERO action policy. Arguments: VARIANT SEED PORT [data options] [Hydra overrides ...].
# Use --labels for scene paths. The endpoint penalty uses --targets, --geometry, --assets, --penalty and --ell.
set -euo pipefail
: "${AG_RUN_DIR:?用 launch_run.sh 启动}" "${OPENWAM_CODE:?用 with_openwam_env.sh 启动}"
[[ $# -ge 3 && $1 =~ ^(A0|A0-2|A|B|B-arm|B-arm-pullback|C)$ && $2 =~ ^[0-9]+$ && $3 =~ ^[0-9]{4,5}$ ]] || { echo "用法见文件头" >&2; exit 2; }
arm=$1 seed=$2 port=$3
shift 3
labels="" targets="" geometry="" assets="" penalty="" ell=""
while [[ $# -gt 0 && $1 == --* ]]; do
  case $1 in
    --labels) labels=$2 ;; --targets) targets=$2 ;; --geometry) geometry=$2 ;;
    --assets) assets=$2 ;; --penalty) penalty=$2 ;; --ell) ell=$2 ;;
    *) echo "不认识的选项：$1" >&2; exit 2 ;;
  esac
  shift 2
done
dataset=${AG_LIBERO_SCENE_DATA:-$AG_DATA/libero-official-openwam}
[[ -f $dataset/meta/READY.json ]] || { echo "数据不在：$dataset" >&2; exit 3; }
options=(dataloader.dataset_dir="$dataset" dataloader.history_rotation_scale=command_range)
case $arm in
  A0|A0-2)
    steps=1
    [[ $arm == A0-2 ]] && steps=2
    options+=(model.architecture.flow_geometry=euclidean model.architecture.num_sampling_steps="$steps" model.architecture.consistency_train_steps="$steps") ;;
  A|B|B-arm|B-arm-pullback|C)
    options+=(model.architecture.flow_geometry=so3 model.architecture.num_sampling_steps=2 model.architecture.consistency_train_steps=2
              dataloader.noise_draws=10) ;;
esac
case $arm in
  B|B-arm|B-arm-pullback)
    [[ -f $labels/manifest.json ]] || { echo "B 组需要 --labels 完成的标签目录" >&2; exit 3; }
    python - "$arm" "$labels/manifest.json" <<'PY'
import json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[2]).read_bytes())
expected = 'full' if sys.argv[1] == 'B' else 'arm'
form = 'pullback' if sys.argv[1] == 'B-arm-pullback' else 'conformal'
settings = manifest['settings']
if (not manifest['complete'] or settings.get('scene_dofs', 'full') != expected
        or settings.get('metric_form', 'conformal') != form):
    raise ValueError(f"{sys.argv[1]} requires complete {expected} {form} labels")
PY
    options+=(dataloader.path_labels_dir="$labels") ;;
  C)
    [[ -f $targets/manifest.json && -d $geometry && -d $assets && -n $penalty && -n $ell ]] || { echo "C 组需要 --targets --geometry --assets --penalty --ell" >&2; exit 3; }
    options+=(dataloader.scene_targets_dir="$targets" model.architecture.endpoint_penalty.weight="$penalty"
              model.architecture.endpoint_penalty.geometry="$geometry" model.architecture.endpoint_penalty.assets="$assets"
              model.architecture.endpoint_penalty.ell="$ell") ;;
esac
exec bash "$(dirname "$0")/train_a2a_dit_libero.sh" "$seed" "$port" "${options[@]}" "$@"
