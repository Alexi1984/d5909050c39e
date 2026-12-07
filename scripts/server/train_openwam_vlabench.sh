#!/usr/bin/env bash
# Train OpenWAM on VLABench. Arguments: SEED PORT [Hydra overrides ...].
set -euo pipefail
: "${AG_RUN_DIR:?用 launch_run.sh 启动}" "${OPENWAM_CODE:?用 with_openwam_env.sh 启动}"
[[ $# -ge 2 && $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]{4,5}$ ]] || { echo "用法见文件头" >&2; exit 2; }
seed=$1 port=$2
shift 2
wan=$AG_MODELS/Wan2.2-TI2V-5B
data=$AG_DATA/vlabench-openwam
for f in "$AG_MODELS/Wan2.2-TI2V-5B.SOURCE.json" "$AG_DATA/vlabench-openwam.videos.SOURCE.json" "$wan" "$data/videos"; do
  [[ -e $f ]] || { echo "缺 $f：先用 download_large_model_assets.py 下载或校验" >&2; exit 3; }
done
if [[ ${AG_PRINT_CONFIG:-0} == 1 ]]; then
  launcher=(python scripts/train.py) print_cfg=(--cfg job)
else
  IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?launch_run.sh 须给出 GPU}"
  launcher=(bash scripts/train.sh) print_cfg=()
fi
# 同一个键不写两遍：覆盖项里给了微调起点，就不再写默认的 null。
finetune=(training.finetune_ckpt_path=null)
for a in "$@"; do
  if [[ $a == training.finetune_ckpt_path=* ]]; then
    finetune=()
    [[ -f ${a#*=}/config.yaml ]] || { echo "微调起点缺 config.yaml：${a#*=}" >&2; exit 3; }
  fi
done
cd "$OPENWAM_CODE"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ ${AG_PRINT_CONFIG:-0} != 1 ]]; then
  export NPROC_PER_NODE=${#gpus[@]} NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$port
fi
"${launcher[@]}" \
  model=dual_system model/video_backbone=wan22_ti2v_5b model/action_backbone=separate_action_dit \
  dataloader=vlabench \
  model.architecture.variant=joint_self_attn \
  model.architecture.attention_mask_mode=mutual \
  model.architecture.video_attention_mask_mode=first_frame_causal \
  model.architecture.bridge_interval=1 \
  model.video_backbone.model_path="$wan" \
  model.video_backbone.from_scratch=false \
  dataloader.dataset_dir="$data" \
  "${finetune[@]}" training.resume_ckpt_path=null \
  training.output_path="$AG_RUN_DIR/outputs/checkpoints" \
  project.seed="$seed" project.wandb=null \
  project.output_dir="$AG_RUN_DIR/outputs/hydra" \
  hydra.run.dir="$AG_RUN_DIR/outputs/hydra" \
  "$@" "${print_cfg[@]}"
