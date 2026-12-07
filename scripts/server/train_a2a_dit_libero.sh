#!/usr/bin/env bash
# Train an A2A-DiT on LIBERO. Arguments: SEED PORT [Hydra overrides ...].
set -euo pipefail
: "${AG_RUN_DIR:?用 launch_run.sh 启动}" "${OPENWAM_CODE:?用 with_openwam_env.sh 启动}"
[[ $# -ge 2 && $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]{4,5}$ ]] || { echo "用法见文件头" >&2; exit 2; }
seed=$1 port=$2
shift 2
cd "$OPENWAM_CODE"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NPROC_PER_NODE=1 NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$port
bash scripts/train.sh \
  model=action_policy dataloader=libero_history \
  model.architecture.variant=a2a_dit \
  model.architecture.horizon=16 \
  model.architecture.text_encoder_path="$AG_MODELS/clip-vit-base-patch32-text" \
  dataloader.dataset_dir="$OPENWAM_LIBERO_DATA" \
  dataloader.history_stats_path="$AG_RUN_DIR/outputs/history_stats.npy" \
  training.debug=false training.mixed_precision=no \
  training.batch_size=32 training.dataset_num_workers=16 \
  training.gradient_accumulation_steps=1 training.drop_last=true \
  training.num_epochs=100 training.stop_at_epoch=10 training.max_steps=null \
  training.lr_scheduler=diffusers_cosine training.warmup_steps=500 \
  training.learning_rate=1e-4 "training.adam_betas=[0.95,0.999]" \
  training.weight_decay=1e-6 training.max_grad_norm=null \
  training.save_steps=null "training.checkpoint_epochs=[1,2,4,10]" \
  training.zero_stage=1 training.initialize_model_on_cpu=true \
  training.use_gradient_checkpointing=false training.speed_preset=null \
  training.output_path="$AG_RUN_DIR/outputs/checkpoints" \
  project.seed="$seed" project.wandb=null \
  project.output_dir="$AG_RUN_DIR/outputs/hydra" \
  hydra.run.dir="$AG_RUN_DIR/outputs/hydra" \
  "$@"
echo TRAIN_DONE
