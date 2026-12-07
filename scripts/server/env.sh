# Storage roots for data, weights, environments, outputs and caches.
export AG_ROOT=${AG_ROOT:-$HOME/.local/share/d5909050c39e}
export AG_WORKSPACES=${AG_WORKSPACES:-$AG_ROOT/workspaces}
export AG_ENVS=${AG_ENVS:-$AG_ROOT/envs}
export AG_DATA=${AG_DATA:-$AG_ROOT/datasets}
export AG_MODELS=${AG_MODELS:-$AG_ROOT/models}
export AG_RUNS=${AG_RUNS:-$AG_ROOT/runs}
export AG_CACHE=${AG_CACHE:-$AG_ROOT/cache}

export HF_HOME=$AG_CACHE/huggingface
export TORCH_HOME=$AG_CACHE/torch
export TORCH_EXTENSIONS_DIR=$AG_CACHE/torch-extensions
export PIP_CACHE_DIR=$AG_CACHE/pip
export XDG_CACHE_HOME=$AG_CACHE/xdg
export TMPDIR=$AG_CACHE/tmp
export PYTHONPYCACHEPREFIX=$AG_CACHE/pycache
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-$AG_CACHE/wandb}

mkdir -p "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "$PYTHONPYCACHEPREFIX" "$WANDB_DIR"
