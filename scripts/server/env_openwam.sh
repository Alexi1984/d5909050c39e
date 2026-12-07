# Environment for training and serving the OpenWAM action policy.
: "${CODE:?Set the repository root}" "${AG_ENVS:?Source env.sh first}"
export OPENWAM_ENV=${OPENWAM_ENV:-$AG_ENVS/openwam}
export OPENWAM_CODE=${OPENWAM_CODE:-$CODE/third_party/OpenWAM}
export OPENWAM_LIBERO_DATA=${OPENWAM_LIBERO_DATA:-$AG_DATA/libero-openwam}
export ODE_POLICY_ROOT=${ODE_POLICY_ROOT:-$CODE/third_party/ODE-POLICY}
[[ -d $OPENWAM_CODE/openwam ]] || { echo "Missing OpenWAM checkout" >&2; exit 3; }
export PATH=$OPENWAM_ENV/bin:$PATH
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$AG_CACHE/triton}
export PYTHONPATH=$OPENWAM_CODE:$CODE/src:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export LIBERO_PATH=${LIBERO_PATH:-$AG_WORKSPACES/third_party/LIBERO}
export LIBERO_PYTHON=${LIBERO_PYTHON:-$AG_ENVS/libero/bin/python}
export LIBERO_CONFIG_ROOT=${LIBERO_CONFIG_ROOT:-$AG_CACHE/libero-config}
export SERVER_PYTHON=${SERVER_PYTHON:-$OPENWAM_ENV/bin/python}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=$MUJOCO_GL
