# Environment for the optional ODE-POLICY reference.
: "${CODE:?Set the repository root}" "${AG_ENVS:?Source env.sh first}"
export ODE_ENV=${ODE_ENV:-$AG_ENVS/ode-policy}
export ODE_DATA=${ODE_DATA:-$AG_DATA/ode-policy/data_policy}
[[ -x $ODE_ENV/bin/python ]] || { echo "Missing ODE-POLICY Python environment" >&2; exit 3; }
export PATH=$ODE_ENV/bin:$PATH
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$AG_CACHE/libero-config}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=$MUJOCO_GL
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1
export PYTHONPATH=$CODE/third_party/ODE-POLICY:${PYTHONPATH:-}
