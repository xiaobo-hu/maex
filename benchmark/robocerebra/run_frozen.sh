#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
external="$project/benchmark/.external"
runtime="$external/robocerebra-runtime"
libero="$external/RoboCerebra/LIBERO"
egl="$external/nvidia-egl/usr"
glvnd="${ROBOCEREBRA_GLVND_LIB:-$(dirname "$project")/.cache/memspec-libero-pro/glvnd/usr/lib/x86_64-linux-gnu}"

cd "$project"
export PYTHONPATH="$libero${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$runtime/libero-config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export __EGL_VENDOR_LIBRARY_FILENAMES="$egl/share/glvnd/egl_vendor.d/10_nvidia.json"
export LD_LIBRARY_PATH="$glvnd:$egl/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 USE_FLAX=0 USE_TF=0 PYTHONNOUSERSITE=1 MPLCONFIGDIR="$runtime/matplotlib"
exec "$runtime/bin/python" -m benchmark.robocerebra.run_frozen "$@"
