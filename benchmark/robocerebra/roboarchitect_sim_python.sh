#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
external="$project/benchmark/.external"
egl="$external/nvidia-egl/usr"
glvnd="${ROBOCEREBRA_GLVND_LIB:-$(dirname "$project")/.cache/memspec-libero-pro/glvnd/usr/lib/x86_64-linux-gnu}"

export PYTHONPATH="$external/RoboCerebra/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$egl/share/glvnd/egl_vendor.d/10_nvidia.json"
export LD_LIBRARY_PATH="$glvnd:$egl/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$external/robocerebra-runtime/bin/python" "$@"
