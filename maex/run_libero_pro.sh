#!/usr/bin/env bash
set -euo pipefail

maex_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname "$maex_dir")
runtime=${LIBERO_PRO_RUNTIME:-$(dirname "$project")/.cache/memspec-libero-pro}
rpent="$project/baselines/RPent"
source "$project/baselines/robomemarena/env.sh"

cd "$project"
export LIBERO_CONFIG_PATH="$runtime/config" LIBERO_TYPE=pro
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$runtime/glvnd/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$project:$project/agent:$project/agent/agent-core:$runtime/agent-deps:$runtime/sim-deps:$runtime/LIBERO-PRO:$runtime/LIBERO:$rpent"
exec "$rpent/.venv-pi05/bin/python" -m maex.run_libero_pro "$@"
