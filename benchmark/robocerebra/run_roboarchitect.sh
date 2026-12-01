#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
external="$project/benchmark/.external"
upstream="$external/RoboArchitect"
runtime="$external/robocerebra-runtime"

cd "$upstream"
export ROBOCEREBRA_BENCH_ROOT="$external/RoboCerebraBench"
export ROBOARCHITECT_SMOLVLM2_DIR="$project/models/lerobot/smolvlm2_processor"
export ROBOARCHITECT_DEEPSEEK_ENV="$project/.env"
export HF_HUB_CACHE="$project/models/roboarchitect/hub"
export CUDA_DEVICE_ORDER=PCI_BUS_ID USE_FLAX=0 USE_TF=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost" no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"
exec "$runtime/bin/python" -m roboarchitect "$@"
