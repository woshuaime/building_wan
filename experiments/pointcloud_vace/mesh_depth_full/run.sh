#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="${MESH_OPEN3D_PATH:-$HOME/.cache/vace-mesh-runtime}:${MESH_EXTRA_SITE:-$HOME/.cache/vace-mesh-venv/lib/python3.10/site-packages}:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${MESH_CPU_THREADS:-4}" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
if [[ $# -eq 0 ]]; then set -- check; fi
exec "${WAN_PYTHON:-/home/shi/miniconda3/envs/scj/bin/python}" -u -m experiments.pointcloud_vace.mesh_depth_full.supervisor "$@"
