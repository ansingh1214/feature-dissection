#!/bin/bash
# One census node: one annotate.py process per GPU, features split by shard-mod.
# Parameterized by env; everything else rides annotate.py's own defaults.
#   INDEX_DIR=... TOK_DIR=... OUT_DIR=... T=0.15 EXTRA="--band-exclude" \
#     sbatch jobs/annotate_node.sh
#SBATCH --account=bhww-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=08:00:00

set -euo pipefail
export OMP_NUM_THREADS=1
export CUDA_PATH="$HOME/miniforge3/envs/fd/lib/python3.12/site-packages/nvidia/cuda_runtime"

N_GPU=${N_GPU:-4}
SHARD0=${SHARD0:-0}          # multi-node: node k passes SHARD0=$((k * N_GPU))
SHARD_MOD=${SHARD_MOD:-$N_GPU}

for g in $(seq 0 $((N_GPU - 1))); do
  python scripts/annotate.py \
    --index-dir "$INDEX_DIR" --tok-dir "$TOK_DIR" --out-dir "$OUT_DIR" \
    -t "$T" --engine gpu --gpu "$g" \
    --shard $((SHARD0 + g)) --shard-mod "$SHARD_MOD" \
    ${EXTRA:-} &
done
wait
