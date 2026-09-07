#!/bin/bash
# One census node: N_GPU GPUs, PER_GPU annotate.py processes on each, features
# split by shard-mod. Parameterized by env; everything else rides annotate.py's
# own defaults.
#   INDEX_DIR=... TOK_DIR=... OUT_DIR=... T=0.15 PER_GPU=2 \
#     EXTRA="--band-exclude --fit-workers 34 --backlog 44" sbatch jobs/annotate_node.sh
# The SBATCH lines are one site's (a 4-GPU Grace Hopper node); edit for yours.
# Each process is pinned to the CPU socket of its GPU (socket g serves GPU g
# on that node): a fit pool is forked from its producer and shares its
# memory, so left unpinned the scheduler stacks whole pools onto whichever
# sockets the producers started on and leaves the others idle. Two
# processes of 34 workers fill a 72-core socket. Memory prefers the local
# socket but may spill to another (--preferred, not --membind): a burst of
# wide problems then slows a little instead of getting the producer killed.
#SBATCH --account=bhww-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=08:00:00

set -euo pipefail
set -a; . .env; set +a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # before python starts: OpenBLAS reads them at load

N_GPU=${N_GPU:-4}
PER_GPU=${PER_GPU:-1}        # census processes per GPU
SHARD0=${SHARD0:-0}          # multi-node: node k passes SHARD0=$((k * N_GPU * PER_GPU))
SHARD_MOD=${SHARD_MOD:-$((N_GPU * PER_GPU))}

for g in $(seq 0 $((N_GPU - 1))); do
  for k in $(seq 0 $((PER_GPU - 1))); do
    numactl --cpunodebind="$g" --preferred="$g" python scripts/annotate.py \
      --index-dir "$INDEX_DIR" --tok-dir "$TOK_DIR" --out-dir "$OUT_DIR" \
      -t "$T" --engine gpu --gpu "$g" \
      --shard $((SHARD0 + g * PER_GPU + k)) --shard-mod "$SHARD_MOD" \
      ${EXTRA:-} &
  done
done
wait
