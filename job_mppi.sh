#!/bin/bash
# Production MPPI run on the PIC two-stream problem: one full Perlmutter GPU node.
# MPPI samples are sharded across all 4 A100s (shard_map); in the regular QOS the whole
# node is charged anyway, so all GPUs are used. Extra arguments are forwarded to
# main_mppi.py, e.g.   sbatch job_mppi.sh --n-samples 4096 --t-total 30
#SBATCH -N 1
#SBATCH -C gpu
#SBATCH -G 4
#SBATCH -q regular
#SBATCH -J pic_mppi
#SBATCH -A m4296
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --mail-user=alejo.ballester@gmail.com
#SBATCH --mail-type=ALL

module load conda
conda activate ctrl
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90

srun -n 1 -c 128 --cpu_bind=cores --gpus-per-task=4 --gpu-bind=none \
    python -u main_mppi.py --out "results/pic/${SLURM_JOB_ID}" "$@"
