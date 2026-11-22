#!/bin/bash
# Quick test / benchmark of main_mppi.py in the GPU debug QOS (<= 30 min, fast queue).
#   sbatch job_mppi_short.sh --t-total 2 --no-anim
#SBATCH -N 1
#SBATCH -C gpu
#SBATCH -G 4
#SBATCH -q debug
#SBATCH -J pic_mppi_debug
#SBATCH -A m4296
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

module load conda
conda activate ctrl
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90

srun -n 1 -c 128 --cpu_bind=cores --gpus-per-task=4 --gpu-bind=none \
    python -u main_mppi.py --out "results/pic/debug_${SLURM_JOB_ID}" "$@"
