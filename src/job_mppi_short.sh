#!/bin/bash
# Quick test / benchmark of main_mppi.py in the GPU debug QOS (<= 30 min, fast queue).
#   bash src/job_mppi_short.sh --t-total 2 --no-anim [--name <run> --description "..."]
# Output: results/runs/<date>_pic_debug_<jobid>/ (or --name), see src/runs.py.
#SBATCH -N 1
#SBATCH -C gpu
#SBATCH -G 4
#SBATCH -q debug
#SBATCH -J pic_mppi_debug
#SBATCH -t 00:30:00
#SBATCH -o results/logs/%x-%j.out

# Outside Slurm: load site.env and submit this script with the site account (site_config.sh).
if [ -z "${SLURM_JOB_ID:-}" ]; then
    source "$(dirname "$0")/../site_config.sh"; submit_self "$0" "$@"
fi

module load conda
conda activate ctrl
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90

srun -n 1 -c 128 --cpu_bind=cores --gpus-per-task=4 --gpu-bind=none \
    python -u src/main_mppi.py --name "pic_debug_${SLURM_JOB_ID}" "$@"
