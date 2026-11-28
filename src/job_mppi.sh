#!/bin/bash
# Production MPPI run on the PIC two-stream problem: one full Perlmutter GPU node.
# Default: the recommended feedback-gain controller (see README.md), then the side-by-side
# phase-space animation. MPPI samples are sharded across all 4 A100s (shard_map); in the
# regular QOS the whole node is charged anyway, so all GPUs are used.
# Extra arguments are appended (later flags override earlier ones), e.g.
#   bash src/job_mppi.sh --seed 3 --t-total 30 --name pic_seed3 --description "..."
# Output: results/runs/<date>_pic_<jobid>/ (or --name), see src/runs.py.
#SBATCH -N 1
#SBATCH -C gpu
#SBATCH -G 4
#SBATCH -q regular
#SBATCH -J pic_mppi
#SBATCH -t 01:00:00
#SBATCH -o results/logs/%x-%j.out
#SBATCH --mail-type=ALL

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
    python -u src/main_mppi.py --name "pic_${SLURM_JOB_ID}" \
        --description "Recommended feedback-gain MPPI controller (src/job_mppi.sh)." \
        --feedback --stationary-gains --horizon-time 20 --n-samples 1024 \
        --sigma-gain 0.5 --sigma-small 0.1 --warmup-plans 10 --gain-init 0 \
        --planner-ensemble 4 --save-phase 20000 --no-anim --snapshots --video "$@"
