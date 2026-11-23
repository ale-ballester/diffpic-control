#!/bin/bash
# Production MPPI run on the PIC two-stream problem: one full Perlmutter GPU node.
# Default: the recommended feedback-gain controller (see README.md), then the side-by-side
# phase-space animation. MPPI samples are sharded across all 4 A100s (shard_map); in the
# regular QOS the whole node is charged anyway, so all GPUs are used.
# Extra arguments are appended (later flags override earlier ones), e.g.
#   sbatch job_mppi.sh --seed 3 --t-total 30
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

OUT="results/pic/${SLURM_JOB_ID}"
srun -n 1 -c 128 --cpu_bind=cores --gpus-per-task=4 --gpu-bind=none \
    python -u main_mppi.py --out "$OUT" \
        --feedback --stationary-gains --horizon-time 20 --n-samples 1024 \
        --sigma-gain 0.5 --sigma-small 0.1 --warmup-plans 10 --gain-init 0 \
        --planner-ensemble 4 --save-phase 20000 --no-anim "$@"
srun -n 1 -c 32 python -u animate_pic.py "$OUT"
