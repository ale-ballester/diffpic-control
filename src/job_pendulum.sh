#!/bin/bash
# MPPI correctness tests + pendulum validation study (cases + hyperparameter sweeps).
# The pendulum is a 2-state system: thousands of vmapped RK4 rollouts per replan are
# cheap, latency-bound work -> a CPU node is the appropriate (and cheaper) resource.
# The sweep is split into 8 concurrent job steps (32 cores each) on the 256-thread node.
#   bash src/job_pendulum.sh                       full study: tests, all cases, sweeps
#   bash src/job_pendulum.sh --cases track_preview only these run_pendulum.py arguments
# Output: results/runs/<date>_pendulum_<case>/ per case, <date>_pendulum_sweep_<jobid>/.
#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -J pendulum_mppi
#SBATCH -t 00:30:00
#SBATCH -o results/logs/%x-%j.out

# Outside Slurm: load site.env and submit this script with the site account (site_config.sh).
if [ -z "${SLURM_JOB_ID:-}" ]; then
    source "$(dirname "$0")/../site_config.sh"; submit_self "$0" "$@"
fi

module load conda
conda activate ctrl
cd "$SLURM_SUBMIT_DIR"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1

# With arguments: only those run_pendulum.py cases (e.g. --cases track_preview).
if [ $# -gt 0 ]; then
    srun -n 1 -c 256 --cpu_bind=cores python -u src/run_pendulum.py "$@"
    exit
fi

srun -n 1 -c 256 --cpu_bind=cores python -u src/test_runs.py
srun -n 1 -c 256 --cpu_bind=cores python -u src/test_mppi.py

# 1) validation cases (all plots), 2) sweeps in 8 concurrent steps, 3) sweep plots
srun -n 1 -c 256 --cpu_bind=cores python -u src/run_pendulum.py

SWEEP="pendulum_sweep_${SLURM_JOB_ID}"
for part in gamma=0 gamma=1 gamma=2 gamma=3 gamma=4 gamma=5; do
    srun -n 1 -c 32 --exact --cpu_bind=cores python -u src/run_pendulum.py --cases "" --sweep-name "$SWEEP" \
        --sweep-part "$part" --sweep-cases swingup,swingup_angle &
done
for part in N iter; do
    srun -n 1 -c 32 --exact --cpu_bind=cores python -u src/run_pendulum.py --cases "" --sweep-name "$SWEEP" \
        --sweep-part "$part" --sweep-cases swingup &
done
wait

srun -n 1 -c 256 --cpu_bind=cores python -u src/run_pendulum.py --cases "" --sweep-name "$SWEEP" --sweep-plot
