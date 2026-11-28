---
name: regression-test
description: Run the diffpic-control verification levels (syntax/import checks, the test_mppi.py suite, a short GPU run, a reproduction of the recommended controller) and report pass/fail. Use after any change to mppi_optimizer.py, pic_control.py, control.py, costs.py, pendulum.py or main_mppi.py, and before suggesting a commit of such changes.
---

# Regression and verification tests

There is no bit-identical regression reference in this project yet (TODO.md). The
levels below are what exists. Level 0 runs on the login node; everything else runs on
compute nodes and needs my go-ahead before you allocate or submit (say what it runs and
the node-hours). Job scripts are submitted with `bash <script>` (they load `site.env`
and submit themselves); if `site.env` is missing they stop with a message: ask me.

## Choose the level

- **Quick** (any Python change): 0 + 1.
- **Core change** (MPPI algorithm, PIC numerics, actuators, costs, `main_mppi.py`
  plumbing): quick + 2.
- **Before a result goes into the README, guide, a brief or a paper, or when a change
  could alter the recommended controller**: everything, including 3.

Say which level you chose and why.

## Tests

0. **Syntax and imports** (login node, seconds).
   `module load conda && conda activate ctrl`, then
   `python -m py_compile <touched files>` and
   `JAX_PLATFORMS=cpu python -c "import mppi_optimizer, pic_control, control, costs, pendulum"`.
1. **Test suite** (`test_mppi.py`, 23 tests at the time of writing; CPU, x64, 4 emulated
   host devices for the sharded path). On a CPU compute node:
   `source site_config.sh && salloc -N 1 -C cpu -q debug -t 00:30:00 -A "$SLURM_ACCOUNT"`, then
   `module load conda && conda activate ctrl && JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python -u test_mppi.py`.
   Alternatively the first step of `bash job_pendulum.sh` runs it (and then the whole
   pendulum study). Exit status 0 = pass; report failing test names and the first
   traceback line.
2. **Short GPU run** (debug QOS, one GPU node, ≤ 30 min):
   `bash job_mppi_short.sh --feedback --stationary-gains --horizon-time 20 --n-samples 1024 --sigma-gain 0.5 --sigma-small 0.1 --warmup-plans 2 --gain-init 0 --planner-ensemble 4 --t-total 2 --no-anim`.
   Checks that the recommended path compiles and runs end to end on 4 GPUs. Report from
   the log and `results/pic/debug_<jobid>/summary.json`: `s_per_replan` (≈ 1.9 s on 4
   A100 with the full recipe), `ess_mean`, `frac_accepted_avg`, and that
   `W_cost_modes_mean` for MPPI is below the uncontrolled value. Compare with the same
   command on the parent commit if a number moved.
3. **Reproduction of the recommended controller** (regular QOS, one GPU node, about
   10–15 min of a ≤ 1 h allocation): `bash job_mppi.sh` (optionally
   `--mppi-seed <s>`). Compare `summary.json` with the guide's Results section and the
   README tables: time-mean field energy in modes 1–4 (`W_cost_modes_mean.mppi`)
   0.0044–0.0077 across MPPI seeds (0.0046 for the reference plant seed 42 with MPPI
   seed 1), uncontrolled 2.05, control energy (`W_ext_mean`). A change beyond that
   spread is a changed result: stop and tell me.
4. **Pendulum** (when the change touches `mppi_optimizer.py` or `pendulum.py`):
   `bash job_pendulum.sh` (CPU debug QOS). Compare the case outcomes with the
   Pendulum testbed tables in the README/guide (stabilise vs LQR, swing-up times,
   tracking vs computed torque).

## Report

A short table: test, result (pass / fail / changed), evidence (log line, `summary.json`
value, failing assertion). For any failure, show the first failing quantity and propose
a diagnosis before changing code. If a change in a result is *intended*, say so
explicitly and ask me before updating the README and guide numbers.

If the guide's Tests section no longer matches what exists (test count, coverage list),
update it (`/sync-guide`).
