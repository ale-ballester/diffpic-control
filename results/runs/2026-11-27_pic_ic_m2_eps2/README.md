# 2026-11-27_pic_ic_m2_eps2

Regeneration test of the restructured code: rerun of the IC-study run ic_m2_eps2 (job 61870014, 2026-11-23; archive/results_old/pic/ic_study/ic_m2_eps2), recommended feedback-gain MPPI on a mode-2, 2 dx seeded perturbation, MPPI seed 1. Plots must match the original byte for byte.

- Date: 2026-11-27
- Commit: a8ff782+dirty
- Slurm job: 62118089
- Command: `python src/main_mppi.py --name pic_debug_62118089 --name pic_ic_m2_eps2 --description 'Regeneration test of the restructured code: rerun of the IC-study run ic_m2_eps2 (job 61870014, 2026-11-23; archive/results_old/pic/ic_study/ic_m2_eps2), recommended feedback-gain MPPI on a mode-2, 2 dx seeded perturbation, MPPI seed 1. Plots must match the original byte for byte.' --feedback --stationary-gains --horizon-time 20 --n-samples 1024 --sigma-gain 0.5 --sigma-small 0.1 --warmup-plans 10 --gain-init 0 --planner-ensemble 4 --mppi-seed 1 --eps-pos 2 --pert-mode 2 --save-phase 10000 --no-anim --snapshots`
- Parameters: `params.json`; figures: `plots/`; arrays: `data/` (not in git)

## Summary

```json
{
 "mpc_wall_s": 385.959421368083,
 "s_per_replan": 1.929797106840415,
 "W_cost_modes_final": {
  "mppi": 0.005013622343540192,
  "uncontrolled": 8.501713752746582
 },
 "W_field_final": {
  "mppi": 0.005595512688159943,
  "uncontrolled": 8.550986289978027
 },
 "W_field_max": {
  "mppi": 0.19303447008132935,
  "uncontrolled": 8.550986289978027
 },
 "W_cost_modes_mean": {
  "mppi": 0.014491493813693523,
  "uncontrolled": 1.9947746992111206
 },
 "W_ext_mean": 0.008549395948648453,
 "max_abs_E_ext": 0.13249878585338593,
 "ess_mean": 102.4000015258789,
 "elitist": true,
 "frac_accepted_avg": 0.05999999865889549
}
```

## Analysis

The figures are not byte-identical to the original run's
(`archive/results_old/pic/ic_study/ic_m2_eps2/`): they differ at float32 round-off, as do
the summary numbers (time-mean mode energy 0.014491 in both; peak field energy 0.193034
in both). The uncontrolled run differs too, so the cause is the PIC step on the GPU, not
MPPI or the restructured code: the CIC deposit is a scatter-add (atomic float32 adds,
order not deterministic). Two older runs with the same physics differ at the same level.
The new plotting code reproduces `phase_snapshots.png` byte for byte from the original
run's data. See `docs/run_log.md` (2026-11-27).
