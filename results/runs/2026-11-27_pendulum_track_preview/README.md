# 2026-11-27_pendulum_track_preview

Regeneration test of the restructured code: rerun of the pendulum case track_preview (job 61820301, 2026-11-22; archive/plots/pendulum/track_preview). Plots must match the original byte for byte.

- Date: 2026-11-27
- Commit: a8ff782+dirty
- Slurm job: 62118090
- Command: `python src/run_pendulum.py --cases track_preview --description 'Regeneration test of the restructured code: rerun of the pendulum case track_preview (job 61820301, 2026-11-22; archive/plots/pendulum/track_preview). Plots must match the original byte for byte.'`
- Parameters: `params.json`; figures: `plots/`; arrays: `data/` (not in git)

## Summary

```json
{
 "MPPI": {
  "J": 0.30989169993196003,
  "settle_time": NaN,
  "mean_abs_err": 0.20674762987052375,
  "frac_on_target": 0.596875,
  "frac_within_0p3rad": 0.83125,
  "max_abs_u": 40.0,
  "wall_s": 4.584244177909568,
  "s_per_replan": 0.0143257630559674
 },
 "replay_max_abs_diff": 0.0,
 "Computed torque": {
  "J": 1.0319992781468799,
  "settle_time": NaN,
  "mean_abs_err": 0.43405423197216597,
  "frac_on_target": 0.684375,
  "frac_within_0p3rad": 0.771875,
  "max_abs_u": 40.0
 },
 "Uncontrolled": {
  "J": 4.934802200544679,
  "settle_time": NaN,
  "mean_abs_err": 1.5707963267948966,
  "frac_on_target": 0.5,
  "frac_within_0p3rad": 0.5,
  "max_abs_u": 0.0
 }
}
```

## Analysis

All 3 figures (`trajectory.png`, `phase.png`, `mppi_diagnostics.png`) are byte-identical
to the original run's (`archive/plots/pendulum/track_preview/`), and every number in
`summary.json` matches except the wall-clock times. See `docs/run_log.md` (2026-11-27).
