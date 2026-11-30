# 2026-11-30_bb_solver_diagnostics

Verification diagnostics of the JAX Berk-Breizman solver against linear theory, trapping saturation, the momentum-wave budget, time-step convergence, the regime classifier and clump frequency shift.

- Date: 2026-11-30
- Commit: 93bb9ca+dirty
- Slurm job: 62318815
- Command: `python src/bb_solver_diagnostics.py`
- Parameters: `params.json`; figures: `plots/`; arrays: `data/` (not in git)

## Summary

```json
{
 "linear_rate_theory": [
  0.9616338779566361,
  0.3846385192711371,
  1.3892890611626312,
  0.6578075723728216
 ],
 "saturation_omega_b_over_gamma": 3.366328770952632,
 "budget_defect_L16_dt0.04": 0.10122340001512635,
 "budget_defect_L16_dt0.0025": 0.026708276059973463,
 "strang_error_ratio_0.08_over_0.04": 4.049088523381304,
 "regime_verdicts": [
  "damped",
  "steady",
  "runaway"
 ]
}
```
