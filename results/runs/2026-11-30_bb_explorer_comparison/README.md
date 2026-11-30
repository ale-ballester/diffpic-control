# 2026-11-30_bb_explorer_comparison

Explorer page's solver against the theory-verified JAX Berk-Breizman solver: presets, regime map, linear growth, chirp frequency sign.

- Date: 2026-11-30
- Commit: c4146c6+dirty
- Slurm job: 62319437 (simulation); figures re-plotted on the login node
- Command: `BB_NODE=<node> JAX_PLATFORMS=cpu python src/bb_explorer_comparison.py`; re-plot: `--from-run <this run folder> --name <new name>`
- Parameters: `params.json`; figures: `plots/`; arrays: `data/` (not in git)

## Summary

```json
{
 "linear_rate": {
  "linear_gd0": {
   "theory": 0.9616338779566361,
   "jax": 0.9609443998536895,
   "explorer": 0.9609610317551389
  },
  "linear_gd0.5": {
   "theory": 0.4808001745923465,
   "jax": 0.4804392284434325,
   "explorer": 0.4851963697582351
  }
 },
 "saturation_omega_b_over_gamma_lin": {
  "jax": 3.3661821457869827,
  "explorer": 3.3639700159172823
 },
 "regime_agreement_of_120": {
  "table_vs_explorer_solver": 112,
  "table_vs_jax": 113,
  "explorer_solver_vs_jax": 113
 },
 "presets": {
  "chirp": {
   "jax": "chaotic",
   "explorer": "chaotic",
   "late_omega_b_mean_std_jax": [
    0.6440912369987702,
    0.1767529138151575
   ],
   "late_omega_b_mean_std_explorer": [
    0.614434636581329,
    0.1727371187279088
   ]
  },
  "drag": {
   "jax": "chaotic",
   "explorer": "chaotic",
   "late_omega_b_mean_std_jax": [
    0.5860236409873678,
    0.1452575311543955
   ],
   "late_omega_b_mean_std_explorer": [
    0.5193418265625728,
    0.12645436853616124
   ]
  },
  "steady": {
   "jax": "steady",
   "explorer": "steady",
   "late_omega_b_mean_std_jax": [
    2.39049491835362,
    0.004745512682291982
   ],
   "late_omega_b_mean_std_explorer": [
    2.4055165942432444,
    8.881784197001252e-16
   ]
  },
  "periodic": {
   "jax": "periodic",
   "explorer": "periodic",
   "late_omega_b_mean_std_jax": [
    1.0298970830156087,
    0.07413320392142812
   ],
   "late_omega_b_mean_std_explorer": [
    1.03571138084683,
    0.06713810642386529
   ]
  },
  "burst": {
   "jax": "periodic",
   "explorer": "periodic",
   "late_omega_b_mean_std_jax": [
    0.7260983563976195,
    0.3282133213283326
   ],
   "late_omega_b_mean_std_explorer": [
    0.7264001750226845,
    0.3286213951263176
   ]
  },
  "chaos": {
   "jax": "chaotic",
   "explorer": "chaotic",
   "late_omega_b_mean_std_jax": [
    0.5106445414546917,
    0.25803673577804737
   ],
   "late_omega_b_mean_std_explorer": [
    0.5183472975423392,
    0.2516024197650846
   ]
  },
  "free": {
   "jax": "steady",
   "explorer": "chaotic",
   "late_omega_b_mean_std_jax": [
    3.4478930854708607,
    0.07492177741484686
   ],
   "late_omega_b_mean_std_explorer": [
    4.212951893761215,
    0.12559038565860894
   ]
  }
 },
 "regime_cells": [
  {
   "gd": 0.05,
   "na": 0.02,
   "table": "periodic",
   "explorer": "chaotic",
   "jax": "periodic"
  },
  {
   "gd": 0.05,
   "na": 0.1067,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.05,
   "na": 0.5696,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.15,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.15,
   "na": 0.1067,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.15,
   "na": 0.5696,
   "table": "steady",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.25,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.25,
   "na": 0.1067,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.25,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.35,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.35,
   "na": 0.1067,
   "table": "chaotic",
   "explorer": "periodic",
   "jax": "chaotic"
  },
  {
   "gd": 0.35,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.45,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.45,
   "na": 0.1067,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.45,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.55,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.55,
   "na": 0.1067,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.55,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.65,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.65,
   "na": 0.1067,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "chaotic"
  },
  {
   "gd": 0.65,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.75,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.75,
   "na": 0.1067,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.75,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.85,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.85,
   "na": 0.1067,
   "table": "chaotic",
   "explorer": "periodic",
   "jax": "chaotic"
  },
  {
   "gd": 0.85,
   "na": 0.5696,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 0.02,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.95,
   "na": 0.1067,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.95,
   "na": 0.5696,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.05,
   "na": 0.0304,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.05,
   "na": 0.1622,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.05,
   "na": 0.8658,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.15,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.15,
   "na": 0.1622,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.15,
   "na": 0.8658,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.25,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.25,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.25,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.35,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.35,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.35,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.45,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.45,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.45,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.55,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.55,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.55,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.65,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.65,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.65,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.75,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.75,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.75,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.85,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.85,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.85,
   "na": 0.8658,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 0.0304,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.95,
   "na": 0.1622,
   "table": "periodic",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 0.8658,
   "table": "periodic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.05,
   "na": 0.0462,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.05,
   "na": 0.2466,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.05,
   "na": 1.3159,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.15,
   "na": 0.0462,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.15,
   "na": 0.2466,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.15,
   "na": 1.3159,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.25,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.25,
   "na": 0.2466,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.25,
   "na": 1.3159,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.35,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.35,
   "na": 0.2466,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.35,
   "na": 1.3159,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.45,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.45,
   "na": 0.2466,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.45,
   "na": 1.3159,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.55,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.55,
   "na": 0.2466,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.55,
   "na": 1.3159,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.65,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.65,
   "na": 0.2466,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.65,
   "na": 1.3159,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.75,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.75,
   "na": 0.2466,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.75,
   "na": 1.3159,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.85,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.85,
   "na": 0.2466,
   "table": "periodic",
   "explorer": "periodic",
   "jax": "periodic"
  },
  {
   "gd": 0.85,
   "na": 1.3159,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 0.0462,
   "table": "chaotic",
   "explorer": "periodic",
   "jax": "chaotic"
  },
  {
   "gd": 0.95,
   "na": 0.2466,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 1.3159,
   "table": "damped",
   "explorer": "damped",
   "jax": "chaotic"
  },
  {
   "gd": 0.05,
   "na": 0.0702,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.05,
   "na": 0.3748,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.05,
   "na": 2,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.15,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.15,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.15,
   "na": 2,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.25,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.25,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.25,
   "na": 2,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.35,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.35,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.35,
   "na": 2,
   "table": "runaway",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.45,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.45,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.45,
   "na": 2,
   "table": "steady",
   "explorer": "runaway",
   "jax": "runaway"
  },
  {
   "gd": 0.55,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.55,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.55,
   "na": 2,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.65,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.65,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.65,
   "na": 2,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.75,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.75,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.75,
   "na": 2,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.85,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.85,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.85,
   "na": 2,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 0.0702,
   "table": "chaotic",
   "explorer": "chaotic",
   "jax": "chaotic"
  },
  {
   "gd": 0.95,
   "na": 0.3748,
   "table": "steady",
   "explorer": "steady",
   "jax": "steady"
  },
  {
   "gd": 0.95,
   "na": 2,
   "table": "damped",
   "explorer": "damped",
   "jax": "damped"
  }
 ]
}
```

## Analysis

Both solvers match linear theory: γ_L is 0.961 for both against 0.9616 from theory, and
at γ_d = 0.5 the explorer gives 0.485 and JAX 0.480 against 0.481 from theory. They
saturate at the same ω_b/γ_L = 3.36. Each solver's regime classes agree with the
explorer's table in 112–113 of the 120 cells, and the cells that differ lie on regime
boundaries. Explorer issues:
- its operator splitting is first order once collisions are on;
- Lagrange interpolation, implicit drag and the ν_d ≥ 0.004 floor add numerical damping
  (in the drag preset its mean ω_b is 12 % lower);
- its spectrogram plots +d arg A/dt, the mirror of the primer's δω;
- its text states γ_L ≈ 0.94, but its own solver gives 0.961.

**Collisionless drift** (free preset, where ω_b rises slowly after saturation): this is
the untapered edge leak. Re-running the JAX solver with A0 = 1e-3 (CPU debug node, salloc)
gives the mean ω_b in each window:

| L | drive_taper | t∈[100,150) | [200,250) | [350,400] |
|---|---|---|---|---|
| 16 | 0 | 3.27 | 3.36 | 3.55 |
| 16 | 4 | 3.16 | 3.17 | 3.19 |
| 24 | 0 | 3.32 | 3.43 | 3.65 |
| 24 | 4 | 3.21 | 3.22 | 3.25 |

Without the taper the drift is about +0.3 and does not shrink when L grows, as an edge
leak predicts. With the taper it drops to +0.03. The explorer drifts further (4.4 at
t = 400) because it has no taper and more dissipation.
