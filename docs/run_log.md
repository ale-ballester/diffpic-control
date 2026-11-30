# Run log

One entry per submitted job or study (newest last). Each run's own description, command
and parameters are in its folder `results/runs/<date>_<name>/` (`README.md`, `params.json`).

## 2026-11-27 — pic_ic_m2_eps2 (regeneration test)
- Purpose: check that the restructured code (src/, results/runs/) reproduces the latest PIC
  MPPI run, IC-study run `ic_m2_eps2` (job 61870014), plot for plot.
- Commit: a8ff782 with uncommitted changes (the restructuring itself)
- Jobs: src/job_mppi_short.sh 62118089 (GPU debug QOS, one node)
- Command: recipe of src/job_mppi.sh plus `--mppi-seed 1 --eps-pos 2 --pert-mode 2
  --save-phase 10000 --no-anim --snapshots`
- Output: results/runs/2026-11-27_pic_ic_m2_eps2/, log results/logs/pic_mppi_debug-62118089.out
- Status: done (COMPLETED, 16:36). 0/17 figures byte-identical; differences at float32
  round-off (summary numbers agree to 1e-6 relative; uncontrolled run differs too). Cause:
  the CIC deposit is a scatter-add (`src/pic_control.py:183`), atomic float32 adds on the
  GPU, so PIC runs are not bit-reproducible: two old runs with the same physics
  (ic42_anim, XE4_s1) differ at the same level. The plotting path is unchanged:
  `animate_pic.stills` on the original run's data reproduces `phase_snapshots.png` byte
  for byte.

## 2026-11-27 — pendulum_track_preview (regeneration test)
- Purpose: check that the restructured code reproduces the latest pendulum run, case
  `track_preview` (job 61820301), plot for plot.
- Commit: a8ff782 with uncommitted changes (the restructuring itself)
- Jobs: src/job_pendulum.sh 62118090 (CPU debug QOS, one node)
- Command: `src/run_pendulum.py --cases track_preview`
- Output: results/runs/2026-11-27_pendulum_track_preview/, log results/logs/pendulum_mppi-62118090.out
- Status: done (COMPLETED). 3/3 figures byte-identical to the originals; every summary
  number identical except wall time.

## 2026-11-30 — bb_solver_diagnostics, bb_explorer_comparison (Berk–Breizman)
- Purpose: diagnostic plots of the theory-verified JAX BB solver; then a comparison of
  the explorer page's solver (run headless in Node) against it.
- Commits: c4146c6 (diagnostics); comparison with c4146c6 plus uncommitted scripts
- Jobs: CPU debug QOS, one node each: 62318815 (diagnostics), 62319437 (comparison);
  free-preset taper check run interactively (salloc, CPU debug, about 2 min)
- Output: results/runs/2026-11-30_bb_solver_diagnostics/,
  results/runs/2026-11-30_bb_explorer_comparison/ (analysis note in its README)
- Status: done. Explorer and JAX agree with linear theory to 0.1 % (γ_d = 0), and on
  113/120 regime cells. The collisionless ω_b drift is the untapered edge leak
  (drive_taper = 4 removes it).
