---
name: analyze-run
description: Analyze a finished diffpic-control run or study - job status, MPPI diagnostics (ESS, accepted averages, predicted cost, time per replan), field and control energies against the uncontrolled run and the baselines, learned gains, plots - and write a summary in docs/runs/. Use whenever the user asks how a run went, what the results show, whether a job finished, or to summarize or compare runs.
---

# Analyze a run

Input: a run folder `results/runs/<date>_<name>/` (a single run or a study), a job ID,
or "the latest" (take it from `docs/run_log.md`, or the newest folder in `results/runs/`).
Runs from before 2026-11-27 are in `archive/results_old/` in the old layout (everything
in one folder, `config.json` instead of `params.json`).

A run folder holds `README.md` (description, date, commit, Slurm job, command, summary),
`params.json`, `summary.json`, `plots/` and `data/` (`src/runs.py`).

For a study with many runs or long logs, use a subagent to read them, so the main
conversation stays short. Bring back numbers and short excerpts, not whole files. The
subagent only reads; the report itself (step 5) is written by the main session.

## 1. Status

`sacct -j <id> --format=JobID,State,Elapsed,ExitCode` for the jobs in the run log entry.
Read the run's `README.md` first (what it is for, commit, job). Then the Slurm log
`results/logs/<job name>-<job id>.out`: the progress lines
`[MPPI] replans  k/N ... ESS ... cost_pred ...`, the final `MPC wall time`, the printed
summary, and any traceback or out-of-memory error. Read `params.json` for the full
option set and note every option that differs from the recommended configuration
(`src/job_mppi.sh`).

## 2. MPPI behavior (from `summary.json`, `data/results.npz`, `plots/mppi_diagnostics.png`)

- Time per replan (`s_per_replan`) and total MPC wall time.
- Mean ESS (`ess_mean`) against the target `ess_frac * n_samples`.
- Fraction of replans whose averaged plan was accepted (`frac_accepted_avg`, elitist).
- Predicted cost over the run (`cost_pred` in the log): steady, growing, or jumps.
- Feedback runs: learned gains |G_m| and arg G_m per mode (`plots/feedback_gains.png`,
  applied parameters in `data/results.npz`), against the known solution |G_1| ≈ 0.9,
  |G_2| ≈ 0.6–0.75 at zero phase.

## 3. Physics and cost

- Field energy in the cost modes: time mean (`W_cost_modes_mean`), final, and peak total
  field energy (`W_field_max`), MPPI vs uncontrolled from the same initial state.
- Control energy (`W_ext_mean`, `max_abs_E_ext`) against the actuator limit `u_max`.
- Comparison with the fixed feedback baseline (`src/run_feedback_baseline.py`, G = 1) for
  the same plant seed, and with the README/guide Results tables. Spread over MPPI seeds
  or initial conditions when the study has several.
- Whether the beams stay intact (`plots/phase_snapshots.png`, the `plots/mppi/` suite).
- Pendulum runs: the case metrics in the run's `summary.json` against the baselines
  (LQR, computed torque, energy pumping).

List the figure paths. New figures for the analysis follow the `/plot` skill (most are
diagnostics).

## 4. Cross-check

Every number you report comes from a file (`summary.json`, `params.json`, a log line).
If two sources disagree (log vs `summary.json`), say so.

## 5. Write `docs/runs/<run>.md`

Relative to the repository root. One file per run or study; if it exists, update it.
The run folder stays as the run wrote it, except one addition: append a short
`## Analysis` section to the run's `README.md` (2–3 sentences: outcome, and a pointer to
`docs/runs/<run>.md`), so the folder alone says what the run showed.

```markdown
# <run> — <plant/case>, <date>
Purpose: <from run log>. Commit: <hash>. Job(s): <ids>.
## Outcome (3–5 sentences)
## Configuration (only what differs from the recipe in src/job_mppi.sh)
## Results (table: method / seed / IC, time-mean mode energy, peak field energy, control energy, s per replan)
## MPPI diagnostics (ESS, accepted averages, gains)
## Observations and anomalies
## Figures (paths, one line each on what it shows)
## Open questions / next steps
```

Write it following `.claude/skills/sync-guide/writing-style.md`: the Outcome section
alone should tell a reader what happened; plain language; every number traceable to a
file. Separate observation (what the files show) from interpretation (why); mark
interpretations as such. Update the run's entry in `docs/run_log.md` to "analyzed".
