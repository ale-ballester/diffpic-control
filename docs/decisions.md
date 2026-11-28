# Design decisions

One dated entry per non-obvious decision: what, why, alternatives rejected.

## 2026-11-27 — Code in `src/`, outputs in run folders, the rest in `archive/`

**What.** The maintained code moved to `src/` (run from the repository root as
`python src/<script>.py`, `bash src/job_*.sh`). Every experiment writes exactly one run
folder `results/runs/<YYYY-MM-DD>_<name>/` through `src/runs.py` (`create_run`):
`README.md` (description, date, commit, Slurm job, command; summary appended),
`params.json`, `summary.json`, `plots/`, `data/`. Git tracks everything in a run folder
except `data/` and `*.mp4`. Slurm logs go to `results/logs/` (not tracked). The legacy
code, notebooks, the old `plots/` (tracked) and, locally, the old `results/` and `logs/`
moved to `archive/`. The simulation configuration file was renamed `sim_params.json`.

**Why.** Before, outputs were split between `results/` (data, untracked), `plots/`
(curated copies, tracked) and `logs/`, and a run's parameters lived in a `config.json`
nobody was required to write or describe. Many old runs could only be understood from the
session that made them. One folder per run, with a description written at start-up and
the parameters next to the figures, makes every figure traceable to its parameters, code
version and job.

**Alternatives rejected.**
- *Track run data too*: `results.npz` and `phase.npz` are several MB per PIC run; the
  repository would grow quickly. The light files (README, params, summary, plots) are
  enough to read a run; the data can be regenerated from `params.json`.
- *Ignore `results/` entirely, copy guide figures to `docs/figures/`*: keeps two homes for
  figures, which is what the old `plots/` folder was.
- *Migrate every old run into `results/runs/`*: the old runs have no descriptions; inventing
  them from logs would put guesses into the record. They stay in `archive/` as they were.
- *Keep the name `params.json` for the simulation configurations*: it would clash with
  each run's `params.json`.

**Details.** `create_run` refuses an existing folder (a run never mixes files with an
older one); studies whose parts run as separate processes (sweeps, the tracking study)
pass `exist_ok=True`, and the first process writes the README and `params.json`. The run
README records the script path relative to the working directory, never an absolute path.
The aggregation scripts `plot_ic_study.py` and `plot_pic_summary.py` read member runs in
either layout (`data/<file>` or the archived flat layout), so the archived studies can be
re-plotted into new study folders.

**Verification.** `src/test_runs.py` (9 tests). `plot_ic_study.py` on the archived study
reproduced `energy_by_ic.png` byte for byte. The latest pendulum run (`track_preview`)
was regenerated with byte-identical figures. The latest PIC MPPI run (`ic_m2_eps2`)
reproduced to float32 round-off only: PIC runs on the GPU are not bit-reproducible
(scatter-add deposit with atomic adds; two old runs with the same physics differ at the
same level), while the new plotting code reproduces its figures byte for byte from the
original data (`docs/run_log.md`, 2026-11-27).
