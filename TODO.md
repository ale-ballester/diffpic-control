# TODO

Pending work, in no particular order. Each item says what and why; plan it (CLAUDE.md "How we work") before starting. Remove an item when it is done and record the outcome in `docs/decisions.md` or `docs/run_log.md`.

## Research (from the guide's "Open issues and next steps")

- **Observation model**: the controller measures the field from the exact plant state; test noisy or coarse moment measurements.
- **Cost of the planner ensemble**: the 4-subset ensemble multiplies the planning cost by 4; try common random numbers across replans, or fewer, larger subsets.
- **2D2V**: `FeedbackModeActuator` is 1D only.
- **Pendulum hold precision** (~3e-3 rad with chatter): slew-rate penalty or plan smoothing.
- **Reliability and robustness**: more plant initial conditions; model mismatch between planner and plant (the `plant=` option exists).

## Code and infrastructure

- **Sensitive data in tracked files**: `job_mppi.sh`, `job_mppi_short.sh` and `job_pendulum.sh` contain the Slurm account and `job_mppi.sh` a mail address; `origin/main` also has absolute home paths (old job scripts, `slurm-52363629.out`). Decide whether to move site values to an untracked `site.env` (as in grid-interlacing) and whether the history needs attention. Do not rewrite history without a decision.
- **Regression reference**: there is no bit-identical or short-run reference for the PIC/MPPI path. Consider a CPU script that runs a small fixed problem (`_small_pic`-sized, fixed keys, `JAX_PLATFORMS=cpu`, x64) and compares a checksum or a few `summary.json` numbers with a stored reference.
- **Test runner**: `test_mppi.py` always runs all tests; a name filter (`python test_mppi.py <substring>`) would make the TDD red/green loop cheaper.
- **Plot style**: several scripts hard-code font sizes, line widths and colours; `plotting.py` does not use `plot_style.py`; `plot_pic_summary.py` draws the G = 1 feedback baseline with `ENTITY["Computed torque"]` (needs its own `ENTITY` entry).
- **Repository clutter**: tracked `slurm-*.out`, `.DS_Store` files and root-level `phase_*.png` from the legacy work (`.gitignore` already ignores new `slurm-*.out`).
