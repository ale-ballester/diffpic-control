# TODO

Pending work, in no particular order. Each item says what and why; plan it (CLAUDE.md "How we work") before starting. Remove an item when it is done and record the outcome in `docs/decisions.md` or `docs/run_log.md`.

## Research (from the guide's "Open issues and next steps")

- **Observation model**: the controller measures the field from the exact plant state; test noisy or coarse moment measurements.
- **Cost of the planner ensemble**: the 4-subset ensemble multiplies the planning cost by 4; try common random numbers across replans, or fewer, larger subsets.
- **2D2V**: `FeedbackModeActuator` is 1D only.
- **Pendulum hold precision** (~3e-3 rad with chatter): slew-rate penalty or plan smoothing.
- **Reliability and robustness**: more plant initial conditions; model mismatch between planner and plant (the `plant=` option exists).

## Code and infrastructure

- **Sensitive data in git history**: the account and mail address now live in the untracked `site.env`, but earlier commits (including `origin/main`) still contain them in the job scripts, plus absolute home paths (old job scripts, `slurm-52363629.out`) and two author lines with Perlmutter host names. Decide whether the history needs attention (it is already on GitHub, so treat the values as disclosed either way). Do not rewrite history without a decision.
- **`slurm-52363629.out`** (tracked) contains absolute home paths; remove it from the tree.
- **Regression reference**: there is no bit-identical or short-run reference for the PIC/MPPI path. Consider a CPU script that runs a small fixed problem (`_small_pic`-sized, fixed keys, `JAX_PLATFORMS=cpu`, x64) and compares a checksum or a few `summary.json` numbers with a stored reference.
- **Test runner**: `test_mppi.py` always runs all tests; a name filter (`python test_mppi.py <substring>`) would make the TDD red/green loop cheaper.
- **Plot style**: several scripts hard-code font sizes, line widths and colours; `plotting.py` does not use `plot_style.py`; `plot_pic_summary.py` draws the G = 1 feedback baseline with `ENTITY["Computed torque"]` (needs its own `ENTITY` entry).
- **Repository clutter**: tracked `slurm-*.out`, `.DS_Store` files and root-level `phase_*.png` from the legacy work (`.gitignore` already ignores new `slurm-*.out`).
