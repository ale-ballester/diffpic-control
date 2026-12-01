# TODO

Pending work, in no particular order. Each item says what and why; plan it (CLAUDE.md "How we work") before starting. Remove an item when it is done and record the outcome in `docs/decisions.md` or `docs/run_log.md`.

## Research (from the guide's "Open issues and next steps")

- **Observation model**: the controller measures the field from the exact plant state; test noisy or coarse moment measurements.
- **Cost of the planner ensemble**: the 4-subset ensemble multiplies the planning cost by 4; try common random numbers across replans, or fewer, larger subsets.
- **2D2V**: `FeedbackModeActuator` is 1D only.
- **Pendulum hold precision** (~3e-3 rad with chatter): slew-rate penalty or plan smoothing.
- **Reliability and robustness**: more plant initial conditions; model mismatch between planner and plant (the `plant=` option exists).

## Berk–Breizman

- **Marker simulation in the explorer**: add the minimal single-wave particle model of `docs/berk_breizman_from_vlasov.tex` (Section "A minimal simulation": N markers, one complex amplitude, Krook/diffusion collisions) to `docs/berk_breizman_explorer.html`, with phase-space scatter (the trapping "eye"), |A(t)| on a log scale, and a spectrogram; sliders for γ_d/γ_L, ν_eff (Krook or diffusion), N and dt; presets for the notes' three experiments (collisionless ω_b ≈ 3.2 γ_L; steady → periodic → chaotic → chirping sweep; ω_b ≈ 1.2 ν_eff (γ_L/γ_d)^{1/3}). Why: a particle view next to the explorer's grid solver shows the same physics from the marker side (the side a PIC code sees) and lets a reader run the notes' experiments without writing code.

## Code and infrastructure

- **Sensitive data in git history**: the account and mail address now live in the untracked `site.env`, but earlier commits (including `origin/main`) still contain them in the job scripts, plus absolute home paths (old job scripts, `slurm-52363629.out`) and two author lines with Perlmutter host names. Decide whether the history needs attention (it is already on GitHub, so treat the values as disclosed either way). Do not rewrite history without a decision.
- **Regression reference**: there is no bit-identical or short-run reference for the PIC/MPPI path, and GPU PIC runs cannot give one (atomic scatter-add in the deposit; runs differ at float32 round-off). Consider a CPU script that runs a small fixed problem (`_small_pic`-sized, fixed keys, `JAX_PLATFORMS=cpu`, x64) and compares a checksum or a few `summary.json` numbers with a stored reference.
- **Test runner**: `src/test_mppi.py` always runs all tests; a name filter (`python src/test_mppi.py <substring>`) would make the TDD red/green loop cheaper.
- **`environment.yaml` is out of date**: it pins `jax==0.8.2` (and is a macOS export); the `ctrl` environment on Perlmutter has jax/jaxlib/jax_cuda13 0.10.0. Re-export it from Perlmutter.
- **Plot style**: several scripts hard-code font sizes, line widths and colours; `plotting.py` does not use `plot_style.py`; `plot_pic_summary.py` draws the G = 1 feedback baseline with `ENTITY["Computed torque"]` (needs its own `ENTITY` entry).
- **Guide figures from the archive**: the guide still includes figures from `archive/plots/` (made before the run folders). Regenerate them into run folders (e.g. `src/plot_ic_study.py` and `src/plot_pic_summary.py` read the archived runs and write study run folders; `energy_by_ic.png` reproduces byte for byte) and point the guide there.
- **Old runs are local only**: `archive/results_old/` (569 MB) and `archive/logs/` are git-ignored; copy them somewhere durable (CFS) if they matter, since nothing else holds the raw data behind the README/guide numbers.
