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

## 2026-11-30 — Berk–Breizman solver: theory-verified, drive source tapered at the velocity edges

**What.** `src/berk_breizman.py` is a JAX solver of the 1D Berk–Breizman model, written
and verified against theory (truncated-grid dispersion relation, drive scaling, trapping
saturation, momentum–wave budget, phase rotation, clump frequency shift, second order in
dt), not against `docs/berk_breizman_explorer.html`. Step: symmetric Strang
C W X U X W C (Krook × Crank–Nicolson collisions, exact wave sub-step, exact spectral
ξ-streaming as explicit real DFTs, cubic-spline semi-Lagrangian u-shift with the drive
source). New option `BerkBreizman(drive_taper=a)`: the source −sE is multiplied by a window
`drive_window` (1 inside |u| ≤ L − a, cos² to 0 at ±L) and applied exactly along the
characteristics of the u-shift as −s[W(u) − W(u − Eτ)], W = `drive_window_integral`.
Default a = 0 keeps the untapered step bit for bit. Evidence:
`results/runs/2026-11-30_bb_solver_diagnostics`.

**Why.** With an untapered source the momentum–wave budget does not close: particles at
the Dirichlet edges u = ±L carry a driven response ~|A|/L, oscillate across the edge and
are replaced by zeros; each carries momentum ~L, so the leak ~s|A|² does not shrink with L
(defect levels off at ~2–3 % of the exchanged momentum as dt → 0). Tapering removes it.
Applying the tapered source as −s w(u)Eτ after the shift is first order in dt wherever w
varies (momentum P was 19 % off at dt = 0.04); the exact characteristic integral restores
second order (budget defect 1e-3 at dt = 0.04, falling as dt²). This matters for the
control objective, which is built from the wave-driven flux in u.

**Rejected.** Testing the budget only up to a measured edge leak (keeps the artifact in
the model). Making the taper the default now (would change every untapered result without
a decision on the width; to settle in the regime scan). Lagrange interpolation and a
diffusion floor as in the explorer (not needed for stability; they add damping).
`jnp.fft` for the ξ-streaming (XLA CPU FFT rejects the array layouts of this step).

## 2026-11-30 — Explorer: 3D cylinder/torus views of the toroidicity gap, hand-rolled on canvas

**What.** `docs/berk_breizman_explorer.html` gained a section after the machine view: a
periodic cylinder and a torus (the q = 3/2 surface, n = 1) with one shared, draggable
camera, a field line and a bead moving along it; colour by |B| or by the two standing
waves A = e^{imθ}+e^{i(m+1)θ} (energy at weak B) and B = e^{imθ}−e^{i(m+1)θ} (energy at
strong B); |B| along the field line; and the continuum with the gap, all driven by one
ε = r/R₀ slider. It is the interactive version of primer Figs. 2 and 3; the gap model is
the primer's coupled-oscillator formula, half-width 0.24 ε (illustrative, matches the
primer figure at ε = 0.25).

**Why.** The gap is the reason the BB model can assume a fixed ω₀, and it is easier to see
than to read: the Bragg picture (wavelength 2L at the crossing, |B| period L, A and B
locked to weak and strong field) only clicks when the bead, the |B| trace and the
standing-wave energy move together.

**Alternatives rejected.**
- *three.js (or another WebGL library)*: the page is self-contained with no script
  dependency besides MathJax; ~3k shaded quads in painter's order on canvas 2D run at
  frame rate, and match the primer's TikZ construction (front faces, depth-sorted, the
  field line with a small depth bias).
- *Plotly 3D surfaces*: heavy, and its styling would clash with the instrument panels.
- *Animating the frequency splitting visually only*: the drift between cylinder (ω₀) and
  torus (ω₀ ∓ δ) is shown, but the numbers are also read out, since an 18 % rate
  difference is hard to judge by eye.
