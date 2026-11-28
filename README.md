# diffpic-control

Model Predictive Path Integral (MPPI) control in JAX, validated on a torque-limited pendulum
and applied to suppressing the electrostatic two-stream instability in a 1D1V
particle-in-cell (PIC) plasma simulation.

**Status.** MPPI over per-mode *feedback gains* suppresses the two-stream instability for the
whole run (t = 0-20, in units of 1/omega_p) in every MPPI seed (6/6) and every plant initial
condition tested (7/7, including strong seeded perturbations), beating a hand-tuned
proportional feedback law in 11 of 12 distinct runs, always with less control energy. See [Results](#results)
and `archive/plots/1d1v/feedback_mppi/control_animation.mp4`.

---

## Contents

1. [Repository layout](#repository-layout)
2. [The MPPI controller](#the-mppi-controller)
3. [The PIC plant](#the-pic-plant)
4. [Actuators](#actuators)
5. [Costs](#costs)
6. [The working two-stream controller](#the-working-two-stream-controller)
7. [Results](#results)
8. [Pendulum testbed](#pendulum-testbed)
9. [Running on Perlmutter](#running-on-perlmutter)
10. [Tests](#tests)
11. [Lessons learned](#lessons-learned)
12. [Open issues and next steps](#open-issues-and-next-steps)

---

## Repository layout

The maintained code is in `src/`; everything runs from the repository root
(`python src/<script>.py`, `bash src/job_*.sh`).

| File (in `src/`) | Role |
|---|---|
| `mppi_optimizer.py` | Generic MPPI: sampling, temperature, update, receding-horizon loop, multi-GPU |
| `pic_control.py` | 1D/2D electrostatic PIC simulator (`PICSimulation`) and `ParticleSubsample` (reduced planner view) |
| `control.py` | Controllers: `TrajectoryControl`, `FourierModeActuator` (open-loop), `FeedbackModeActuator` (feedback gains) |
| `costs.py` | `ModeEnergyCost` (field energy in chosen Fourier modes), `FieldAmplitudeSigma` |
| `linear_theory.py` | Kinetic dispersion relation of the two-stream instability (unstable modes, growth rates) |
| `main_mppi.py` | PIC experiment driver: MPPI closed loop, uncontrolled baseline, diagnostics, plots |
| `animate_pic.py` | Side-by-side phase-space animation and snapshots (uncontrolled vs controlled) |
| `plot_ic_study.py` | Initial-condition study aggregation |
| `run_feedback_baseline.py` | Fixed proportional feedback baseline (controllability check) |
| `plot_pic_summary.py` | Cross-method summary figures |
| `pendulum.py` | Pendulum plant and cost, LQR and computed-torque baselines |
| `run_pendulum.py` | Pendulum validation cases and hyperparameter sweeps |
| `study_track.py` | Strong-motor reference-tracking study |
| `test_mppi.py`, `test_runs.py` | Test suites (23 MPPI-stack tests; 9 run-folder tests) |
| `runs.py` | Run folders `results/runs/<date>_<name>/` (see [Runs](#runs)) |
| `plotting.py`, `plot_style.py` | Plotting suite and shared style |
| `sim_config.py`, `sim_params.json` | Simulation configurations (`1d1v`, `2d2v`) |
| `job_mppi.sh`, `job_mppi_short.sh`, `job_pendulum.sh` | Slurm scripts (GPU production, GPU debug, CPU pendulum); run with `bash`, they submit themselves |

At the root: `site_config.sh`, `site.env.example` (site settings loader and template; the Slurm
account and mail address go in the untracked `site.env`), `environment.yaml` (conda env
`ctrl`), `docs/` (the guide, run log), `results/` (runs), `archive/`.

`archive/` holds what is not maintained: the earlier gradient-based / ROM code (partly
broken) and its notebooks, the figures made before the run folders (`archive/plots/`,
still used by the guide), and, local only, the old run data (`archive/results_old/`) and
Slurm logs (`archive/logs/`).

### Runs

Every experiment writes one folder `results/runs/<YYYY-MM-DD>_<name>/` (`src/runs.py`):

| Path | Content | In git |
|---|---|---|
| `README.md` | what the run is: `--description`, date, commit, Slurm job, command; summary appended | yes |
| `params.json` | every parameter | yes |
| `summary.json` | headline numbers | yes |
| `plots/` | every figure of the run | yes (not `*.mp4`) |
| `data/` | arrays (`*.npz`) | no |

A study over several runs (initial conditions, sweeps) is a run folder too. Slurm logs go
to `results/logs/` (not in git).

---

## The MPPI controller

`mppi_optimizer.MPPI` is a generic, JIT-compiled sampling-based MPC.

### Interfaces

```python
sim.step(x, n, u) -> x_next        # any pytree state; n = absolute step index
control(n, params) -> u            # open-loop: actuation for horizon step n
control(n, params, x) -> u         # feedback controllers (class attribute uses_state = True)
control.project(params) -> params  # idempotent projection onto a convex feasible set (a box)
control._params                    # (horizon, ...) per-step plan, or (1, ...) for a stationary policy
running_cost(sim, x_next, u, n_next) -> scalar
terminal_cost(sim, x_H, n_H) -> scalar
```

The cost of a parameter set from state `x0` at step `n0` is

    J = mean_{n < H} running_cost(x_{n+1}, u_n, n0+n+1)  +  terminal_cost(x_H, n0+H)

Note the running cost is a **mean** over the H stages, so `w_terminal = 1` weighs the
terminal state like H stages.

### One MPPI iteration (`mppi_iter`)

1. **Sample** `n_samples` perturbations `eps` of the parameters
   (`sample_noise`): Gaussian noise coloured along the time axis with spectrum
   `S(f) ~ f^-gamma` (`gamma = 0` white; larger = smoother), normalised so that the marginal
   standard deviation is exactly `sigma` for any `gamma`. Optional extras:
   * two-scale exploration: the last `small_frac * n_samples` samples use `sigma_small`
     (fine refinement) while the rest use `sigma` (large moves);
   * state-dependent exploration: both scales multiplied by `sigma_fn(x0)`.
   Sample 0 is always the unperturbed nominal plan.
2. **Project** each sample `control.project(params + eps)` (box clip).
3. **Roll out** every sample from every initial state in the batch `x0s` and average the cost
   over the batch (multiple initial conditions, or a planner ensemble; see below).
4. **Temperature** (`ess_weights`): weights `w_i ~ exp(-(J_i - min J)/lambda)` with `lambda`
   found by bisection such that the effective sample size `1/sum w_i^2` equals
   `ess_frac * n_samples`. The weights are invariant to any affine rescaling of the cost, so
   no cost-scale-dependent temperature has to be tuned.
5. **Update**: the new plan is the weighted average of the projected samples (a convex
   combination of feasible points, hence feasible).
6. **Elitist acceptance** (`elitist=True`, default): evaluate the averaged plan (one extra
   rollout) and keep the cheapest of {averaged plan, best sample}. Because the nominal plan
   is sample 0, the plan's predicted cost never increases within a replan. Without this,
   MPPI is not a descent method: near the optimum the noisy average makes plans worse.

`plan` runs `n_iter` warm-started iterations.

### Receding horizon (`run` / `mpc_chunk`)

For each replan at absolute step `n_abs`:

1. the planner's view of each plant state is `observe(x)` (identity by default);
2. `plan(...)` optimises the parameters from those states;
3. the first `n_apply` actuations are applied to the **plant** (feedback controllers are
   evaluated on each plant state);
4. a per-step plan is shifted by `n_apply` (last entry repeated); a `stationary=True` policy
   is kept as is.

`run` executes this in jitted chunks of `chunk` replans (one compilation, progress logging and
checkpointing between chunks) and returns the recorded plant states (`record_fn`), applied
actuations, applied parameters and per-replan diagnostics (ESS, temperature, nominal /
predicted / mean costs, fraction of accepted averages, exploration scale). Optional
`warmup_plans` refine the plan at the initial state before the first action.

Other options:
* `plant=`: a different simulator for the real system (model mismatch studies).
* `freeze_cost_time=True`: the costs see the plan's start time for every stage, i.e. a
  time-varying reference is held constant over the horizon (no preview).
* `n_apply`: plant steps per replan.
* `mesh=`: shard the samples over devices with `jax.shard_map` (data parallel; replicated
  simulator and states). Results are identical to the single-device path.
* `sample_batch_size=`: evaluate samples in chunks with `lax.map` (memory).

### Planner view and planner ensemble

`pic_control.ParticleSubsample(planner, N_plant, ensemble=E)` is an `observe` map: the
planner state is every `stride`-th plant particle (positions, velocities and the plant's
accelerations, i.e. the true current force) with the density re-deposited by the planner.
With `ensemble=E > 1` it returns E planner states from *disjoint* particle subsets (offsets
0..E-1), i.e. independent shot-noise realisations; MPPI flattens them into the batch, so every
sample's cost is averaged over E realisations.

---

## The PIC plant

`pic_control.PICSimulation`: electrostatic, periodic, normalised units
(`eps0 = m = q = 1`, `omega_p = 1`).

* **State** `x = (pos, vel, acc, rho)`; `pos, vel, acc` have shape `(N_particles, dim)`, `rho`
  is the number density on the mesh.
* **Step** (kick-drift-kick leapfrog): half kick with the stored acceleration, drift with
  periodic wrap, cloud-in-cell (CIC) deposition of `rho`, spectral Poisson solve with a
  neutralising background (`rho_charge = -q (rho - n0)`), CIC gather of the self-field plus
  the external field `u` on the mesh, half kick.
* **Initial state** (`create_y0`): two counter-streaming Maxwellian beams (`+-vb`, thermal
  spread `vth`), uniform positions plus an optional sinusoidal displacement
  `eps_pos * dx * sin(k x)` of mode `mode`; zero total momentum.
* **Diagnostics** (`with_history`): density, momentum and energy moments and the field for
  recorded particle histories, consumed by `plotting.make_plots`.

Configuration `1d1v` (`src/sim_params.json`): L = 10 pi, 400 cells, 100 000 particles, dt = 0.1,
vb = 2.4, vth = 0.5. `linear_theory.py` solves the kinetic dispersion relation: only
**m = 1 (growth rate 0.313)** and **m = 2 (0.224)** are linearly unstable, both purely
growing; m = 3, 4 grow only through nonlinear coupling.

---

## Actuators

All act through an external electric field on the mesh, added to the self-consistent field
at the particles.

* **`FourierModeActuator`** (open loop). Real coefficients `[Re, Im]` of modes 1..M per time
  step, box-bounded by `u_max`. `norm="amplitude"`: a coefficient pair (a, b) produces
  `a cos(kx) - b sin(kx)`, so `u_max` is a physical field amplitude per mode component
  (independent of the mesh); `norm="ortho"` is the original mesh-dependent normalisation.
* **`FeedbackModeActuator`** (feedback, `uses_state = True`). Measures the complex amplitude
  `a_m` of the self-field in modes m = 1..M from the state's density
  (`E_k = i q rho_k / (eps0 k)`) and applies

      c_m = clip(-G_m * a_m, +-u_max)   (Re and Im clipped separately),
      E_ext(x) = sum_m Re(c_m e^{i k_m x}).

  The parameters are the complex gains `G_m` (magnitude and phase), box-bounded by `g_max`.
  `G = 1` cancels the self-field in the actuated modes. `trajectory=1` gives constant gains
  (a stationary policy).

---

## Costs

`costs.ModeEnergyCost(sim, modes, control_weight, terminal_weight)`:

    W_M(rho) = (eps0/2) Vol * sum_{k in +-M} |E_k|^2 ,   E_k = q rho_k / (eps0 |k|)

i.e. the electrostatic field energy in the selected Fourier modes (exactly equal to
`(eps0/2) int E^2 dx` when all modes are selected), plus `control_weight` times the external
field energy `(eps0/2) int E_ext^2 dx`; the terminal cost is `terminal_weight * W_M`.
Default modes 1-4 (the unstable pair and their first nonlinear harmonics), control weight
0.05, terminal weight 1.

`costs.FieldAmplitudeSigma`: state-dependent exploration scale proportional to the current
cost-mode field amplitude (used in some open-loop experiments).

---

## The working two-stream controller

```bash
python src/main_mppi.py --feedback --stationary-gains --horizon-time 20 --n-samples 1024 \
    --sigma-gain 0.5 --sigma-small 0.1 --warmup-plans 10 --gain-init 0 --planner-ensemble 4
```

(`bash src/job_mppi.sh` runs exactly this on a full GPU node and renders the animation.)

| Ingredient | Setting | Why it is needed |
|---|---|---|
| Feedback parameterisation | complex gain per mode 1-4 | Suppression needs a response to the field as it develops; open-loop amplitude plans cannot express that (best open-loop result: 40x worse) |
| Stationary gains | one constant gain set, kept between replans | 8 parameters instead of 400; a feedback *policy* rather than a sequence |
| Long horizon | 20 time units (200 steps) | The instability grows from noise level with e-folding time ~3.2; the payoff of suppression appears only after several e-folds. Over 5 units weaker gains *look* better than G = 1, over 20 units G = 1 is 100x better |
| Planner ensemble | 4 disjoint 20k-particle subsets of the plant | PIC over 20 units is chaotic; scoring samples on one noise realisation selects gains that merely exploit it |
| Wide two-scale exploration | sigma 0.5 / 0.1 in gain units, 10 warm-up plans | Narrow exploration from G = 0 converges to poor local optima (e.g. amplifying phase); only safe together with the ensemble |
| Elitist acceptance | on | Plans never get worse within a replan |

The planner uses 20 000 particles (every 5th plant particle), the plant 100 000; MPPI samples
are sharded over 4 A100 GPUs; cost ~1.9 s per replan, ~7 min of control for t = 20.
Learned gains: |G_1| ~ 0.9 and |G_2| ~ 0.6-0.75 at zero phase (partial cancellation of the two
unstable modes); small, irrelevant gains on the stable modes 3-4.

---

## Results

Time-mean field energy in modes 1-4 over t = 0-20 (same initial state, `archive/plots/1d1v/feedback_mppi/`):

| Method | Runs at noise level | Time-mean energy |
|---|---|---|
| Uncontrolled | - | 2.05 |
| Open-loop MPPI (10 configurations) | 0/10 | 0.35-0.84 |
| Feedback MPPI, time-varying gains, 5-unit horizon | 0/5 | 0.8-1.3 |
| Feedback MPPI, constant gains, 20-unit horizon | 2/9 | 0.004 or ~1 (bimodal) |
| **Feedback MPPI, recommended configuration (6 MPPI seeds)** | **6/6** | **0.0044-0.0077** |
| Fixed proportional feedback, G = 1 | - | 0.0086 |

Across initial conditions: see [Initial-condition study](#initial-condition-study).

### Initial-condition study

Recommended configuration (MPPI seed 1) on 7 plant initial conditions: 4 particle-noise
realisations (the instability grows from noise) and 3 seeded sinusoidal displacements well
above the noise (`--eps-pos` in units of dx; 5 dx is a ~8 % density perturbation whose mode-1
field is close to the actuator's per-mode limit). Time-mean field energy in modes 1-4, peak
total field energy and mean external-field energy, t = 0-20
(`archive/plots/1d1v/ic_study/ic_study.json`, `energy_by_ic.png`):

| Initial condition | MPPI mean | G = 1 mean | Uncontrolled mean | MPPI peak | G = 1 peak | Uncontrolled peak | MPPI control energy | G = 1 control energy |
|---|---|---|---|---|---|---|---|---|
| noise, seed 42 (reference) | **0.0046** | 0.0086 | 2.05 | 0.019 | 0.018 | 13.1 | 0.0031 | 0.0086 |
| noise, seed 1 | **0.0083** | 0.0138 | 2.78 | 0.022 | 0.037 | 10.8 | 0.0062 | 0.0137 |
| noise, seed 2 | 0.0144 | **0.0131** | 2.97 | 0.031 | 0.024 | 13.3 | 0.0110 | 0.0131 |
| noise, seed 3 | **0.0087** | 0.0279 | 3.43 | 0.018 | 0.073 | 14.9 | 0.0065 | 0.0276 |
| mode 1, 2 dx | **0.031** | 0.087 | 4.16 | 0.25 | 0.25 | 14.6 | 0.022 | 0.088 |
| mode 2, 2 dx | **0.015** | 0.039 | 2.00 | 0.19 | 0.19 | 8.6 | 0.009 | 0.040 |
| mode 1, 5 dx (seed 7) | **0.138** | 0.551 | 5.01 | 1.30 | 1.29 | 13.8 | 0.119 | 0.556 |

The instability is suppressed in all 7 cases (time-mean energy 36-450x below uncontrolled;
the beams stay intact, see `phase_snapshots_*.png`). MPPI has a lower time-mean energy than
fixed G = 1 in 6/7 cases (up to 4x for the large perturbation) and uses less control energy
in all 7. For seeded perturbations the peak is the initial field (both controllers start
from the same state); MPPI then removes it faster. The reference-case run repeats MPPI seed 1
of the seed study (identical result, 0.0046). Animation of the reference case:
`archive/plots/1d1v/feedback_mppi/control_animation.mp4`.

---

## Pendulum testbed

`src/pendulum.py`, `src/run_pendulum.py`, `src/study_track.py`. Convention theta = 0 upright; RK4 with
zero-order-hold torque, optional friction, mass/length mismatch and disturbance. Cases:

| Case | Task | Outcome |
|---|---|---|
| `stabilize` | recover upright from pi/6, \|u\| <= 8 | matches LQR (settles 0.85 s vs 0.75 s) |
| `swingup`, `swingup_angle` | swing up with \|u\| <= 3 < mgL | upright in 5.8 s / 6.65 s (energy-pumping baseline: 3.9 s) |
| `track` | square-wave reference, \|u\| <= 40, no preview | matches an exact-model computed-torque tracker (rise 0.53 s vs 0.56 s, all switches settled) |
| `track_preview` | same, 0.5 s preview | 3x lower tracking cost than computed torque (anticipates switches) |
| `track_weak` | tracking with \|u\| <= 3 | limited by swing-up time; beats an energy+LQR baseline on its cost |
| `mismatch` | swing-up with plant != model | succeeds (15.5 s) |

Sweeps (`archive/plots/pendulum/sweep/`): noise colour `gamma` is the decisive hyperparameter (white
noise fails); gamma >= 3 with ESS/N = 0.1 succeeds in 5/5 seeds.

---

## Running on Perlmutter

**Site settings (once per machine).** The job scripts need your Slurm account, which the
repository does not record. Copy the template and fill it in:

```bash
cp site.env.example site.env     # SLURM_ACCOUNT (required), SLURM_MAIL_USER (optional)
```

`site.env` is git-ignored. `site_config.sh` reads it; an environment variable of the same
name overrides the file. The job scripts are started with `bash` and submit themselves
with that account (inside an `salloc` allocation the same command runs the job body
directly):

```bash
module load conda && conda activate ctrl
bash src/job_mppi.sh [--name N --description "..."]  # recommended controller + animation (regular QOS, 4 GPUs)
bash src/job_mppi_short.sh <args>     # main_mppi.py in the GPU debug QOS (<= 30 min)
bash src/job_pendulum.sh              # tests + pendulum cases + sweeps (CPU debug QOS)
bash src/job_pendulum.sh --cases track_preview   # only these pendulum cases
python src/animate_pic.py results/runs/<run> [--stills-only]   # needs a run with --save-phase N
python src/run_feedback_baseline.py --gains 0.5,1,2
```

`main_mppi.py` writes its run folder (`--name`, `--description`): `README.md`,
`params.json`, `summary.json`; `plots/energy_comparison.png`, `mppi_diagnostics.png`,
`feedback_gains.png` (feedback), the `plotting.make_plots` suites `plots/mppi/` and
`plots/uncontrolled/`, `phase_snapshots.png` (`--snapshots`) and `control_animation.mp4`
(`--video`); `data/results.npz`, `checkpoint.npz` (per chunk), `phase.npz`
(`--save-phase`). Main options:
`--feedback --stationary-gains --gain-init --gain-max --sigma-gain`, `--horizon-time`,
`--n-samples --n-iter --ess-frac --gamma --sigma --sigma-small --small-frac`,
`--planner-particles --planner-ensemble`, `--u-max --actuator-norm --n-modes --cost-modes
--control-weight --terminal-weight`, `--seed --eps-pos --pert-mode` (initial condition),
`--mppi-seed`, `--save-phase`, `--no-elitist`, `--x64`.

Notes: float32 by default (`--x64` for float64); XLA's BFC allocator with a large
preallocated pool; the conda environment's ffmpeg (with libx264) is needed for animations.

---

## Tests

`python src/test_runs.py` (run folders; no JAX, login node, seconds).

`python src/test_mppi.py` (runs on CPU and emulates 4 devices for the sharded path): coloured
noise statistics, ESS bisection and affine invariance, projection/feasibility, multiple
initial conditions, absolute-time costs, open-loop replay reproducing the closed loop,
`n_apply` shifting, actuators (DC, amplitude norm, projection, feedback measurement and
cancellation, complex gains, clipping), field-energy cost vs Poisson energy, particle sorting,
sharded vs unsharded agreement (with and without elitism), elitist monotonicity, frozen cost
time, planner subsampling and ensembles, stationary policies.

---

## Lessons learned

* **Horizon vs payoff time.** If the benefit of an action appears later than the horizon,
  MPPI optimises the wrong thing. Here, suppressing an instability that starts at noise
  level only pays off after several e-folding times.
* **Parameterise the policy, not just the actuation.** Feedback gains (8 numbers) succeed
  where open-loop amplitude sequences (400 numbers) never do.
* **Chaotic rollouts need averaged costs.** Selecting the best of many samples on one
  realisation of a chaotic system overfits that realisation.
* **Plain MPPI is not a descent method.** The ESS-normalised average adds about
  `sigma/sqrt(ESS)` of noise per iteration; elitist acceptance fixes this.
* **Noise colour matters** (pendulum): independent per-step noise rarely produces coherent
  manoeuvres.
* **Terminal-cost weight.** With a mean running cost, `w_terminal = 5` weighs the terminal
  state like 100 stages; with a time-varying reference this causes premature departures.

## Open issues and next steps

* Observation model: the controller measures the field from the exact plant state; use
  noisy or coarse moment measurements.
* Cost: the planner ensemble multiplies the cost by its size; cheaper alternatives
  (common random numbers across replans, smaller ensembles with more particles).
* 2D2V: `FeedbackModeActuator` is 1D only.
* Fine regulation in the pendulum hold (~3e-3 rad with jitter): slew-rate penalty or plan
  smoothing.
