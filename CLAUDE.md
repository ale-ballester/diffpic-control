# diffpic-control: MPPI control of particle-in-cell plasmas

JAX/Equinox code that runs Model Predictive Path Integral (MPPI) control, validated on a
torque-limited pendulum and applied to suppressing the electrostatic two-stream
instability in a 1D1V particle-in-cell (PIC) simulation. The working controller is MPPI
over constant per-mode complex *feedback gains* with a 20-unit horizon and a 4-subset
planner ensemble (the recipe in `src/job_mppi.sh`).

**The source of truth for the algorithm and code layout is `docs/diffpic_control.tex`**
(PDF next to it). Before changing anything, read the relevant section. The table
"Where to look" (`tab:where`, Code map section) maps tasks to files and functions;
Appendix A lists every `main_mppi.py` option, Appendix B the `MPPI` constructor. Don't
re-derive what the guide already explains. `README.md` carries the same material in
short form; keep both in step.

## Repository layout (root: ~/diffpic/diffpic-control)

Everything runs from the repository root (`python src/<script>.py`, `bash src/job_*.sh`).

- `src/` — the maintained code:
  - `mppi_optimizer.py` — generic MPPI (`MPPI`: sampling, ESS temperature, update,
    elitist acceptance, receding-horizon `run`/`mpc_chunk`, multi-GPU `shard_map`). It
    imports no plant; plants, controllers and costs plug in through small interfaces
    (guide, Interfaces section).
  - `pic_control.py` — PIC plant (`PICSimulation`) and the planner view
    (`ParticleSubsample`). `control.py` — controllers (`FeedbackModeActuator`,
    `FourierModeActuator`, `TrajectoryControl`). `costs.py` — `ModeEnergyCost`,
    `FieldAmplitudeSigma`. `linear_theory.py` — two-stream dispersion relation.
  - Drivers: `main_mppi.py` (PIC experiments), `run_feedback_baseline.py`,
    `animate_pic.py`; pendulum: `pendulum.py`, `run_pendulum.py`, `study_track.py`;
    studies over earlier runs: `plot_ic_study.py`, `plot_pic_summary.py`.
  - `runs.py` — run folders (`create_run`, `open_run`, `Run`); every driver writes its
    outputs through it.
  - `sim_params.json`, `sim_config.py` (`load_config`) — simulation configurations
    (`1d1v`, `2d2v`).
  - `test_mppi.py` (MPPI stack, needs JAX), `test_runs.py` (run folders, no JAX) — custom
    runner, `@test` decorator, PASS/FAIL per test.
  - `plotting.py` (plot suite of one PIC run), `plot_style.py` (the one source of plot
    colours and rcParams).
  - `job_mppi.sh`, `job_mppi_short.sh`, `job_pendulum.sh` — Slurm scripts (start with
    `bash src/job_*.sh`, they submit themselves).
- `results/runs/<YYYY-MM-DD>_<name>/` — **one folder per run or study** (see "Runs"
  below). `results/logs/` — Slurm logs `<job name>-<job id>.out` (git-ignored).
- `site_config.sh` loads `site.env` (untracked: Slurm account, mail address; template
  `site.env.example`). `environment.yaml` — conda environment `ctrl`.
- `docs/` — the guide (`diffpic_control.tex`, `make -C docs`), `run_log.md` (one entry
  per submitted job), `decisions.md` (design decisions), and, created when first needed,
  `runs/` (analysis write-ups), `briefs/`. Berk–Breizman work: `berk_breizman_primer.tex`
  (background: physics, diagnostics, actuators, observers; built by the same `make`),
  `berk_breizman_from_vlasov.tex` (derivation notes: Vlasov–Poisson → Landau rate → trapping →
  BB model → cubic equation, minimal simulation, map to the primer's normalised model; same
  `make`) and `berk_breizman_explorer.html` (interactive 1D BB model the JAX solver is ported from).
- `TODO.md` — pending items. Read it at the start of a session; when an item is done,
  remove it and record the outcome in `docs/decisions.md` or `docs/run_log.md`.
- `archive/` — **not maintained, do not extend or import from `src/`**: the legacy
  gradient-based / ROM code and notebooks, `plots/` (tracked figures from before the
  run folders, still included by the guide), and, local only (git-ignored),
  `results_old/` (old run data) and `logs/`. No new Jupyter notebooks: experiments are
  scripts run on compute nodes that save their plots.

## Runs

Every experiment writes exactly one run folder `results/runs/<YYYY-MM-DD>_<name>/`,
created by `runs.create_run(name, params, description)`; never write outputs anywhere
else, and never into an existing run folder (`create_run` refuses; studies whose parts run
as separate processes pass `exist_ok=True`).

| Path | Content | In git |
|---|---|---|
| `README.md` | what the run is: the `--description`, date, commit, Slurm job, command; the summary is appended at the end | yes |
| `params.json` | every parameter of the run | yes |
| `summary.json` | headline numbers | yes |
| `plots/` | every figure the run makes | yes (`*.mp4` no) |
| `data/` | arrays (`*.npz`) | no |

- Give every submitted run a meaningful `--name` and a one-sentence `--description` (the
  why, not the flags; the flags are in `params.json`).
- A study combining several runs (IC study, sweep, method summary) is a run folder too;
  its `params.json` names the member runs or swept values.
- Analysis write-ups go to `docs/runs/<run>.md` (`/analyze-run`), not into the run folder,
  except a short "Analysis" note appended to the run's README.

## How we work

1. **Always propose a plan before implementing.** State the goal, files and functions
   to touch, the design, the tests that define "done" (proposed by the `test-writer`
   agent for any change in behavior), and any effect on the guide. Wait for my
   approval. Small, obvious fixes (a typo, a one-line bug) can skip this; say so.
2. **Test first (TDD).** Once the plan is approved, the `test-writer` agent writes the
   approved tests in `src/test_mppi.py` (or `src/test_runs.py`) and runs them; confirm
   they fail for the intended reason (red). Then implement until they pass (green), and
   only then tidy up. A bug
   fix starts with a test that reproduces the bug; a pure refactor with tests that pass
   before and after. Documentation and script-only changes need no new tests.
3. Keep changes scoped to the task. If you see something worth refactoring outside
   the scope, mention it; don't do it.
4. Verify before calling something done: `python -m py_compile` on touched files, then
   the relevant level of `/regression-test` (always the full test suite after any
   change to `mppi_optimizer.py`, `pic_control.py`, `control.py`, `costs.py` or
   `runs.py`).
5. Suggest a git commit at each working checkpoint with a clear message. Never push,
   rebase or rewrite history without asking (I push from VS Code).
6. When code behavior, CLI options, defaults, file locations or outputs change, update
   the guide and README in the same task (`/sync-guide`).
7. Record non-obvious design decisions (what, why, alternatives rejected) in
   `docs/decisions.md`, one dated entry each.
8. When I correct you on something that will come up again, or a workflow changes,
   propose a specific edit to CLAUDE.md, a skill in .claude/skills/, or an agent in
   .claude/agents/. Don't edit these files without my approval.

## Design principles

The code must be understandable and maintainable by humans, with a natural flow of
ideas from top to bottom.

- Small, composable `eqx.Module`s with one responsibility each (simulator, controller,
  cost, planner view), connected by the interfaces in the guide: `step(x, n, u)`,
  `control(n, params[, x])`, `control.project`, `running_cost`, `terminal_cost`,
  `observe`. Prefer composition; new behavior is a new plug-in, not a flag inside
  `MPPI`, unless it is part of the MPPI algorithm itself.
- `mppi_optimizer.py` stays generic: it never imports a plant, controller or cost.
- Abstraction must earn its place: introduce it to remove real duplication or to name
  a real concept, not for hypothetical future use.
- Names follow the guide's vocabulary (replan, horizon, nominal plan, elitist
  acceptance, ESS, planner view, planner ensemble, stationary gains, cost modes), so
  code and documentation read alike.
- Functions do one thing and are short enough to read at once. Comments explain *why*
  and cite the guide section; the code itself shows *what*.
- JAX idioms: pure functions, no Python side effects inside jitted code, explicit PRNG
  key splitting (never reuse a key), non-array configuration as
  `eqx.field(static=True)`, batch axes explicit (samples × initial states × ensemble).
- Write code that can be tested: logic that can stand alone (noise, weights, projection,
  measurement, costs) belongs in small functions a test can call. If testing a
  behavior needs code split out beyond the task's scope, propose it; don't do it.

## Invariants: do not break these

- **Sharded = unsharded.** Results with `mesh=` (samples sharded over devices) equal the
  single-device path, with and without elitism (test `sharded_costs_match_unsharded`).
- **Sample 0 is the unperturbed nominal plan**, and with `elitist=True` (the default) the
  plan's predicted cost never increases within a replan.
- **Feasibility.** `control.project` is an idempotent projection onto a box; the update
  is a convex combination of projected samples, so every plan is feasible.
- **Temperature is scale-free.** `ess_weights` picks λ by bisection so that the ESS is
  `ess_frac * n_samples`; the weights are invariant to affine rescaling of the cost.
  Never add a cost-scale-dependent temperature.
- **Rollout cost** = mean of the running cost over the H stages + terminal cost (so
  `w_terminal = 1` weighs the terminal state like H stages).
- **Plant vs planner.** The planner sees only `observe(x)`; feedback controllers are
  evaluated on the *plant* state when applied.
- **Headline results.** The numbers in the README/guide Results tables come from the
  commands in `src/job_mppi.sh` and the IC study. If a change alters what those commands
  produce (beyond float32 round-off: PIC runs on the GPU are not bit-reproducible, the
  deposit is an atomic scatter-add), stop and tell me. The argparse
  defaults of `main_mppi.py` are *not* the recommended configuration; `src/job_mppi.sh`
  is.
- Normalised units `eps0 = m = q = 1`, `omega_p = 1`; times in 1/omega_p. float32 by
  default (`--x64` for float64); the tests enable x64.
- **Honest comparisons.** MPPI and baselines start from the same plant state (same
  `--seed`); report control energy alongside field energy.

## NERSC (Perlmutter) and Slurm

- Environment: `module load conda && conda activate ctrl`.
- Login nodes: editing, `py_compile`/import checks, plotting from saved results, the
  guide build, and diagnostics of a few seconds. Anything that runs MPPI or the PIC
  beyond that goes through Slurm: the job scripts, or `salloc` on the debug QOS. PIC
  runs use GPU nodes (`job_mppi.sh`, `job_mppi_short.sh`); the pendulum and the test
  suite use CPU nodes (`job_pendulum.sh`, `JAX_PLATFORMS=cpu`). `src/test_runs.py` and
  plotting from saved run data are fine on the login node.
- **Site settings** live in the untracked `site.env` at the repository root (template
  `site.env.example`): `SLURM_ACCOUNT` (required) and `SLURM_MAIL_USER` (optional).
  `site_config.sh` loads it; an environment variable of the same name wins. No script,
  doc or commit names the account or the mail address.
- Submit a job script with `bash src/<script> [extra flags]`, not `sbatch`: outside
  Slurm the script sources `site_config.sh` and submits itself (`submit_self`) with
  `--account` (and `--mail-user`) from `site.env`, from the repository root, so logs
  land in `results/logs/`. Inside an `salloc` allocation (`SLURM_JOB_ID` set) the same
  command runs the body directly. A new job script copies this guard (with
  `$(dirname "$0")/../site_config.sh`), and the constraint, QOS and `srun` settings of
  the closest existing script.
- **Ask me before submitting any job**, and say what it runs and roughly how many
  node-hours it uses (a GPU node is charged whole in the regular QOS). Never cancel jobs
  you didn't submit in this session.
- **No sensitive data in anything new that is committed or pushed.** Before every commit,
  check the staged diff, including generated files (the guide PDF, run folders:
  `README.md`, `params.json`, `summary.json`), for:
  account or allocation names, user names and e-mail addresses (other than the git
  author line), absolute personal paths (use `$HOME`, `$PSCRATCH`, relative paths),
  host names, tokens and keys, unpublished collaborator material. Site values go in
  `site.env`, never in a tracked file. Older commits (and `origin/main`) still contain
  the account, a mail address and home paths (TODO.md). If something sensitive is about
  to be committed, stop and tell me; never rewrite history without asking.
- Monitor with `squeue --me` and `sacct -j <id> --format=JobID,State,Elapsed,ExitCode`;
  logs in `results/logs/<job name>-<job id>.out`.

## Quick reference

- First time on a machine: `cp site.env.example site.env` and fill it in.
- Recommended PIC controller + animation: `bash src/job_mppi.sh [--name N --description D]
  [flags]` (regular QOS, one GPU node, ≤ 1 h; run folder `results/runs/<date>_pic_<jobid>/`
  unless `--name`).
- Quick GPU test: `bash src/job_mppi_short.sh --t-total 2 --no-anim` (debug QOS, ≤ 30 min).
- Pendulum: `bash src/job_pendulum.sh` (tests + all cases + sweeps) or
  `bash src/job_pendulum.sh --cases <case>` (only those cases; CPU debug QOS).
- Tests: `python src/test_runs.py` (login node, seconds);
  `JAX_PLATFORMS=cpu python src/test_mppi.py` on a CPU compute node.
- Outputs of `main_mppi.py`: `params.json`, `summary.json`, `README.md`;
  `plots/`: `energy_comparison.png`, `mppi_diagnostics.png`, `feedback_gains.png`,
  `mppi/` and `uncontrolled/` suites, `phase_snapshots.png` (`--snapshots`),
  `control_animation.mp4` (`--video`); `data/`: `results.npz`, `checkpoint.npz`,
  `phase.npz` (`--save-phase`).
- Build the guide: `export PATH=/global/common/software/nersc9/texlive/2024/bin/x86_64-linux:$PATH; make -C docs`
  (`module load texlive` does not set PATH in a non-interactive shell). Commit the `.tex`
  first, then rebuild so the title page stamps a clean hash, then commit the PDF.
- Make or change a figure: `/plot`; check it with the `plot-reviewer` agent.
- Analyze a run: `/analyze-run`. Submit a job: `/submit-job`.
