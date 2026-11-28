---
name: submit-job
description: Prepare, check and submit a diffpic-control Slurm job on NERSC (job_mppi.sh, job_mppi_short.sh, job_pendulum.sh, or a new study script), then log it. Only run when the user invokes /submit-job.
disable-model-invocation: true
---

# Submit a job

Arguments from me (ask for anything missing): which script (or which study, if a new
script is needed), the extra `main_mppi.py` / `run_pendulum.py` flags, a run name, and
the purpose of the run.

## 1. Pre-flight checks (report each result)

1. `site.env` exists at the repository root with `SLURM_ACCOUNT` set (report only that
   it is set, never its value). If not, stop and ask me to create it from
   `site.env.example`.
2. `git status`: uncommitted changes? If so, list them and ask whether to commit first,
   so the run can be traced to a commit. Record the commit hash.
3. Show the effective command: the script's fixed flags plus mine (later flags win,
   argparse). Point out every flag that differs from the recommended configuration in
   `job_mppi.sh` and every option left at a `main_mppi.py` argparse default that is not
   the recipe value (the argparse defaults are not the recipe).
4. Output folder: `job_mppi.sh` writes `results/pic/<jobid>/`, `job_mppi_short.sh`
   `results/pic/debug_<jobid>/`; for a named study pass `--out results/pic/<study>/<run>`
   and check that it does not exist yet (never overwrite results without asking).
5. Resources and cost: script, QOS, constraint, nodes, time limit, and the node-hour
   upper bound (one GPU node: `job_mppi.sh` regular ≤ 1 h, `job_mppi_short.sh` debug
   ≤ 0.5 h; `job_pendulum.sh` one CPU node, debug ≤ 0.5 h). For several jobs, the total.
6. For a new study script: copy the `#SBATCH`, `module`/`conda`, environment and `srun`
   lines and the `submit_self` guard from the closest existing script; logs to
   `logs/%x-%j.out`; no `#SBATCH -A` or `--mail-user` line, no account names, e-mail
   addresses or absolute personal paths in the file (those come from `site.env`).

## 2. Confirm

Show the exact `bash <script> [flags]` command(s) and the summary above, then wait for my explicit
go-ahead.

## 3. Submit and log

1. Run `bash <script> [flags]` (it submits itself from the repository root with the
   account from `site.env`) and capture the job IDs from sbatch's output.
2. Append an entry to `docs/run_log.md` (create it if missing, with a one-line header):

```markdown
## <date> — <run name>
- Purpose: <one line>
- Commit: <hash> (<clean / with uncommitted changes>)
- Jobs: <script> <id>, ...
- Command: <effective flags that differ from the recipe>
- Output: results/pic/<...> (config.json records every option), log logs/<name>-<id>.out
- Status: submitted
```

3. Show `squeue --me` and tell me how to check later
   (`sacct -j <id> --format=JobID,State,Elapsed,ExitCode`). When results exist, suggest
   `/analyze-run <run>`.
