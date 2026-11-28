"""
Run folders: every experiment writes exactly one folder (guide, "Runs and results")

    results/runs/<YYYY-MM-DD>_<name>/
        README.md      what the run is: description, command, commit, date, Slurm job;
                       the summary is appended when the run finishes
        params.json    every parameter of the run
        summary.json   headline numbers (when the driver has them)
        plots/         every figure the run makes
        data/          arrays (*.npz); not tracked by git

A study that combines several runs (an initial-condition study, a sweep) is a run folder
too; its params.json names the member runs or the swept values.

Paths are relative to the repository root, which is the working directory of every driver
(the job scripts cd there).
"""
import datetime
import json
import os
import shlex
import subprocess
import sys

RUNS_ROOT = os.path.join("results", "runs")


class Run:
    """An existing run folder: where its parameters, plots and data live."""

    def __init__(self, path):
        self.dir = path
        self.plots_dir = os.path.join(path, "plots")
        self.data_dir = os.path.join(path, "data")

    def plot(self, *parts):
        """Path of a figure under plots/ (sub-folders allowed); creates the folder."""
        path = os.path.join(self.plots_dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def data(self, name):
        """Path of an array file under data/."""
        return os.path.join(self.data_dir, name)

    def params(self):
        with open(os.path.join(self.dir, "params.json")) as f:
            return json.load(f)

    def write_summary(self, summary):
        """Save summary.json and append it to the README, so the README alone tells the result."""
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        with open(os.path.join(self.dir, "README.md"), "a") as f:
            f.write("\n## Summary\n\n```json\n" + json.dumps(summary, indent=1) + "\n```\n")


def create_run(name, params, description, root=RUNS_ROOT, date=None, exist_ok=False):
    """Create results/runs/<date>_<name>/ with params.json and README.md and return it.

    An existing folder is refused, so a run never mixes its outputs with an older one's;
    ``exist_ok=True`` (studies whose parts run as separate processes) reuses it and keeps
    the README and params.json written first.
    """
    if not name or os.sep in name or "/" in name or name.startswith("."):
        raise ValueError(f"run name must be a plain folder name, got {name!r}")
    date = date or datetime.date.today().isoformat()
    run = Run(os.path.join(root, f"{date}_{name}"))
    if os.path.exists(run.dir) and not exist_ok:
        raise FileExistsError(f"run folder exists: {run.dir} (choose another name)")
    os.makedirs(run.plots_dir, exist_ok=True)
    os.makedirs(run.data_dir, exist_ok=True)
    _write_new(os.path.join(run.dir, "params.json"), json.dumps(params, indent=1) + "\n")
    _write_new(os.path.join(run.dir, "README.md"), _readme(run, description, date))
    return run


def open_run(path):
    """An existing run folder (it must hold params.json)."""
    if not os.path.isfile(os.path.join(path, "params.json")):
        raise FileNotFoundError(f"not a run folder (no params.json): {path}")
    return Run(path)


def _write_new(path, text):
    """Write a file only if it does not exist yet (parallel study parts may race here)."""
    try:
        with open(path, "x") as f:
            f.write(text)
    except FileExistsError:
        pass


def _readme(run, description, date):
    return (f"# {os.path.basename(run.dir)}\n\n"
            f"{description.strip() or '(no description given)'}\n\n"
            f"- Date: {date}\n"
            f"- Commit: {_commit()}\n"
            f"- Slurm job: {os.environ.get('SLURM_JOB_ID', 'none')}\n"
            f"- Command: `{_command()}`\n"
            f"- Parameters: `params.json`; figures: `plots/`; arrays: `data/` (not in git)\n")


def _command():
    """The command line, with the script path relative to the working directory."""
    argv = list(sys.argv) or [""]
    if os.path.isabs(argv[0]):
        argv[0] = os.path.relpath(argv[0])
    return shlex.join(["python"] + argv)


def _commit():
    """Short hash of HEAD, with '+dirty' when tracked files have uncommitted changes."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode != 0
        return h + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
