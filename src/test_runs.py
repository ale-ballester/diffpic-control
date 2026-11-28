"""
Tests of the run folders (runs.py). No JAX: runs on the login node in seconds.
Run:  python src/test_runs.py      Each test prints PASS/FAIL; non-zero exit on failure.
"""
import json
import os
import sys
import tempfile
import traceback

from runs import Run, create_run, open_run

TESTS = []
test = lambda f: TESTS.append(f) or f


def _tmp():
    return tempfile.mkdtemp(prefix="runs_test_")


@test
def run_folder_is_named_by_date_and_name():
    root = _tmp()
    run = create_run("pic_demo", {"a": 1}, "demo", root=root, date="2026-11-27")
    assert run.dir == os.path.join(root, "2026-11-27_pic_demo")
    for sub in ("plots", "data"):
        assert os.path.isdir(os.path.join(run.dir, sub))


@test
def params_json_holds_the_parameters():
    run = create_run("p", {"n_samples": 1024, "sigma": [0.5, 0.1], "name": None}, "d",
                     root=_tmp(), date="2026-01-01")
    assert json.load(open(os.path.join(run.dir, "params.json"))) == \
        {"n_samples": 1024, "sigma": [0.5, 0.1], "name": None}
    assert run.params() == {"n_samples": 1024, "sigma": [0.5, 0.1], "name": None}


@test
def readme_describes_the_run():
    os.environ["SLURM_JOB_ID"] = "4242"
    try:
        run = create_run("p", {}, "Reproduce the IC study run m=2, 2 dx.", root=_tmp(), date="2026-01-01")
    finally:
        del os.environ["SLURM_JOB_ID"]
    text = open(os.path.join(run.dir, "README.md")).read()
    assert text.startswith("# 2026-01-01_p\n")
    assert "Reproduce the IC study run m=2, 2 dx." in text
    assert "Slurm job: 4242" in text
    assert "Commit: " in text and "Command: `" in text and "Date: 2026-01-01" in text


@test
def readme_command_has_no_absolute_script_path():
    old = sys.argv[:]
    sys.argv = [os.path.abspath("src/main_mppi.py"), "--seed", "3"]
    try:
        run = create_run("p", {}, "d", root=_tmp(), date="2026-01-01")
    finally:
        sys.argv = old
    text = open(os.path.join(run.dir, "README.md")).read()
    assert "--seed 3" in text
    assert os.path.abspath(".") not in text


@test
def existing_run_is_refused_unless_reused():
    root = _tmp()
    create_run("p", {"a": 1}, "first", root=root, date="2026-01-01")
    try:
        create_run("p", {"a": 2}, "second", root=root, date="2026-01-01")
        raise AssertionError("an existing run folder was overwritten")
    except FileExistsError:
        pass
    # exist_ok: a study whose parts add to one folder keeps the first README and params
    run = create_run("p", {"a": 2}, "second", root=root, date="2026-01-01", exist_ok=True)
    assert run.params() == {"a": 1}
    assert "first" in open(os.path.join(run.dir, "README.md")).read()


@test
def plot_and_data_paths_are_inside_the_run():
    run = create_run("p", {}, "d", root=_tmp(), date="2026-01-01")
    p = run.plot("mppi", "pde", "E_tx.png")
    assert p == os.path.join(run.dir, "plots", "mppi", "pde", "E_tx.png")
    assert os.path.isdir(os.path.dirname(p))
    assert run.data("results.npz") == os.path.join(run.dir, "data", "results.npz")


@test
def summary_is_saved_and_appended_to_readme():
    run = create_run("p", {}, "d", root=_tmp(), date="2026-01-01")
    run.write_summary({"W_cost_modes_mean": {"mppi": 0.0046}})
    assert json.load(open(os.path.join(run.dir, "summary.json"))) == {"W_cost_modes_mean": {"mppi": 0.0046}}
    text = open(os.path.join(run.dir, "README.md")).read()
    assert "## Summary" in text and "0.0046" in text


@test
def open_run_finds_an_existing_run_only():
    run = create_run("p", {"a": 1}, "d", root=_tmp(), date="2026-01-01")
    assert open_run(run.dir).params() == {"a": 1}
    try:
        open_run(os.path.join(run.dir, "missing"))
        raise AssertionError("open_run accepted a folder that is not a run")
    except FileNotFoundError:
        pass


@test
def name_may_not_contain_a_path():
    for bad in ("a/b", "", "../x"):
        try:
            create_run(bad, {}, "d", root=_tmp(), date="2026-01-01")
            raise AssertionError(f"accepted run name {bad!r}")
        except ValueError:
            pass


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {t.__name__}", flush=True)
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} tests passed")
    sys.exit(1 if failed else 0)
