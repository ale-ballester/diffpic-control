"""
Aggregate the initial-condition study: for every initial condition, the recommended
feedback-gain MPPI run vs fixed proportional feedback (G = 1) vs uncontrolled.
Inputs: the member runs under --inputs (default: the archived study,
archive/results_old/pic/ic_study). Output: one study folder results/runs/<date>_<--name>/ with
plots/energy_by_ic.png and the table in summary.json.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_style
from plot_style import ENTITY
from runs import create_run

plot_style.apply()
ICS = [  # (run name, baseline name, label)
    ("ic42_anim", "ic42", "noise seed 42 (reference)"),
    ("ic_seed1", "ic_seed1", "noise seed 1"),
    ("ic_seed2", "ic_seed2", "noise seed 2"),
    ("ic_seed3", "ic_seed3", "noise seed 3"),
    ("ic_m1_eps2", "ic_m1_eps2", "mode 1, 2 dx"),
    ("ic_m2_eps2", "ic_m2_eps2", "mode 2, 2 dx"),
    ("ic_m1_eps5", "ic_m1_eps5", "mode 1, 5 dx (seed 7)"),
]


def _file(run_dir, name):
    """An output file of a member run: data/<name> (results/runs layout) or <name> (the
    archived layout before 2026-11-27, where everything sat in the run folder)."""
    new = os.path.join(run_dir, "data", name)
    return new if os.path.exists(new) else os.path.join(run_dir, name)


def main(R, name):
    run_out = create_run(name, dict(inputs=R, ics=ICS),
                         "Initial-condition study: feedback MPPI vs G = 1 vs uncontrolled (plot_ic_study.py).")
    rows, panels = [], []
    for run, base, label in ICS:
        fs, fb = os.path.join(R, run, "summary.json"), os.path.join(R, f"baseline_{base}", "summary.json")
        if not (os.path.exists(fs) and os.path.exists(fb)):
            print(f"missing {run}")
            continue
        s, b = json.load(open(fs)), json.load(open(fb))
        rows.append(dict(ic=label, run=run,
                         mppi_mean=s["W_cost_modes_mean"]["mppi"], mppi_final=s["W_field_final"]["mppi"],
                         mppi_peak=s["W_field_max"]["mppi"], mppi_Wext=s["W_ext_mean"],
                         g1_mean=b["g=1.0"]["W_cost_modes_mean"], g1_final=b["g=1.0"]["W_field_final"],
                         g1_peak=b["g=1.0"]["W_field_max"], g1_Wext=b["g=1.0"]["W_ext_mean"],
                         unc_mean=b["uncontrolled"]["W_cost_modes_mean"],
                         unc_peak=b["uncontrolled"]["W_field_max"]))
        panels.append((label, np.load(_file(os.path.join(R, run), "results.npz")),
                       np.load(_file(os.path.join(R, f"baseline_{base}"), "series.npz"))))
    run_out.write_summary(dict(rows=rows))

    n = len(panels)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(4.2 * cols, 3.2 * np.ceil(n / cols)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (label, res, ser) in zip(axes.flat, panels):
        ax.semilogy(ser["ts"], ser["W_field_unc"], color=ENTITY["Uncontrolled"], label="uncontrolled")
        ax.semilogy(ser["ts"], ser["W_field_g1"], color=ENTITY["Computed torque"], ls="--", label="fixed G=1")
        ax.semilogy(res["ts"], res["W_field_mppi"], color=ENTITY["MPPI"], label="feedback MPPI")
        ax.set_title(label, fontsize=9)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\frac{1}{2}\int E^2 dx$")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"t ($\omega_p^{-1}$)")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Total field energy across initial conditions")
    fig.savefig(run_out.plot("energy_by_ic.png"))
    plt.close(fig)

    print(f"{'initial condition':28s} {'MPPI mean':>10s} {'G=1 mean':>10s} {'unc mean':>9s} "
          f"{'MPPI peak':>10s} {'G=1 peak':>9s} {'unc peak':>9s} {'MPPI Wext':>10s} {'G=1 Wext':>9s}")
    for r in rows:
        print(f"{r['ic']:28s} {r['mppi_mean']:10.4f} {r['g1_mean']:10.4f} {r['unc_mean']:9.3f} "
              f"{r['mppi_peak']:10.4f} {r['g1_peak']:9.4f} {r['unc_peak']:9.2f} {r['mppi_Wext']:10.4f} {r['g1_Wext']:9.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="archive/results_old/pic/ic_study")
    ap.add_argument("--name", default="pic_ic_study")
    a = ap.parse_args()
    main(a.inputs, a.name)
