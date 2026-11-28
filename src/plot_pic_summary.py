"""
Summary figures for the PIC control experiments. Inputs: the member runs under --inputs
(default: the archived runs, archive/results_old/pic). Output: one study folder
results/runs/<date>_<--name>/ with
  plots/methods_strip.png : time-mean energy in the cost modes per run,
                           grouped by method (one dot per run/seed); table in summary.json
  plots/energy_series.png : total field energy vs time
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_style
from plot_style import INK2, SERIES, ENTITY
from runs import create_run

plot_style.apply()

GROUPS = [
    ("Open-loop MPPI\n(amplitudes)", [f"elitist/{r}" for r in (
        "R1_authority", "R2_authority_planner20k", "R3_authority_planner20k_mix", "R4_sigma0.03",
        "R5_sigma0.03_cw0.5", "R6_sigma0.05_N8192", "R7_sigma0.05_gamma3", "S1_kappa0.3",
        "S2_kappa1.0_min0.02", "S3_kappa0.3_N8192")]),
    ("Feedback MPPI\ntime-varying, H=5", [f"feedback_mppi/{r}" for r in (
        "F1_init1", "F2_init0", "F3_init0_sig0.5", "F4_init0.5", "F5_init1_full")]),
    ("Feedback MPPI\nstationary, H=20", [f"feedback_mppi/{r}" for r in (
        "G2_stat_H20_init0", "G2_s1", "G2_s2", "G1_stat_H20_init1", "G1_s1",
        "X_s0", "X_s1", "X_s2", "X_s3")]),
    ("Feedback MPPI\nstationary, H=20,\nwide expl. + ensemble", [f"feedback_mppi/XE4_s{s}" for s in range(6)]),
]


def _file(run_dir, name):
    """An output file of a member run: data/<name> (results/runs layout) or <name> (the
    archived layout before 2026-11-27, where everything sat in the run folder)."""
    new = os.path.join(run_dir, "data", name)
    return new if os.path.exists(new) else os.path.join(run_dir, name)


def load(R, run):
    f = os.path.join(R, run, "summary.json")
    return json.load(open(f)) if os.path.exists(f) else None


def main(R, name):
    run_out = create_run(name, dict(inputs=R, groups=GROUPS),
                         "Methods summary of the PIC control experiments (plot_pic_summary.py).")
    fb = json.load(open(os.path.join(R, "feedback", "summary.json")))
    unc = fb["uncontrolled"]["W_cost_modes_mean"]
    g1 = fb["g=1.0"]["W_cost_modes_mean"]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    rng = np.random.default_rng(0)
    table = {}
    for i, ((label, runs), col) in enumerate(zip(GROUPS, SERIES)):
        vals = [s["W_cost_modes_mean"]["mppi"] for s in (load(R, r) for r in runs) if s is not None]
        table[label.replace("\n", " ")] = vals
        if vals:
            ax.scatter(i + 0.12 * rng.standard_normal(len(vals)), vals, s=36, color=col, zorder=3,
                       edgecolor="white", linewidth=0.8)
            ax.text(i, max(vals) * 2.2, f"{sum(v < 0.05 for v in vals)}/{len(vals)}\nbelow 0.05",
                    ha="center", fontsize=8, color=INK2)
    ax.axhline(unc, color=ENTITY["Uncontrolled"], lw=1.4, label=f"uncontrolled ({unc:.2f})")
    ax.axhline(g1, color=ENTITY["Computed torque"], lw=1.4, ls="--",
               label=f"fixed proportional feedback G=1 ({g1:.4f})")
    ax.set_yscale("log")
    ax.set_xticks(range(len(GROUPS)), [g[0] for g in GROUPS], fontsize=8)
    ax.set_ylabel("time-mean field energy in modes 1-4")
    ax.set_ylim(1e-3, 30)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Two-stream control: each dot is one run (configuration or seed), t = 0-20")
    fig.savefig(run_out.plot("methods_strip.png"))
    plt.close(fig)
    run_out.write_summary(dict(uncontrolled=unc, fixed_g1=g1, groups=table))

    # time series
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ser = np.load(_file(os.path.join(R, "feedback"), "series.npz"))
    ax.semilogy(ser["ts"], ser["W_field_unc"], color=ENTITY["Uncontrolled"], label="uncontrolled")
    ax.semilogy(ser["ts"], ser["W_field_g1"], color=ENTITY["Computed torque"], ls="--", label="fixed feedback G=1")
    ol = np.load(_file(os.path.join(R, "elitist/R4_sigma0.03"), "results.npz"))
    ax.semilogy(ol["ts"], ol["W_field_mppi"], color=SERIES[0], label="open-loop MPPI (best)")
    for s in range(6):
        f = _file(os.path.join(R, f"feedback_mppi/XE4_s{s}"), "results.npz")
        if os.path.exists(f):
            d = np.load(f)
            ax.semilogy(d["ts"], d["W_field_mppi"], color=SERIES[3], lw=1,
                        label="feedback MPPI (stationary, H=20, ensemble), 6 seeds" if s == 0 else None)
    ax.set_xlabel(r"t ($\omega_p^{-1}$)"), ax.set_ylabel(r"total field energy $\frac{1}{2}\int E^2 dx$")
    ax.legend(fontsize=8)
    ax.set_title("Total electrostatic energy (same initial state)")
    fig.savefig(run_out.plot("energy_series.png"))
    plt.close(fig)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="archive/results_old/pic")
    ap.add_argument("--name", default="pic_methods_summary")
    a = ap.parse_args()
    main(a.inputs, a.name)
