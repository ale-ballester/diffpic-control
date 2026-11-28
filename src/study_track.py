"""
Tracking study for the pendulum with a strong motor (|u| well above mgL): the pendulum
should follow a square-wave reference (upright <-> hanging) almost immediately.

Runs a set of MPPI configurations (one per process: --config NAME) plus a computed-torque
PD reference controller into one study folder results/runs/<date>_<--study>/ (runs.py):
data/<name>.npz (trajectories) and data/<name>.json (per-switch accuracy metrics); --plot
aggregates them into plots/tracking.png. All processes of one study share the folder.

Metrics per reference window (between switches):
  rise    : time after the switch until |e| < 0.1 rad for the first time
  settle  : time after the switch after which |e| < 0.05 rad until the next switch
  hold_rms: RMS of e over [0.75 s, end - 0.25 s] of the window (steady-state accuracy,
            excluding the transition and a possible anticipatory departure)
  in_tol  : fraction of all time with |e| < 0.05 rad
with e = wrap(theta - ref).
"""
import argparse
import glob
import json
import os
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mppi_optimizer import MPPI
from control import TrajectoryControl
from pendulum import Pendulum, PendulumCost, simulate_policy, computed_torque_policy
import plot_style
from plot_style import INK2, SERIES
from runs import create_run

plot_style.apply()
DT = 0.05
PERIOD, T_TOTAL, UMAX = 4.0, 16.0, 40.0
REF = dict(ref_a=0.0, ref_b=np.pi, ref_period=PERIOD)

BASE = dict(theta0=np.pi, T=T_TOTAL, u_max=UMAX, horizon=20, sigma=0.5 * UMAX, gamma=3.0,
            ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5)
CONFIGS = {
    # previous track settings, only the motor made strong (sigma scaled with u_max)
    "prev_settings": dict(BASE, horizon=50, sigma_small=0.05 * UMAX, small_frac=0.5,
                          cost=dict(REF, w_energy=1.0, w_terminal=1.0, w_omega=0.01)),
    # angle + omega cost only (energy shaping is pointless with a strong motor), 1 s horizon
    "plain":        dict(BASE, cost=dict(REF)),
    # torque penalty 100x smaller (w_u=0.01 makes |u|=40 cost 16/step, 4x the max angle cost)
    "plain_wu":     dict(BASE, cost=dict(REF, w_u=1e-4)),
    "plain_wu_mix": dict(BASE, sigma_small=0.05 * UMAX, small_frac=0.5, cost=dict(REF, w_u=1e-4)),
    # elitist acceptance (+ fine sample population)
    "E1_elitist":       dict(BASE, elitist=True, cost=dict(REF, w_u=1e-4)),
    "E2_elit_mix2":     dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, cost=dict(REF, w_u=1e-4)),
    "E3_elit_mix0.5":   dict(BASE, elitist=True, sigma_small=0.5, small_frac=0.5, cost=dict(REF, w_u=1e-4)),
    "E4_elit_mix2_it10": dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, n_iter=10, cost=dict(REF, w_u=1e-4)),
    "E5_elit_mix2_ess01": dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, ess_frac=0.01, cost=dict(REF, w_u=1e-4)),
    # terminal weight: running cost is a *mean* over H stages, so w_terminal=5 weighs the
    # terminal state like 100 stages (evaluated against the reference at the horizon end)
    "T1_elit_mix2_term0":    dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5,
                                  cost=dict(REF, w_u=1e-4, w_terminal=0.0)),
    "T2_elit_mix2_term0.05": dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5,
                                  cost=dict(REF, w_u=1e-4, w_terminal=0.05)),
    "T3_mix2_term0_noelit":  dict(BASE, sigma_small=2.0, small_frac=0.5,
                                  cost=dict(REF, w_u=1e-4, w_terminal=0.0)),
    "T4_elit_term0":         dict(BASE, elitist=True, cost=dict(REF, w_u=1e-4, w_terminal=0.0)),
    # cost shape: small omega penalty (fast flips need |omega| ~ 10), quadratic angle error
    "C1_w0.01":        dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5,
                            cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.01)),
    "C2_w0.01_quad":   dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5,
                            cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.01, angle_cost="quad")),
    "C3_w0.001_quad":  dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5,
                            cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    # preview (default) vs no preview, finer fine-population, longer horizon
    "P2_frozen":        dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, freeze=True,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "P3_fine0.5":       dict(BASE, elitist=True, sigma_small=0.5, small_frac=0.5,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "P4_frozen_fine0.5": dict(BASE, elitist=True, sigma_small=0.5, small_frac=0.5, freeze=True,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "P5_H30":           dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, horizon=30,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    # hold precision
    "H1_frozen_N4096":  dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, freeze=True, n_samples=4096,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "H2_frozen_it10":   dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, freeze=True, n_iter=10,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "H3_frozen_ess01":  dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, freeze=True, ess_frac=0.01,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "H5_frozen_wu1e-3": dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, freeze=True,
                             cost=dict(REF, w_u=1e-3, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "H6_preview_wu1e-3": dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5,
                             cost=dict(REF, w_u=1e-3, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "H7_preview_H10":   dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, horizon=10,
                             cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.001, angle_cost="quad")),
    "C4_w0.01_quad_it10": dict(BASE, elitist=True, sigma_small=2.0, small_frac=0.5, n_iter=10,
                            cost=dict(REF, w_u=1e-4, w_terminal=0.0, w_omega=0.01, angle_cost="quad")),
}


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def make_mppi(cfg):
    cost = PendulumCost(DT, **cfg["cost"])
    mppi = MPPI(horizon=cfg["horizon"], n_samples=cfg["n_samples"], n_iter=cfg["n_iter"],
                running_cost=cost.running, terminal_cost=cost.terminal, sigma=cfg["sigma"],
                gamma=cfg["gamma"], ess_frac=cfg["ess_frac"], sigma_small=cfg.get("sigma_small"),
                small_frac=cfg.get("small_frac", 0.0), n_apply=cfg.get("n_apply", 1),
                elitist=cfg.get("elitist", False), freeze_cost_time=cfg.get("freeze", False))
    return cost, mppi


def run_config(name, seed=0):
    cfg = CONFIGS[name]
    sim = Pendulum(dt=DT)
    cost, mppi = make_mppi(cfg)
    control = TrajectoryControl(cfg["horizon"], shape=(1,), u_max=cfg["u_max"])
    x0s = jnp.array([[cfg["theta0"], 0.0]])
    n = int(round(cfg["T"] / DT))
    t0 = time.perf_counter()
    r = mppi.run(sim, control, x0s, n // mppi.n_apply, key=jax.random.key(seed), verbose=False,
                 warmup_plans=cfg.get("warmup_plans", 0))
    wall = time.perf_counter() - t0
    xs = np.vstack([np.asarray(x0s), r["records"][:, 0]])
    us = r["actuations"][:, 0]
    return xs, us, r["info"], wall


def computed_torque(sim, cost, u_max, wn=10.0, zeta=1.0):
    return computed_torque_policy(sim, cost, u_max, wn, zeta)


def window_metrics(xs, us, cost):
    t = np.arange(len(xs)) * DT
    e = wrap(xs[:, 0] - np.asarray(cost.ref(t)))
    rows = []
    half = PERIOD / 2
    for k in range(int(round(T_TOTAL / half))):
        t_s, t_e = k * half, (k + 1) * half
        idx = np.where((t >= t_s) & (t < t_e))[0]
        ee = np.abs(e[idx])
        rise = t[idx][np.argmax(ee < 0.1)] - t_s if np.any(ee < 0.1) else np.nan
        bad = np.where(ee >= 0.05)[0]
        settle = 0.0 if len(bad) == 0 else (t[idx][bad[-1] + 1] - t_s if bad[-1] + 1 < len(idx) else np.nan)
        mid = idx[(t[idx] >= t_s + 0.75) & (t[idx] < t_e - 0.25)]
        rows.append(dict(window=k, rise=float(rise), settle=float(settle),
                         hold_rms=float(np.sqrt(np.mean(e[mid] ** 2)))))
    agg = dict(rise_mean=float(np.nanmean([r["rise"] for r in rows])),
               settle_mean=float(np.nanmean([r["settle"] for r in rows])),
               n_unsettled=int(np.sum([np.isnan(r["settle"]) for r in rows])),
               hold_rms_mean=float(np.mean([r["hold_rms"] for r in rows])),
               in_tol=float(np.mean(np.abs(e) < 0.05)),
               err_rms=float(np.sqrt(np.mean(e ** 2))), max_abs_u=float(np.abs(us).max()))
    return agg, rows, e


def save(run, name, xs, us, info=None, wall=None):
    cost = PendulumCost(DT, **REF)
    agg, rows, e = window_metrics(xs, us, cost)
    agg["s_per_replan"] = None if wall is None else wall / len(us)
    np.savez(run.data(f"{name}.npz"), xs=xs, us=us, e=e,
             **({} if info is None else {f"info_{k}": v for k, v in info.items()}))
    json.dump(dict(agg=agg, windows=rows), open(run.data(f"{name}.json"), "w"), indent=1)
    print(f"[{name}] " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in agg.items()),
          flush=True)


def plot(run, names):
    data = {n: np.load(run.data(f"{n}.npz")) for n in names if os.path.exists(run.data(f"{n}.npz"))}
    cost = PendulumCost(DT, **REF)
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for (n, d), col in zip(data.items(), SERIES):
        t = np.arange(len(d["xs"])) * DT
        th = wrap(d["xs"][:, 0]).astype(float)
        th[1:][np.abs(np.diff(th)) > np.pi] = np.nan
        ax[0].plot(t, th, color=col, label=n)
        ax[1].semilogy(t, np.maximum(np.abs(d["e"]), 1e-6), color=col)
        ax[2].step(t[:-1], d["us"], where="post", color=col, lw=1)
        ax[3].plot(t, d["xs"][:, 1], color=col, lw=1)
    t = np.arange(int(round(T_TOTAL / DT)) + 1) * DT
    ref = wrap(np.asarray(cost.ref(t))).astype(float)
    ref[1:][np.abs(np.diff(ref)) > np.pi] = np.nan
    ax[0].plot(t, ref, "--", color=INK2, lw=1.2, label="reference")
    ax[0].set_ylabel(r"$\theta$ (0 = upright)"), ax[0].legend(fontsize=8, ncol=3)
    ax[1].set_ylabel(r"$|\theta - \theta_{ref}|$ (rad)")
    ax[1].axhline(0.05, ls=":", color=INK2, lw=1)
    ax[2].set_ylabel("torque u")
    ax[3].set_ylabel(r"$\omega$"), ax[3].set_xlabel("t (s)")
    ax[0].set_title(f"Square-wave tracking, |u| <= {UMAX:g} (mgL = 10), flip every {PERIOD / 2:g} s")
    fig.savefig(run.plot("tracking.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--plot", default=None, help="comma-separated names to plot")
    ap.add_argument("--study", default="pendulum_track_study",
                    help="study folder results/runs/<date>_<study>, shared by all processes")
    args = ap.parse_args()
    run = create_run(args.study, dict(dt=DT, period=PERIOD, t_total=T_TOTAL, u_max=UMAX, ref=REF,
                                      base=BASE, configs=CONFIGS),
                     "Strong-motor square-wave tracking: MPPI configurations vs a computed-torque "
                     "reference (study_track.py).", exist_ok=True)
    if args.reference:
        sim = Pendulum(dt=DT)
        xs, us = simulate_policy(sim, jnp.array([np.pi, 0.0]), computed_torque(sim, PendulumCost(DT, **REF), UMAX),
                                 int(round(T_TOTAL / DT)))
        save(run, "computed_torque", xs, us)
    if args.config:
        xs, us, info, wall = run_config(args.config)
        save(run, args.config, xs, us, info, wall)
    if args.plot:
        plot(run, args.plot.split(","))
