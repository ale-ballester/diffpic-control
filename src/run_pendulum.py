"""
MPPI validation on the torque-limited pendulum (theta = 0 upright).

Cases (increasing difficulty)
  stabilize : theta0 = pi/6 -> upright, |u| <= 8 (> mgL sin(pi/6) = 5, so it is directly
              recoverable). Compared against saturated LQR on the linearisation.
  swingup_angle : theta0 = pi (hanging) -> upright with |u| <= 3 < mgL = 10 and the pure
              angle cost. Needs several swings (> horizon): documents the "lean" local minimum.
  swingup   : as swingup_angle with energy shaping added to the cost (see pendulum.py).
  track     : square-wave reference alternating upright (0) / hanging (pi) every 10 s,
              |u| <= 3. Tests the absolute-time cost interface (swing up AND down).
  mismatch  : swingup, but the plant differs from the planning model (m 1.2, L 1.1,
              friction 0.15, unmodelled disturbance 0.5 sin(1.7 t)).

Sweeps (on swingup and swingup_angle, 5 seeds each): ess_frac x gamma grid, n_samples, n_iter.
Run in parallel parts (--sweep-part gamma=<g> | N | iter), then aggregate with --sweep-plot.
Outputs (runs.py): one run folder per case, results/runs/<date>_pendulum_<case>/ (plots/,
summary.json), and one folder per sweep, results/runs/<date>_<--sweep-name>/, to which
every part adds its data/<case>_<part>.json and --sweep-plot its plots/.
"""
import argparse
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
from pendulum import Pendulum, PendulumCost, lqr_gain, simulate_policy, computed_torque_policy
import plot_style
from plot_style import ENTITY, INK2
from runs import create_run

plot_style.apply()
DT = 0.05

ENERGY = dict(w_energy=1.0)
CASES = {
    "stabilize": dict(theta0=np.pi / 6, T=5.0, u_max=8.0, horizon=20, sigma=4.0, gamma=3.0,
                      ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5, cost=dict()),
    "swingup_angle": dict(theta0=np.pi, T=10.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                          ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5, cost=dict()),
    "swingup":   dict(theta0=np.pi, T=10.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                      ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5, cost=dict(ENERGY)),
    # track_weak (|u| <= 3 < mgL): terminal weight 1 (a heavy terminal cost evaluated against the *future* reference
    # makes the plan leave the target as soon as the horizon end crosses a switch), two-scale
    # noise (fine regulation at the targets) and a small omega penalty (pumping needs large
    # |omega|). See the track_* / swingup_* variants for the individual effects.
    "track_weak": dict(theta0=np.pi, T=40.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                      ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                      sigma_small=0.3, small_frac=0.5,
                      cost=dict(ENERGY, ref_a=0.0, ref_b=np.pi, ref_period=20.0, w_terminal=1.0,
                                w_omega=0.01)),
    # Strong motor (|u| <= 40 = 4 mgL), reference flips every 2 s. Ingredients (see
    # study_track.py): elitist acceptance (MPPI updates never worsen the plan), no terminal
    # cost (the running cost is a mean over H stages, so w_terminal = 5 weighed the terminal
    # state like 100 stages, evaluated against the reference at the horizon end -> early
    # departure), quadratic wrapped angle error (2(1-cos e) is flat at e = pi), tiny omega
    # penalty (fast flips need |omega| ~ 10), tiny torque penalty, two-scale noise.
    # track: no preview (reference frozen over the horizon) -> reacts like a tracker;
    # track_preview: 0.5 s preview -> anticipates switches, lowest integrated error.
    "track":     dict(theta0=np.pi, T=16.0, u_max=40.0, horizon=20, sigma=20.0, gamma=3.0,
                      ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5, elitist=True,
                      freeze=True, sigma_small=2.0, small_frac=0.5,
                      cost=dict(ref_a=0.0, ref_b=np.pi, ref_period=4.0, w_u=1e-4, w_terminal=0.0,
                                w_omega=0.001, angle_cost="quad")),
    "track_preview": dict(theta0=np.pi, T=16.0, u_max=40.0, horizon=10, sigma=20.0, gamma=3.0,
                      ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5, elitist=True,
                      sigma_small=2.0, small_frac=0.5,
                      cost=dict(ref_a=0.0, ref_b=np.pi, ref_period=4.0, w_u=1e-4, w_terminal=0.0,
                                w_omega=0.001, angle_cost="quad")),
    "track_orig": dict(theta0=np.pi, T=40.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                       ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                       cost=dict(ENERGY, ref_a=0.0, ref_b=np.pi, ref_period=20.0)),
    # track variants (diagnosing the track case): terminal weight / two-scale noise
    "track_term1": dict(theta0=np.pi, T=40.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                        ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                        cost=dict(ENERGY, ref_a=0.0, ref_b=np.pi, ref_period=20.0, w_terminal=1.0)),
    "track_mix":   dict(theta0=np.pi, T=40.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                        ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                        sigma_small=0.3, small_frac=0.5,
                        cost=dict(ENERGY, ref_a=0.0, ref_b=np.pi, ref_period=20.0)),
    "track_fix":   dict(theta0=np.pi, T=40.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                        ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                        sigma_small=0.3, small_frac=0.5,
                        cost=dict(ENERGY, ref_a=0.0, ref_b=np.pi, ref_period=20.0, w_terminal=1.0)),
    # swing-up speed study: smaller omega penalty (pumping needs large |omega|), longer horizon
    "swingup_w":  dict(theta0=np.pi, T=10.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                       ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                       sigma_small=0.3, small_frac=0.5, cost=dict(ENERGY, w_omega=0.01)),
    "swingup_wh": dict(theta0=np.pi, T=10.0, u_max=3.0, horizon=70, sigma=3.0, gamma=3.0,
                       ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                       sigma_small=0.3, small_frac=0.5, cost=dict(ENERGY, w_omega=0.01)),
    "track_wh":   dict(theta0=np.pi, T=40.0, u_max=3.0, horizon=70, sigma=3.0, gamma=3.0,
                       ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                       sigma_small=0.3, small_frac=0.5,
                       cost=dict(ENERGY, ref_a=0.0, ref_b=np.pi, ref_period=20.0, w_terminal=1.0, w_omega=0.01)),
    "mismatch_w": dict(theta0=np.pi, T=20.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                       ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5,
                       sigma_small=0.3, small_frac=0.5, cost=dict(ENERGY, w_omega=0.01),
                       plant=dict(m=1.2, L=1.1, b=0.15, dist_amp=0.5, dist_freq=1.7)),
    "mismatch":  dict(theta0=np.pi, T=20.0, u_max=3.0, horizon=50, sigma=3.0, gamma=3.0,
                      ess_frac=0.1, n_samples=1024, n_iter=3, warmup_plans=5, cost=dict(ENERGY),
                      plant=dict(m=1.2, L=1.1, b=0.15, dist_amp=0.5, dist_freq=1.7)),
}


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def run_mppi(cfg, seed=0, **over):
    cfg = {**cfg, **over}
    sim = Pendulum(dt=DT)
    plant = Pendulum(dt=DT, **cfg["plant"]) if "plant" in cfg else sim
    cost = PendulumCost(DT, **cfg["cost"])
    mppi = MPPI(horizon=cfg["horizon"], n_samples=cfg["n_samples"], n_iter=cfg["n_iter"],
                running_cost=cost.running, terminal_cost=cost.terminal,
                sigma=cfg["sigma"], gamma=cfg["gamma"], ess_frac=cfg["ess_frac"],
                sigma_small=cfg.get("sigma_small"), small_frac=cfg.get("small_frac", 0.0),
                elitist=cfg.get("elitist", False), freeze_cost_time=cfg.get("freeze", False))
    control = TrajectoryControl(cfg["horizon"], shape=(1,), u_max=cfg["u_max"])
    x0s = jnp.array([[cfg["theta0"], 0.0]])
    n_steps = int(round(cfg["T"] / DT))
    t0 = time.perf_counter()
    res = mppi.run(sim, control, x0s, n_steps, key=jax.random.key(seed), plant=plant, verbose=False,
                   warmup_plans=cfg.get("warmup_plans", 0))
    wall = time.perf_counter() - t0
    xs = np.vstack([np.asarray(x0s), res["records"][:, 0]])        # (n+1, 2)
    us = res["actuations"][:, 0]                                    # (n,)
    return dict(xs=xs, us=us, info=res["info"], wall=wall, cost=cost, plant=plant, sim=sim,
                applied=res["applied_params"], control=control, x0s=x0s)


def energy_lqr_policy(sim, cost, K, u_max, catch=(0.4, 2.0), k_damp=2.0):
    """
    Classical hybrid baseline (Astrom-Furuta style), using the *planning* model:
    - reference up: bang-bang energy pumping u = u_max sign(omega (E* - E)) (dE/dt = u omega),
      switching to saturated LQR when |theta| < catch[0] and |omega| < catch[1];
    - reference down: push off the top if balanced there, pump energy out the same way,
      then viscous damping u = -k omega near the bottom.
    """
    I, mgL = sim.m * sim.L ** 2, sim.m * sim.g * sim.L
    Kj = jnp.asarray(K)

    def pol(x, n):
        th, om = x[0], x[1]
        ref = cost.ref((n + 1) * sim.dt)
        up = jnp.cos(ref) > 0
        E = 0.5 * I * om ** 2 + mgL * jnp.cos(th)
        Estar = mgL * jnp.cos(ref)
        # +1e-2 breaks the tie at rest (otherwise it can stay balanced at an equilibrium)
        pump = u_max * jnp.sign((om + 1e-2) * (Estar - E))
        thw = jnp.arctan2(jnp.sin(th), jnp.cos(th))
        lqr = jnp.clip(-(Kj @ jnp.stack([thw, om]))[0], -u_max, u_max)
        near_up = (jnp.abs(thw) < catch[0]) & (jnp.abs(om) < catch[1])
        e_down = jnp.arctan2(jnp.sin(th - jnp.pi), jnp.cos(th - jnp.pi))
        near_down = (jnp.abs(e_down) < 0.3) & (jnp.abs(om) < 1.0)
        u_up = jnp.where(near_up, lqr, pump)
        # reference down: push off the (unstable) top first, then pump energy out, then damp
        push_off = (jnp.abs(thw) < catch[0]) & (jnp.abs(om) < catch[1])
        u_dn = jnp.where(near_down, jnp.clip(-k_damp * om, -u_max, u_max),
                         jnp.where(push_off, u_max * jnp.where(thw >= 0, 1.0, -1.0), pump))
        return jnp.where(up, u_up, u_dn)
    return pol


def metrics(xs, us, cost, settle_tol=(0.15, 0.5)):
    n = np.arange(1, len(xs))
    stage = np.array(jax.vmap(cost.running, in_axes=(None, 0, 0, 0))(None, xs[1:], us[:, None], n))
    t = n * DT
    err = wrap(xs[1:, 0] - np.asarray(cost.ref(t)))
    ok = (np.abs(err) < settle_tol[0]) & (np.abs(xs[1:, 1]) < settle_tol[1])
    # settling time: first time after which the state stays within tolerance
    bad = np.where(~ok)[0]
    settle = 0.0 if len(bad) == 0 else (t[bad[-1] + 1] if bad[-1] + 1 < len(t) else np.nan)
    return dict(J=float(stage.mean()), settle_time=float(settle),
                mean_abs_err=float(np.abs(err).mean()), frac_on_target=float(ok.mean()),
                frac_within_0p3rad=float((np.abs(err) < 0.3).mean()),
                max_abs_u=float(np.abs(us).max())), stage


def plot_case(name, cfg, runs, out):
    """runs: {label: (xs, us, stage)}."""
    os.makedirs(out, exist_ok=True)
    cost = PendulumCost(DT, **cfg["cost"])
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for label, (xs, us, stage) in runs.items():
        t = np.arange(len(xs)) * DT
        th = wrap(xs[:, 0]).astype(float)
        th[1:][np.abs(np.diff(th)) > np.pi] = np.nan          # don't draw wrap-around jumps
        ax[0].plot(t, th, color=ENTITY[label], label=label)
        ax[1].plot(t, xs[:, 1], color=ENTITY[label])
        ax[2].step(t[:-1], us, where="post", color=ENTITY[label])
        ax[3].semilogy(t[1:], np.maximum(stage, 1e-8), color=ENTITY[label])
    t = np.arange(len(next(iter(runs.values()))[0])) * DT
    ref = wrap(np.asarray(cost.ref(t))).astype(float)
    ref[1:][np.abs(np.diff(ref)) > np.pi] = np.nan
    ax[0].plot(t, ref, ls="--", lw=1.2, color=ENTITY["Reference"], label="Reference")
    ax[0].set_ylabel(r"$\theta$ (rad, 0 = upright)")
    ax[0].set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax[0].legend(ncol=4, loc="upper right")
    ax[1].set_ylabel(r"$\omega$ (rad/s)")
    for s in (-1, 1):
        ax[2].axhline(s * cfg["u_max"], ls=":", lw=1, color=INK2)
    ax[2].set_ylabel(r"torque $u$")
    ax[3].set_ylabel("stage cost")
    ax[3].set_xlabel("t (s)")
    ax[0].set_title(f"Pendulum: {name}")
    fig.savefig(os.path.join(out, "trajectory.png"))
    plt.close(fig)

    # phase portrait
    fig, a = plt.subplots(figsize=(5, 4))
    for label, (xs, _, _) in runs.items():
        a.plot(wrap(xs[:, 0]), xs[:, 1], ".", ms=2, color=ENTITY[label], label=label)
    a.set_xlabel(r"$\theta$ (wrapped)"), a.set_ylabel(r"$\omega$"), a.legend()
    a.set_title(f"Phase portrait: {name}")
    fig.savefig(os.path.join(out, "phase.png"))
    plt.close(fig)


def plot_diagnostics(name, cfg, info, out):
    t = np.arange(len(info["ess"])) * DT
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(t, info["ess"] / cfg["n_samples"], color=ENTITY["MPPI"])
    ax[0].axhline(cfg["ess_frac"], ls="--", lw=1, color=INK2)
    ax[0].set_ylabel("ESS / N")
    ax[0].set_ylim(0, max(0.3, 1.5 * cfg["ess_frac"]))
    ax[1].semilogy(t, info["lam"], color=ENTITY["MPPI"])
    ax[1].set_ylabel(r"temperature $\lambda$ (cost units)")
    ax[2].semilogy(t, info["cost_mean"], color="#86b6ef", label="sample mean")
    ax[2].semilogy(t, info["cost_nominal"], color=ENTITY["MPPI"], lw=1, ls=":", label="nominal (before update)")
    ax[2].semilogy(t, info["cost_pred"], color=ENTITY["MPPI"], label="after update (predicted)")
    ax[2].set_ylabel("horizon cost")
    ax[2].set_xlabel("t (s)")
    ax[2].legend()
    ax[0].set_title(f"MPPI diagnostics: {name}")
    fig.savefig(os.path.join(out, "mppi_diagnostics.png"))
    plt.close(fig)


def run_cases(names, description=""):
    summary = {}
    for name in names:
        cfg = CASES[name]
        run = create_run(f"pendulum_{name}", dict(case=name, seed=0, dt=DT, **cfg),
                         description or f"Pendulum validation case {name} (run_pendulum.py).")
        out = run.plots_dir
        print(f"=== case {name}", flush=True)
        r = run_mppi(cfg)
        m, stage = metrics(r["xs"], r["us"], r["cost"])
        m["wall_s"] = r["wall"]
        m["s_per_replan"] = r["wall"] / len(r["us"])
        runs = {"MPPI": (r["xs"], r["us"], stage)}
        summary[name] = {"MPPI": m}

        # Replay check: open-loop replay of the applied params must reproduce the closed loop.
        replay_ctrl = TrajectoryControl(len(r["us"]), shape=(1,), u_max=cfg["u_max"], init=r["applied"])
        xs_rep, _ = simulate_policy(r["plant"], r["x0s"][0], lambda x, n: replay_ctrl(n), len(r["us"]))
        summary[name]["replay_max_abs_diff"] = float(np.abs(xs_rep - r["xs"]).max())

        n_steps = len(r["us"])
        if name == "stabilize":
            K = lqr_gain(r["sim"], np.diag([1.0, 0.1]), np.array([[0.01]]))  # same weights as the cost
            pol = lambda x, n: jnp.clip(-(jnp.asarray(K) @ jnp.stack([jnp.arctan2(jnp.sin(x[0]), jnp.cos(x[0])), x[1]]))[0],
                                        -cfg["u_max"], cfg["u_max"])
            xs_l, us_l = simulate_policy(r["plant"], r["x0s"][0], pol, n_steps)
            ml, st_l = metrics(xs_l, us_l, r["cost"])
            runs["LQR"] = (xs_l, us_l, st_l)
            summary[name]["LQR"] = ml
        if cfg["u_max"] > 2 * 10.0:    # strong motor: exact-model computed-torque tracker
            pol = computed_torque_policy(r["plant"], r["cost"], cfg["u_max"])
            xs_c, us_c = simulate_policy(r["plant"], r["x0s"][0], pol, n_steps)
            mc, st_c = metrics(xs_c, us_c, r["cost"])
            runs["Computed torque"] = (xs_c, us_c, st_c)
            summary[name]["Computed torque"] = mc
        elif name.startswith(("swingup", "track", "mismatch")):
            K = lqr_gain(r["sim"], np.diag([1.0, 0.1]), np.array([[0.01]]))
            pol = energy_lqr_policy(r["sim"], r["cost"], K, cfg["u_max"])
            xs_e, us_e = simulate_policy(r["plant"], r["x0s"][0], pol, n_steps)
            me, st_e = metrics(xs_e, us_e, r["cost"])
            runs["Energy+LQR"] = (xs_e, us_e, st_e)
            summary[name]["Energy+LQR"] = me
        xs_u, us_u = simulate_policy(r["plant"], r["x0s"][0], lambda x, n: jnp.zeros(()), n_steps)
        mu, st_u = metrics(xs_u, us_u, r["cost"])
        runs["Uncontrolled"] = (xs_u, us_u, st_u)
        summary[name]["Uncontrolled"] = mu

        plot_case(name, cfg, runs, out)
        plot_diagnostics(name, cfg, r["info"], out)
        print(json.dumps(summary[name], indent=1), flush=True)
        run.write_summary(summary[name])
    return summary


ESS_LIST = [0.003, 0.01, 0.03, 0.1, 0.3]
GAMMA_LIST = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
N_LIST = [64, 256, 1024, 4096]
ITER_LIST = [1, 2, 3, 5]
SEEDS = (0, 1, 2, 3, 4)
SWEEP_CASES = ("swingup", "swingup_angle")


def sweep_part(part, case, run):
    """part: 'gamma=<g>' (ess sweep at that gamma), 'N' or 'iter' (at the case defaults)."""
    cfg = CASES[case]
    if part.startswith("gamma="):
        g = float(part.split("=")[1])
        grid = [dict(ess_frac=e, gamma=g) for e in ESS_LIST]
    elif part == "N":
        grid = [dict(n_samples=N) for N in N_LIST]
    elif part == "iter":
        grid = [dict(n_iter=k) for k in ITER_LIST]
    else:
        raise ValueError(part)
    rows = []
    for over in grid:
        run_mppi(cfg, seed=0, **{**over, "T": 0.5})             # compile outside the timing
        for s in SEEDS:
            r = run_mppi(cfg, seed=s, **over)
            m, _ = metrics(r["xs"], r["us"], r["cost"])
            full = {k: cfg[k] for k in ("ess_frac", "gamma", "n_samples", "n_iter")}
            rows.append(dict(full, **over, seed=s, J=m["J"], settle=m["settle_time"],
                             s_per_replan=r["wall"] / len(r["us"])))
        with open(run.data(f"{case}_{part}.json"), "w") as f:   # incremental save
            json.dump(rows, f, indent=1)
        sel = rows[-len(SEEDS):]
        print(f"[sweep {case} {part}] {over}: J={np.mean([r['J'] for r in sel]):.4f} "
              f"success={sum(np.isfinite(r['settle']) for r in sel)}/{len(SEEDS)} "
              f"s/replan={np.mean([r['s_per_replan'] for r in sel]):.4f}", flush=True)


def sweep_plot(case, run):
    d = run.data_dir
    load = lambda name: json.load(open(os.path.join(d, name))) if os.path.exists(os.path.join(d, name)) else []
    # exact per-part files (a glob on f"{case}_*" would also match e.g. "swingup_angle_*")
    gamma_rows = sum((load(f"{case}_gamma={g:g}.json") for g in GAMMA_LIST), [])
    part_rows = {"n_samples": load(f"{case}_N.json"), "n_iter": load(f"{case}_iter.json")}
    if not gamma_rows and not any(part_rows.values()):
        return
    cfg = CASES[case]
    out = run.plots_dir
    J = np.full((len(ESS_LIST), len(GAMMA_LIST)), np.nan)
    S = np.full_like(J, np.nan)
    for i, e in enumerate(ESS_LIST):
        for j, g in enumerate(GAMMA_LIST):
            sel = [r for r in gamma_rows if np.isclose(r["ess_frac"], e) and np.isclose(r["gamma"], g)]
            if sel:
                J[i, j] = np.mean([r["J"] for r in sel])
                S[i, j] = np.mean([np.isfinite(r["settle"]) for r in sel])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, M, cmap, lab, fmt in ((ax[0], J, "Blues", "closed-loop mean stage cost J", "{:.2f}"),
                                 (ax[1], S, "Blues", "success rate (settled upright)", "{:.0%}")):
        im = a.imshow(M, cmap=cmap, origin="lower", aspect="auto")
        a.set_xticks(range(len(GAMMA_LIST)), [f"{g:g}" for g in GAMMA_LIST])
        a.set_yticks(range(len(ESS_LIST)), [f"{e:g}" for e in ESS_LIST])
        a.set_xlabel(r"noise colour $\gamma$ (0 = white)"), a.set_ylabel("target ESS / N")
        a.grid(False)
        thr = np.nanmean(M)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    a.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                           color="white" if M[i, j] > thr else "#0b0b0b")
        fig.colorbar(im, ax=a, label=lab)
    fig.suptitle(f"{case}: temperature target vs noise colour ({len(SEEDS)} seeds, "
                 f"N={cfg['n_samples']}, n_iter={cfg['n_iter']})")
    fig.savefig(os.path.join(out, f"{case}_ess_gamma.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for key, lst, a, lab in (("n_samples", N_LIST, ax[0], "samples N"), ("n_iter", ITER_LIST, ax[1], "iterations per replan")):
        sel = part_rows[key]
        xs = [v for v in lst if any(r[key] == v for r in sel)]
        if not xs:
            continue
        for v in xs:
            Js = [r["J"] for r in sel if r[key] == v]
            a.plot([v] * len(Js), Js, "o", ms=4, color="#86b6ef")
        means = [np.mean([r["J"] for r in sel if r[key] == v]) for v in xs]
        succ = [np.mean([np.isfinite(r["settle"]) for r in sel if r[key] == v]) for v in xs]
        a.plot(xs, means, "-", color=ENTITY["MPPI"], label="mean over seeds")
        for v, mu, sc in zip(xs, means, succ):
            a.annotate(f"{sc:.0%}", (v, mu), textcoords="offset points", xytext=(4, 6), fontsize=8, color=INK2)
        a.set_xscale("log" if key == "n_samples" else "linear")
        a.set_xlabel(lab), a.set_ylabel("closed-loop J"), a.legend()
        a.set_title(f"J vs {lab} (labels: success rate)")
        if key == "n_samples":
            ax[2].plot(xs, [1e3 * np.mean([r["s_per_replan"] for r in sel if r[key] == v]) for v in xs],
                       "o-", color=ENTITY["MPPI"])
            ax[2].set_xscale("log"), ax[2].set_xlabel("samples N"), ax[2].set_ylabel("ms / replan")
            ax[2].set_title(f"Wall time per replan (CPU, n_iter={cfg['n_iter']}, H={cfg['horizon']})")
    fig.suptitle(f"{case}: sample count and iterations (gamma={cfg['gamma']:g}, ESS/N={cfg['ess_frac']:g})")
    fig.savefig(os.path.join(out, f"{case}_samples_iters.png"))
    plt.close(fig)


def sweep_run(name):
    """The sweep's study folder; parallel --sweep-part processes and --sweep-plot share it,
    so its params describe the whole sweep, not one process's part."""
    cases = list(SWEEP_CASES)
    params = dict(sweep_cases=cases, ess_frac=ESS_LIST, gamma=GAMMA_LIST, n_samples=N_LIST,
                  n_iter=ITER_LIST, seeds=list(SEEDS), dt=DT,
                  base_cases={c: CASES[c] for c in cases})
    return create_run(name, params, f"Pendulum MPPI hyperparameter sweep on {', '.join(cases)}: "
                      "ess_frac x gamma grid, n_samples, n_iter (run_pendulum.py).", exist_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="stabilize,swingup_angle,swingup,track,track_preview,track_weak,mismatch")
    ap.add_argument("--description", default="", help="README text of the case runs")
    ap.add_argument("--sweep-part", default=None, help="gamma=<g> | N | iter")
    ap.add_argument("--sweep-cases", default=",".join(SWEEP_CASES))
    ap.add_argument("--sweep-plot", action="store_true")
    ap.add_argument("--sweep-name", default="pendulum_sweep",
                    help="sweep folder results/runs/<date>_<name>, shared by all parts")
    args = ap.parse_args()
    print(jax.devices(), flush=True)
    sweep_cases = args.sweep_cases.split(",")
    if args.sweep_part:
        run = sweep_run(args.sweep_name)
        for c in sweep_cases:
            sweep_part(args.sweep_part, c, run)
    if args.cases:
        run_cases(args.cases.split(","), args.description)
    if args.sweep_plot:
        run = sweep_run(args.sweep_name)
        for c in sweep_cases:
            sweep_plot(c, run)
