"""
Receding-horizon MPPI control of the 1D1V two-stream instability.

The plant and the planner are the same PIC model; MPPI plans from the exact plant state
(full-information / perfect-model setting). Samples are sharded over all visible GPUs.
The uncontrolled baseline is integrated from the same initial state with the same step
function. All plots are made from the recorded closed-loop states (no open-loop replay).

Example:  python src/main_mppi.py --t-total 20 --name pic_test --description "..."
Output: one run folder results/runs/<date>_<name>/ (runs.py): README.md, params.json,
summary.json, plots/, data/ (results.npz, checkpoint.npz, phase.npz).

Recommended (feedback-gain MPPI; 6/6 seeds suppress the instability, ~1.9 s/replan on 4 A100s):
    python src/main_mppi.py --feedback --stationary-gains --horizon-time 20 --n-samples 1024 \
        --sigma-gain 0.5 --sigma-small 0.1 --warmup-plans 10 --gain-init 0 --planner-ensemble 4
"""
import argparse
import json
import os
import time

# XLA allocator settings must be in place before JAX initialises its backend.
# Default BFC allocator with a large preallocated pool (the previous "platform" allocator
# disables caching and calls cudaMalloc/cudaFree for every buffer, which is slow).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")

ap = argparse.ArgumentParser()
ap.add_argument("--sim-type", default="1d1v")
ap.add_argument("--t-total", type=float, default=20.0, help="closed-loop duration")
ap.add_argument("--horizon-time", type=float, default=5.0)
ap.add_argument("--n-samples", type=int, default=2048)
ap.add_argument("--n-iter", type=int, default=2)
ap.add_argument("--n-apply", type=int, default=1)
ap.add_argument("--sigma", type=float, default=0.03, help="exploration std (actuator units)")
ap.add_argument("--sigma-small", type=float, default=None,
                help="std of the fine sample population (gain units in --feedback mode)")
ap.add_argument("--sigma-kappa", type=float, default=None,
                help="state-dependent exploration: sigma = clip(kappa * mode-field amplitude, "
                     "--sigma-min, --sigma-max); overrides --sigma")
ap.add_argument("--sigma-min", type=float, default=0.01)
ap.add_argument("--sigma-max", type=float, default=0.3)
ap.add_argument("--small-frac", type=float, default=0.5, help="fraction of samples using --sigma-small")
ap.add_argument("--gamma", type=float, default=2.0)
ap.add_argument("--ess-frac", type=float, default=0.1)
ap.add_argument("--u-max", type=float, default=0.5, help="max |coefficient| per mode")
ap.add_argument("--actuator-norm", default="amplitude", choices=["amplitude", "ortho"],
                help="amplitude: u_max is the physical field amplitude per mode component")
ap.add_argument("--planner-ensemble", type=int, default=1,
                help="average each sample's cost over this many disjoint planner particle subsets")
ap.add_argument("--mppi-seed", type=int, default=0)
ap.add_argument("--planner-particles", type=int, default=20000,
                help="particles in the planning model (0 = same as plant)")
ap.add_argument("--n-modes", type=int, default=4, help="actuated modes 1..n")
ap.add_argument("--feedback", action="store_true",
                help="MPPI over complex feedback gains per mode (FeedbackModeActuator) instead of "
                     "open-loop mode amplitudes")
ap.add_argument("--gain-init", type=float, default=1.0, help="initial (real) gain, feedback mode")
ap.add_argument("--gain-max", type=float, default=3.0, help="box bound on Re/Im of the gains")
ap.add_argument("--stationary-gains", action="store_true",
                help="feedback mode: one constant gain set per mode (policy), not a per-step plan")
ap.add_argument("--sigma-gain", type=float, default=0.2, help="exploration std of the gains")
ap.add_argument("--cost-modes", default="1,2,3,4")
ap.add_argument("--control-weight", type=float, default=0.05)
ap.add_argument("--terminal-weight", type=float, default=1.0)
ap.add_argument("--no-elitist", action="store_true",
                help="disable elitist acceptance (plain ESS-weighted MPPI update)")
ap.add_argument("--warmup-plans", type=int, default=5, help="extra plans at t=0 (cold start)")
ap.add_argument("--chunk", type=int, default=20, help="replans per jitted chunk / checkpoint")
ap.add_argument("--sample-batch-size", type=int, default=None)
ap.add_argument("--seed", type=int, default=42, help="plant initial condition (particle sampling)")
ap.add_argument("--eps-pos", type=float, default=1e-2,
                help="seeded sinusoidal position perturbation, in units of dx")
ap.add_argument("--pert-mode", type=int, default=1, help="mode number of the seeded perturbation")
ap.add_argument("--save-phase", type=int, default=0,
                help="save this many particles' (x, v) histories of both runs for animation")
ap.add_argument("--x64", action="store_true", help="float64 (default float32)")
ap.add_argument("--no-shard", action="store_true")
ap.add_argument("--no-anim", action="store_true", help="skip phase-space animations")
ap.add_argument("--snapshots", action="store_true",
                help="phase-space snapshots plots/phase_snapshots.png (needs --save-phase)")
ap.add_argument("--video", action="store_true",
                help="side-by-side animation plots/control_animation.mp4 (needs --save-phase)")
ap.add_argument("--name", default="pic_" + os.environ.get("SLURM_JOB_ID", "run"),
                help="run folder results/runs/<date>_<name>")
ap.add_argument("--description", default="", help="what this run is for (goes into its README.md)")
args = ap.parse_args()

import jax
if args.x64:
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_config import load_config
from pic_control import PICSimulation, ParticleSubsample
from control import FourierModeActuator, FeedbackModeActuator
from costs import ModeEnergyCost, FieldAmplitudeSigma
from mppi_optimizer import MPPI
from linear_theory import unstable_modes
import plotting
import plot_style
import animate_pic
from runs import create_run
from plot_style import ENTITY, INK2

plot_style.apply()


def record_posvel(x):
    return (x[0], x[1])


def main():
    if (args.snapshots or args.video) and not args.save_phase:
        ap.error("--snapshots/--video need --save-phase")
    devices = jax.devices()
    print(f"devices: {devices}", flush=True)
    mesh = None
    if len(devices) > 1 and not args.no_shard:
        # Auto axis type: shard_map reshards its inputs (JAX >= 0.7 defaults to Explicit)
        mesh = jax.make_mesh((len(devices),), ("samples",),
                             axis_types=(jax.sharding.AxisType.Auto,))
    p = load_config(args.sim_type)

    dt = p.dt
    horizon = int(round(args.horizon_time / dt))
    n_total = int(round(args.t_total / dt))
    n_replans = n_total // args.n_apply
    n_total = n_replans * args.n_apply
    sim = PICSimulation(p.dim, p.boxsize, p.N_particles, p.N_mesh, p.n0, p.vb, p.vth, dt,
                        args.horizon_time)                    # plant
    n_plan = args.planner_particles or p.N_particles
    planner = PICSimulation(p.dim, p.boxsize, n_plan, p.N_mesh, p.n0, p.vb, p.vth, dt,
                            args.horizon_time)
    observe = (ParticleSubsample(planner, p.N_particles, ensemble=args.planner_ensemble)
               if n_plan != p.N_particles else None)
    print(f"plant particles {p.N_particles}, planner particles {n_plan}", flush=True)

    theory = unstable_modes(p.boxsize[0], p.n0, p.vb, p.vth) if p.dim == 1 else []
    for m, k, g, wr in theory:
        print(f"linear theory: m={m} k={k:.3f} gamma={g:.4f} omega_r={wr:.3f}", flush=True)

    cost_modes = [int(m) for m in args.cost_modes.split(",")]
    cost = ModeEnergyCost(planner, cost_modes, control_weight=args.control_weight,
                          terminal_weight=args.terminal_weight)
    if args.feedback:
        control = FeedbackModeActuator(planner, n_modes=args.n_modes,
                                       trajectory=1 if args.stationary_gains else horizon,
                                       u_max=args.u_max, g_max=args.gain_max, g_init=args.gain_init)
    else:
        control = FourierModeActuator(p.dim, p.N_mesh, p.boxsize, n_modes_space=args.n_modes,
                                      trajectory=horizon, u_max=args.u_max, norm=args.actuator_norm)
    sigma_fn = None
    if args.sigma_kappa is not None:
        sigma_fn = FieldAmplitudeSigma(cost, args.sigma_kappa, args.sigma_min, args.sigma_max)
    mppi = MPPI(horizon=horizon, n_samples=args.n_samples, n_iter=args.n_iter, n_apply=args.n_apply,
                running_cost=cost.running, terminal_cost=cost.terminal,
                sigma=(args.sigma_gain if args.feedback else
                       (1.0 if sigma_fn is not None else args.sigma)), sigma_fn=sigma_fn,
                gamma=args.gamma, ess_frac=args.ess_frac, sample_batch_size=args.sample_batch_size,
                mesh=mesh, sigma_small=args.sigma_small, small_frac=args.small_frac,
                elitist=not args.no_elitist, stationary=args.feedback and args.stationary_gains)
    cfg = dict(vars(args), horizon=horizon, planner_particles_used=n_plan, n_total=n_total, n_replans=n_replans,
               dtype=str(jnp.result_type(float)), devices=[str(d) for d in devices],
               theory=[dict(m=m, k=k, gamma=g) for m, k, g, _ in theory])
    run = create_run(args.name, cfg, args.description)
    print(f"run folder {run.dir}", flush=True)

    x0 = sim.create_y0(jax.random.key(args.seed), eps_pos=args.eps_pos, mode=args.pert_mode)
    x0s = jax.tree.map(lambda a: a[None], x0)

    def checkpoint(done, out):
        info = jax.tree.map(lambda *a: np.concatenate(a), *out["info"])
        applied = np.concatenate(out["applied_params"])
        np.savez(run.data("checkpoint.npz"), applied_params=applied, done=done,
                 **{f"info_{k}": v for k, v in info.items()})

    t0 = time.perf_counter()
    res = mppi.run(planner, control, x0s, n_replans, key=jax.random.key(args.mppi_seed), chunk=args.chunk,
                   record_fn=record_posvel, callback=checkpoint, warmup_plans=args.warmup_plans,
                   plant=sim, observe=observe)
    t_mpc = time.perf_counter() - t0
    print(f"MPC wall time {t_mpc:.1f}s ({t_mpc / n_replans:.3f}s per replan)", flush=True)

    # Uncontrolled baseline: same initial state, same step function.
    _, (pos_u, vel_u) = sim.rollout(x0, None, n_steps=n_total)

    # Histories including the initial state (t = 0).
    pos_c = np.concatenate([np.asarray(x0[0])[None], res["records"][0][:, 0]])
    vel_c = np.concatenate([np.asarray(x0[1])[None], res["records"][1][:, 0]])
    acts = res["actuations"][:, 0] if args.feedback else res["actuations"]   # (n, N, 1)
    E_ext = np.concatenate([np.zeros((1,) + acts.shape[1:], acts.dtype), acts])
    pos_u = np.concatenate([np.asarray(x0[0])[None], np.asarray(pos_u)])
    vel_u = np.concatenate([np.asarray(x0[1])[None], np.asarray(vel_u)])
    pic_c = sim.with_history(jnp.asarray(pos_c), jnp.asarray(vel_c), jnp.asarray(E_ext))
    pic_u = sim.with_history(jnp.asarray(pos_u), jnp.asarray(vel_u), jnp.zeros_like(E_ext))
    ts = np.asarray(pic_c.ts)

    # Diagnostics: field energy in the cost modes / each mode, total field & external energy
    def energies(pic):
        rho = np.asarray(pic.rho)
        Wm = np.asarray(jax.vmap(cost.mode_energy)(jnp.asarray(rho)))
        per_mode = {m: np.asarray(jax.vmap(ModeEnergyCost(sim, [m]).mode_energy)(jnp.asarray(rho)))
                    for m in range(1, 7)}
        Wtot = 0.5 * float(jnp.prod(sim.dx)) * np.sum(np.asarray(pic.E_field) ** 2, axis=(1, 2))
        Wext = 0.5 * float(jnp.prod(sim.dx)) * np.sum(np.asarray(pic.E_ext) ** 2, axis=(1, 2))
        return Wm, per_mode, Wtot, Wext

    Wm_c, pm_c, Wt_c, We_c = energies(pic_c)
    Wm_u, pm_u, Wt_u, _ = energies(pic_u)
    info = res["info"]
    summary = dict(
        mpc_wall_s=t_mpc, s_per_replan=t_mpc / n_replans,
        W_cost_modes_final=dict(mppi=float(Wm_c[-1]), uncontrolled=float(Wm_u[-1])),
        W_field_final=dict(mppi=float(Wt_c[-1]), uncontrolled=float(Wt_u[-1])),
        W_field_max=dict(mppi=float(Wt_c.max()), uncontrolled=float(Wt_u.max())),
        W_cost_modes_mean=dict(mppi=float(Wm_c.mean()), uncontrolled=float(Wm_u.mean())),
        W_ext_mean=float(We_c.mean()), max_abs_E_ext=float(np.abs(E_ext).max()),
        ess_mean=float(info["ess"].mean()),
        elitist=not args.no_elitist,
    )
    if "accepted_avg" in info:   # fraction of replans whose last iteration kept the average
        summary["frac_accepted_avg"] = float(np.mean(info["accepted_avg"]))
    print(json.dumps(summary, indent=1), flush=True)
    run.write_summary(summary)
    if args.save_phase:   # particle subset (beam-balanced: stride over the beam-ordered array)
        stride = max(1, p.N_particles // args.save_phase)
        np.savez_compressed(run.data("phase.npz"), ts=ts, stride=stride,
                            pos_mppi=pos_c[:, ::stride, 0].astype(np.float32),
                            vel_mppi=vel_c[:, ::stride, 0].astype(np.float32),
                            pos_unc=pos_u[:, ::stride, 0].astype(np.float32),
                            vel_unc=vel_u[:, ::stride, 0].astype(np.float32),
                            beam=(np.arange(p.N_particles)[::stride] >= p.N_particles // 2),
                            boxsize=float(p.boxsize[0]))
    np.savez(run.data("results.npz"), ts=ts, applied_params=res["applied_params"],
             E_ext=E_ext, rho_mppi=np.asarray(pic_c.rho), rho_unc=np.asarray(pic_u.rho),
             W_modes_mppi=Wm_c, W_modes_unc=Wm_u, W_field_mppi=Wt_c, W_field_unc=Wt_u, W_ext=We_c,
             **{f"info_{k}": v for k, v in info.items()})

    # ---- comparison plots
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax[0].semilogy(ts, Wt_u, color=ENTITY["Uncontrolled"], label="Uncontrolled: total field")
    ax[0].semilogy(ts, Wt_c, color=ENTITY["MPPI"], label="MPPI: total field")
    ax[0].semilogy(ts, Wm_u, color=ENTITY["Uncontrolled"], ls="--", label=f"Uncontrolled: modes {args.cost_modes}")
    ax[0].semilogy(ts, Wm_c, color=ENTITY["MPPI"], ls="--", label=f"MPPI: modes {args.cost_modes}")
    ax[0].semilogy(ts[1:], np.maximum(We_c[1:], 1e-12), color=ENTITY["LQR"], lw=1, label="MPPI: external field")
    if theory:
        g1 = theory[0][2]
        i0 = int(len(ts) * 0.25)
        ax[0].semilogy(ts, Wm_u[i0] * np.exp(2 * g1 * (ts - ts[i0])), ls=":", color=INK2, lw=1,
                       label=fr"linear theory $e^{{2\gamma_1 t}}$, $\gamma_1$={g1:.3f}")
    ax[0].set_ylim(max(1e-8, min(Wm_c.min(), Wm_u.min()) / 3), 3 * max(Wt_u.max(), Wt_c.max()))
    ax[0].set_ylabel(r"electrostatic energy $\frac{1}{2}\int E^2 dx$")
    ax[0].legend(fontsize=8, ncol=2)
    ax[0].set_title("Two-stream instability: MPPI vs uncontrolled (same initial state)")
    for m, col in zip(range(1, 5), plot_style.SERIES):
        ax[1].semilogy(ts, pm_u[m], color=col, ls="--", lw=1)
        ax[1].semilogy(ts, pm_c[m], color=col, label=f"m={m}")
    ax[1].set_ylabel("field energy per mode")
    ax[1].set_xlabel(r"t ($\omega_p^{-1}$)")
    ax[1].legend(title="solid: MPPI, dashed: uncontrolled", fontsize=8, ncol=4)
    fig.savefig(run.plot("energy_comparison.png"))
    plt.close(fig)

    tr = np.arange(n_replans) * args.n_apply * dt
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    base_sigma = args.sigma_gain if args.feedback else (1.0 if args.sigma_kappa is not None else args.sigma)
    ax[3].semilogy(tr, info["sigma_scale"] * base_sigma,
                   color=ENTITY["MPPI"])
    ax[3].set_ylabel(r"exploration $\sigma$"), ax[3].set_xlabel(r"t ($\omega_p^{-1}$)")
    ax[0].plot(tr, info["ess"] / args.n_samples, color=ENTITY["MPPI"])
    ax[0].axhline(args.ess_frac, ls="--", lw=1, color=INK2)
    ax[0].set_ylabel("ESS / N"), ax[0].set_ylim(0, max(0.3, 1.5 * args.ess_frac))
    ax[1].semilogy(tr, info["lam"], color=ENTITY["MPPI"])
    ax[1].set_ylabel(r"temperature $\lambda$")
    ax[2].semilogy(tr, info["cost_mean"], color="#86b6ef", label="sample mean")
    ax[2].semilogy(tr, info["cost_nominal"], ls=":", lw=1, color=ENTITY["MPPI"], label="nominal (before update)")
    ax[2].semilogy(tr, info["cost_pred"], color=ENTITY["MPPI"], label="after update (predicted)")
    ax[2].set_ylabel("horizon cost"), ax[2].set_xlabel(r"t ($\omega_p^{-1}$)"), ax[2].legend()
    ax[0].set_title("MPPI diagnostics (PIC)")
    fig.savefig(run.plot("mppi_diagnostics.png"))
    plt.close(fig)

    if args.feedback:   # gains chosen by MPPI (first step of each plan = applied gains)
        G = res["applied_params"][:, :, 0]
        M = args.n_modes
        Gc = G[:, :M] + 1j * G[:, M:]
        tg = np.arange(1, len(G) + 1) * dt
        fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for m, col in zip(range(M), plot_style.SERIES):
            ax[0].plot(tg, np.abs(Gc[:, m]), color=col, label=f"m={m + 1}")
            ax[1].plot(tg, np.degrees(np.angle(Gc[:, m])), color=col)
        ax[0].axhline(1.0, ls=":", color=INK2, lw=1)
        ax[0].set_ylabel(r"$|G_m|$"), ax[0].legend(ncol=M, fontsize=8)
        ax[1].set_ylabel(r"arg $G_m$ (deg)"), ax[1].set_xlabel(r"t ($\omega_p^{-1}$)")
        ax[0].set_title("Applied feedback gains (G = 1: cancel the self-field)")
        fig.savefig(run.plot("feedback_gains.png"))
        plt.close(fig)

    # ---- standard plotting suite
    if args.no_anim:
        pic_c = plotting_no_anim(pic_c)
        pic_u = plotting_no_anim(pic_u)
    plotting.make_plots(pic_c, os.path.join(run.plots_dir, "mppi"), plot_Eext=True)
    plotting.make_plots(pic_u, os.path.join(run.plots_dir, "uncontrolled"), plot_Eext=False)
    if args.snapshots:
        animate_pic.stills(run.dir)
    if args.video:
        animate_pic.main(run.dir)
    print("done", flush=True)


def plotting_no_anim(pic):
    import equinox as eqx
    return eqx.tree_at(lambda s: (s.positions, s.velocities), pic, (None, None),
                       is_leaf=lambda x: x is None)


if __name__ == "__main__":
    main()
