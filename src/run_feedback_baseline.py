"""
Controllability check / baseline for the two-stream problem: proportional feedback that
opposes the self-consistent field in the actuated modes,

    E_ext(x) = sum_{m=1..M} Re(c_m e^{i k_m x}),   c_m = clip(-g * a_m, +-u_max)  (Re, Im separately)

where a_m is the complex real-space amplitude of the self-field in mode m (from the previous
step's density, i.e. one step of delay), and u_max is the same per-component amplitude bound
as FourierModeActuator(norm="amplitude"). Same plant, initial state and diagnostics as
main_mppi.py. Outputs: one run folder results/runs/<date>_<name>/ (runs.py) with
plots/feedback_energy.png, summary.json and data/series.npz.
"""
import argparse
import json
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
ap = argparse.ArgumentParser()
ap.add_argument("--gains", default="0.25,0.5,1.0,2.0")
ap.add_argument("--u-max", type=float, default=0.5)
ap.add_argument("--n-modes", type=int, default=4)
ap.add_argument("--t-total", type=float, default=20.0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--eps-pos", type=float, default=1e-2)
ap.add_argument("--pert-mode", type=int, default=1)
ap.add_argument("--name", default="pic_feedback_baseline", help="run folder results/runs/<date>_<name>")
ap.add_argument("--description", default="Fixed proportional feedback on modes 1..n, one run per gain.")
args = ap.parse_args()

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_config import load_config
from runs import create_run
from pic_control import PICSimulation
from costs import ModeEnergyCost
import plot_style
from plot_style import ENTITY, INK2, SERIES

plot_style.apply()


def main():
    run = create_run(args.name, vars(args), args.description)
    p = load_config("1d1v")
    sim = PICSimulation(p.dim, p.boxsize, p.N_particles, p.N_mesh, p.n0, p.vb, p.vth, p.dt, args.t_total)
    N = sim.N_mesh[0]
    n_steps = int(round(args.t_total / p.dt))
    cost = ModeEnergyCost(sim, list(range(1, args.n_modes + 1)))
    x0 = sim.create_y0(jax.random.key(args.seed), eps_pos=args.eps_pos, mode=args.pert_mode)
    M = args.n_modes
    cell_vol = float(np.prod(np.asarray(sim.dx)))

    @jax.jit
    def rollout(g):
        def feedback(rho):
            E, _ = sim.poisson_solver(rho)
            a = 2.0 * jnp.fft.rfft(E[:, 0])[1:M + 1] / N              # complex amplitudes
            c = -g * a
            c = jax.lax.complex(jnp.clip(c.real, -args.u_max, args.u_max),
                                jnp.clip(c.imag, -args.u_max, args.u_max))
            spec = jnp.zeros(N // 2 + 1, dtype=c.dtype).at[1:M + 1].set(c * N / 2.0)
            return jnp.fft.irfft(spec, n=N)[:, None]

        def body(x, n):
            u = feedback(x[3])
            x = sim.step(x, n, u)
            E, _ = sim.poisson_solver(x[3])
            W = 0.5 * cell_vol * jnp.sum(E ** 2)
            return x, (cost.mode_energy(x[3]), W, 0.5 * cell_vol * jnp.sum(u ** 2))
        return jax.lax.scan(body, x0, jnp.arange(n_steps))[1]

    ts = p.dt * np.arange(1, n_steps + 1)
    res = {}
    Wm0, Wt0, _ = jax.device_get(rollout(0.0))                     # g = 0: uncontrolled
    res["uncontrolled"] = dict(W_field_final=float(Wt0[-1]), W_field_max=float(Wt0.max()),
                               W_cost_modes_mean=float(Wm0.mean()))
    series = {"ts": ts, "W_field_unc": np.asarray(Wt0), "W_modes_unc": np.asarray(Wm0)}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(ts, np.asarray(Wt0), color=ENTITY["Uncontrolled"], label="Uncontrolled")
    for g, col in zip([float(s) for s in args.gains.split(",")], SERIES[0:1] + SERIES[3:]):
        Wm, Wt, We = jax.device_get(rollout(g))
        series[f"W_field_g{g:g}"], series[f"W_modes_g{g:g}"] = np.asarray(Wt), np.asarray(Wm)
        res[f"g={g}"] = dict(W_field_final=float(Wt[-1]), W_field_max=float(Wt.max()),
                             W_cost_modes_mean=float(Wm.mean()), W_ext_mean=float(We.mean()))
        ax.semilogy(ts, Wt, color=col, label=f"feedback g={g:g}")
        print(g, res[f"g={g}"], flush=True)
    ax.set_xlabel(r"t ($\omega_p^{-1}$)"), ax.set_ylabel(r"total field energy $\frac{1}{2}\int E^2 dx$")
    ax.set_title(f"Proportional feedback on modes 1-{M} (|coefficient| <= {args.u_max})")
    ax.legend(fontsize=8)
    fig.savefig(run.plot("feedback_energy.png"))
    plt.close(fig)
    run.write_summary(res)
    np.savez(run.data("series.npz"), **series)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
