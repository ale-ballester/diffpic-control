"""Verification diagnostics of the Berk-Breizman solver (src/berk_breizman.py) against theory.

Model units: gamma_L = s (the drive), so with s = 1 times are in 1/gamma_L, velocities u in
gamma_L/k (k = 1) and frequencies in gamma_L. L is the half-width of the velocity grid [-L, L].
gamma_lin is the linear rate of the truncated-grid dispersion relation (truncated_growth_rate).
Every figure is a diagnostic (plots/):

  linear_growth.png  (a) |A|(t) from A0 = 1e-10 for four (s, gamma_d, nu_a) cases; (b) the local
                     rate d ln|A|/dt (t >= 1, past the start-up transient) against gamma_lin.
  saturation.png     omega_b/gamma_lin(t), collisionless and undamped, at two velocity resolutions
                     (gamma_lin of each grid), against the single-wave trapping value 3.2: same
                     saturation level; the nonlinear oscillations dephase after t ~ 20.
  phase_space.png    perturbation g(xi, u) at the first saturation peak and at the end of the same
                     run (trapping island), and the xi-averaged total F = s u + <g> (flattening).
  budget.png         momentum-wave budget d/dt[P + (pi^2/2)|A|^2] = -pi^2 gamma_d |A|^2 - nu_a P.
                     Relative residual = (P + (pi^2/2)|A|^2 - Q0 + int sink dt) divided by
                     max|P - P0| + max|int sink dt|. (a) vs t: ~2e-4 without drive (O(dt^2)
                     splitting error), growing to 0.1 with drive; (b) max over t <= 6 vs dt for
                     three L with drive, without and with drive_taper = 4 (exact source
                     along characteristics): the taper removes the edge leak and the
                     defect falls as dt^2.
  convergence.png    relative error |A - A_ref|/|A_ref| + max|g - g_ref|/max|g_ref| at t = 0.96
                     against a dt = 0.005 reference (s = 0): second order.
  regimes.png        |A|(t) of the three theory cells of the regime classifier; text at the end of
                     each curve: the classifier's verdict (runaway drawn up to the bound).
  frequency_shift.png  delta_omega = -d arg A/dt of a clump at u0 (s = 0) against k u0.

Run on a CPU compute node (repository root):
    JAX_PLATFORMS=cpu python src/bb_solver_diagnostics.py --name bb_solver_diagnostics
Re-plot the saved data of an earlier run into a new run folder (login node):
    python src/bb_solver_diagnostics.py --from-run results/runs/<run> --name <new name>
"""
import argparse
import os

import numpy as np

import plot_style
import runs

plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402  (after the style)

# ----------------------------------------------------------------------------- theory

TRAPPING_RATIO = 3.2            # omega_b / gamma at single-wave saturation (O'Neil et al. 1971)


def truncated_growth_rate(u, s, gamma_d, nu_a):
    """Linear rate on the truncated grid: real root of
    gamma = (s/pi) Gamma sum_j du / (u_j^2 + Gamma^2) - gamma_d, Gamma = gamma + nu_a."""
    ui, du = np.asarray(u)[1:-1], float(u[1] - u[0])
    g = 1.0
    for _ in range(500):
        G = g + nu_a
        g = s / np.pi * G * np.sum(du / (ui ** 2 + G ** 2)) - gamma_d
    return g


def budget_residual(t, A, P, gamma_d, nu_a, dt):
    """Residual of the momentum-wave budget and its scale (max |P - P0| + max |sink integral|)."""
    Q = P + np.pi ** 2 / 2 * np.abs(A) ** 2
    sink = np.pi ** 2 * gamma_d * np.abs(A) ** 2 + nu_a * P
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (sink[1:] + sink[:-1]) * dt)])
    return Q - Q[0] + integral, np.max(np.abs(P - P[0])) + np.max(np.abs(integral))


# ----------------------------------------------------------------------------- simulations

LINEAR_CASES = [(1.0, 0.0, 0.0), (1.0, 0.6, 0.0), (2.0, 0.5, 0.0), (1.0, 0.3, 0.4)]
REGIME_CELLS = [("damped", 1.5, 0.5, 2500), ("steady", 0.7, 2.0, 7500), ("runaway", 0.0, 2.0, 3750)]
BUDGET_DTS = [0.04, 0.02, 0.01, 0.005, 0.0025]
BUDGET_LS = [(16.0, 256), (32.0, 511), (48.0, 766)]
BUDGET_TAPER = 4.0              # drive_taper of the tapered budget runs
ORDER_DTS = [0.16, 0.08, 0.04, 0.02]


def simulate():
    """All simulations; returns {name: dict of arrays} (saved as data/<name>.npz)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import berk_breizman as bb

    def knobs(gamma_d=0.0, nu_a=0.0, nu_f=0.0, nu_d=0.0, drive=1.0):
        f = lambda v: jnp.asarray(v, jnp.float64)
        return bb.BBKnobs(gamma_d=f(gamma_d), nu_a=f(nu_a), nu_f=f(nu_f), nu_d=f(nu_d), drive=f(drive))

    def interior(g):
        g = np.array(g, dtype=float)
        g[0] = g[-1] = 0.0
        return g

    def gaussian(u, c, sigma):
        return np.exp(-(np.asarray(u) - c) ** 2 / (2 * sigma ** 2))

    def history(model, x, k, n):
        """A and P after steps 0..n (index 0: the initial state)."""
        def body(x, _):
            x = model.step(x, 0, k)
            return x, (x.A, bb.momentum(x.g, model.u, model.du, model.dx))
        final, (A, P) = jax.jit(lambda x: jax.lax.scan(body, x, None, length=n))(x)
        A = np.concatenate([[complex(x.A)], np.asarray(A)])
        P = np.concatenate([[float(bb.momentum(x.g, model.u, model.du, model.dx))], np.asarray(P)])
        return final, A, P

    out = {}

    # linear growth from A0 = 1e-10
    d = {}
    for i, (s, gd, na) in enumerate(LINEAR_CASES):
        k = knobs(gamma_d=gd, nu_a=na, drive=s)
        m = bb.BerkBreizman(knobs=k)
        rate = truncated_growth_rate(m.u, s, gd, na)
        n = int(np.ceil((np.log(1e9) / rate + 3) / m.dt))
        _, A = m.run(m.initial_state(1e-10), n, k)
        d[f"absA_{i}"] = np.abs(np.asarray(A))
        d[f"theory_{i}"] = rate
    d["cases"], d["dt"] = np.array(LINEAR_CASES), m.dt
    out["linear_growth"] = d

    # collisionless saturation at two resolutions; snapshots at the first peak and the end
    d = {}
    for nu in (256, 512):
        k = knobs()
        m = bb.BerkBreizman(knobs=k, nu=nu)
        x0 = m.initial_state(1e-3)
        final, A = m.run(x0, 1000, k)
        absA = np.abs(np.asarray(A))
        d[f"absA_{nu}"] = absA
        if nu == 256:
            peak = next(j for j in range(len(absA) - 1) if absA[j] > 1 and absA[j + 1] < absA[j])
            at_peak, _ = m.run(x0, peak + 1, k)
            d["g_peak"], d["g_end"], d["peak_step"] = np.asarray(at_peak.g), np.asarray(final.g), peak + 1
            d["u"], d["xi"] = m.u, m.xi
    d["gamma"], d["dt"] = truncated_growth_rate(bb.BerkBreizman().u, 1.0, 0.0, 0.0), m.dt
    out["saturation"] = d

    # momentum-wave budget: time series at the default grid, then defect vs dt and L
    d = {}
    m = bb.BerkBreizman(knobs=knobs())
    xi = np.asarray(m.xi)
    clump = interior(0.2 * gaussian(m.u, 1.0, 1.5)[:, None] * np.cos(xi)[None, :])
    series = [("drive 0, no sinks", 0.0, 0.0, 0.0, m.initial_state(0.3 + 0j, clump)),
              ("drive 0, sinks", 0.4, 0.3, 0.0, m.initial_state(0.3 + 0j, clump)),
              ("drive 1, sinks", 0.3, 0.2, 1.0, m.initial_state(1e-3)),
              ("drive 1, sinks, taper", 0.3, 0.2, 1.0, m.initial_state(1e-3))]
    for i, (label, gd, na, s, x0) in enumerate(series):
        k = knobs(gamma_d=gd, nu_a=na, drive=s)
        m = bb.BerkBreizman(knobs=k, drive_taper=BUDGET_TAPER if "taper" in label else 0.0)
        _, A, P = history(m, x0, k, 150)
        res, scale = budget_residual(None, A, P, gd, na, m.dt)
        d[f"residual_{i}"], d[f"label_{i}"] = res / scale, label
    d["dt"] = m.dt
    for taper, tag in ((0.0, ""), (BUDGET_TAPER, "_taper")):
        for L, nu in BUDGET_LS:
            defects = []
            for dt in BUDGET_DTS:
                k = knobs(gamma_d=0.3, nu_a=0.2, drive=1.0)
                m = bb.BerkBreizman(knobs=k, L=L, nu=nu, dt=dt, drive_taper=taper)
                _, A, P = history(m, m.initial_state(1e-3), k, int(round(6.0 / dt)))
                res, scale = budget_residual(None, A, P, 0.3, 0.2, dt)
                defects.append(np.max(np.abs(res)) / scale)
            d[f"defect_L{int(L)}{tag}"] = np.array(defects)
    d["budget_dts"], d["budget_Ls"] = np.array(BUDGET_DTS), np.array([L for L, _ in BUDGET_LS])
    out["budget"] = d

    # order of the Strang step against a dt = 0.005 reference (drive 0, compact smooth g)
    k = knobs(gamma_d=0.3, nu_a=0.2, nu_f=0.3, nu_d=0.3, drive=0.0)
    final = {}
    for dt in ORDER_DTS + [0.005]:
        m = bb.BerkBreizman(knobs=k, nu=1024, dt=dt)
        u = np.asarray(m.u)
        g0 = interior(0.1 * gaussian(u, 0.0, 1.5)[:, None] * np.cos(xi + 0.4)[None, :]
                      + 0.05 * gaussian(u, 0.0, 2.0)[:, None])
        f, _ = m.run(m.initial_state(0.5 + 0j, g0), int(round(0.96 / dt)), k)
        final[dt] = (complex(f.A), np.asarray(f.g))
    A_ref, g_ref = final[0.005]
    err = [abs(final[dt][0] - A_ref) / abs(A_ref) + np.max(np.abs(final[dt][1] - g_ref)) / np.max(np.abs(g_ref))
           for dt in ORDER_DTS]
    out["convergence"] = {"dts": np.array(ORDER_DTS), "error": np.array(err)}

    # regime classifier on the theory cells
    d = {}
    for i, (expect, gd, na, n) in enumerate(REGIME_CELLS):
        k = knobs(gamma_d=gd, nu_a=na)
        m = bb.BerkBreizman(knobs=k)
        _, A = m.run(m.initial_state(1e-3), n, k)
        A = np.asarray(A)
        d[f"absA_{i}"], d[f"verdict_{i}"] = np.abs(A), bb.classify_regime(jnp.asarray(A), m.dt, m.L)
        d[f"expect_{i}"], d[f"knobs_{i}"] = expect, np.array([gd, na])
    d["dt"], d["runaway_amplitude"] = m.dt, (0.4 * m.L) ** 2
    out["regimes"] = d

    # clump at u0 = 2: delta_omega = -d arg A/dt = u0
    k = knobs(drive=0.0)
    m = bb.BerkBreizman(knobs=k)
    j0 = int(round((2.0 + m.L) / m.du))
    g0 = np.zeros((m.nu, m.nx))
    g0[j0] = 1e-6 * np.cos(np.asarray(m.xi))
    J0 = complex(bb.mode_current(jnp.asarray(g0), m.xi, m.du))
    _, A = m.run(m.initial_state(2 / np.pi * J0 / (1j * float(m.u[j0])), g0), 250, k)
    out["frequency_shift"] = {"dw": np.asarray(bb.frequency_shift(A, m.dt)), "u0": float(m.u[j0]),
                              "dt": m.dt}
    return out


# ----------------------------------------------------------------------------- figures

SMALL, TITLE, REF = plot_style.LEGEND_SMALL, plot_style.PANEL_TITLE, plot_style.REF_LW
T_LABEL = r"$t$ [$\gamma_L^{-1}$]"
# budget time series: (s, gamma_d, nu_a), in the order of simulate()
BUDGET_SERIES = [(0.0, 0.0, 0.0), (0.0, 0.4, 0.3), (1.0, 0.3, 0.2), (1.0, 0.3, 0.2)]


def _t(n, dt, first=1):
    return dt * np.arange(first, first + n)


def _knob_label(s, gd, na):
    return rf"$s={s:g},\ \gamma_d={gd:g},\ \nu_a={na:g}$"


def plot_linear_growth(d, run):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    dt = float(d["dt"])
    for i, (s, gd, na) in enumerate(d["cases"]):
        absA, rate = d[f"absA_{i}"], float(d[f"theory_{i}"])
        t = _t(len(absA), dt)
        c = plot_style.SERIES[i]
        ax[0].semilogy(t, absA, color=c, label=_knob_label(s, gd, na))
        keep = t >= 1.0                                    # past the start-up transient
        ax[1].plot(t[keep], np.gradient(np.log(absA), dt)[keep], color=c)
        ax[1].axhline(rate, color=c, ls="--", lw=REF)
    ax[1].plot([], [], color=plot_style.INK2, ls="--", lw=REF, label="truncated-grid theory")
    ax[0].set_ylabel(r"mode amplitude $|A|$")
    ax[0].set_title("(a) amplitude", fontsize=TITLE)
    ax[0].legend(fontsize=SMALL, loc="lower right")
    ax[1].set_ylabel(r"local rate $d\ln|A|/dt$ [model units]")
    ax[1].set_title(r"(b) local growth rate ($t \geq 1$)", fontsize=TITLE)
    ax[1].set_ylim(top=1.55)
    ax[1].legend(fontsize=SMALL, loc="upper right")
    for a in ax:
        a.set_xlabel(r"$t$ [model units]")
    fig.savefig(run.plot("linear_growth.png"))
    plt.close(fig)


def plot_saturation(d, run):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    dt = float(d["dt"])
    for i, nu in enumerate((256, 512)):
        absA = d[f"absA_{nu}"]
        gamma = truncated_growth_rate(np.linspace(-16.0, 16.0, nu), 1.0, 0.0, 0.0)   # per grid
        ax.plot(_t(len(absA), dt), np.sqrt(absA) / gamma, color=plot_style.SERIES[i],
                ls="-" if nu == 256 else "--", label=f"$N_u = {nu}$")
    ax.axhline(TRAPPING_RATIO, color=plot_style.INK2, ls=":", lw=REF,
               label=r"$\omega_b = 3.2\,\gamma_{\rm lin}$")
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(r"$\omega_b / \gamma_{\rm lin}$")
    ax.legend(fontsize=SMALL)
    fig.savefig(run.plot("saturation.png"))
    plt.close(fig)


def plot_phase_space(d, run):
    u, xi, dt = d["u"], d["xi"], float(d["dt"])
    sel = np.abs(u) <= 8
    fig = plt.figure(figsize=(13, 4.2))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8])
    ax0 = fig.add_subplot(grid[0])
    ax = [ax0, fig.add_subplot(grid[1], sharey=ax0), fig.add_subplot(grid[2])]
    vmax = max(np.abs(d["g_peak"][sel]).max(), np.abs(d["g_end"][sel]).max())
    t_peak, t_end = int(d["peak_step"]) * dt, len(d["absA_256"]) * dt
    for a, g, t, tag in ((ax[0], d["g_peak"], t_peak, "(a) first peak"), (ax[1], d["g_end"], t_end, "(b) end")):
        im = a.pcolormesh(xi, u[sel], g[sel], cmap=plot_style.CMAP_DIVERGING, vmin=-vmax, vmax=vmax,
                          shading="nearest", rasterized=True)
        a.set_title(rf"{tag}, $t = {t:.1f}\,\gamma_L^{{-1}}$", fontsize=TITLE)
        a.set_xlabel(r"wave phase $\xi$")
        plot_style.image_panel(a)
    ax[1].tick_params(labelleft=False)
    ax[0].set_ylabel(r"$u$ [$\gamma_L/k$]")
    fig.colorbar(im, ax=ax[:2], label=r"perturbation $g(\xi, u)$", shrink=0.9)
    ax[2].plot(u[sel], u[sel], color=plot_style.INK2, ls="--", lw=REF, label=r"$t = 0$: $F = s u$")
    ax[2].plot(u[sel], u[sel] + d["g_peak"][sel].mean(1), color=plot_style.SERIES[0], label="first peak")
    ax[2].plot(u[sel], u[sel] + d["g_end"][sel].mean(1), color=plot_style.SERIES[1], label="end")
    ax[2].set_xlabel(r"$u$ [$\gamma_L/k$]")
    ax[2].set_ylabel(r"$F = s u + \langle g\rangle_\xi$")
    ax[2].set_title("(c) flattening at the resonance", fontsize=TITLE)
    ax[2].legend(fontsize=SMALL)
    fig.savefig(run.plot("phase_space.png"))
    plt.close(fig)


def plot_budget(d, run):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    dt = float(d["dt"])
    for i, knobs in enumerate(BUDGET_SERIES):
        r = np.abs(d[f"residual_{i}"])
        t = dt * np.arange(len(r))
        taper = rf", taper {BUDGET_TAPER:g}" if i == 3 else ""
        ax[0].semilogy(t[1:], r[1:], color=plot_style.SERIES[i], ls=["-", "--", "-", "-"][i],
                       label=_knob_label(*knobs) + taper)
    ax[0].set_xlabel(T_LABEL)
    ax[0].set_ylabel("|relative budget residual|")
    ax[0].set_title(r"(a) $L = 16$, $\Delta t = 0.04$", fontsize=TITLE)
    ax[0].legend(fontsize=SMALL)
    dts = d["budget_dts"]
    for i, L in enumerate(d["budget_Ls"]):
        ax[1].loglog(dts, d[f"defect_L{int(L)}"], "osd"[i] + "-", color=plot_style.SERIES[4 + i],
                     label=f"$L = {L:g}$, no taper")
        ax[1].loglog(dts, d[f"defect_L{int(L)}_taper"], "osd"[i] + "--", color=plot_style.SERIES[4 + i],
                     mfc="none", label=f"$L = {L:g}$, taper {BUDGET_TAPER:g}")
    ref = d[f"defect_L{int(d['budget_Ls'][-1])}_taper"][0] * (dts / dts[0]) ** 2
    ax[1].loglog(dts, ref, color=plot_style.INK2, ls="--", lw=REF, label=r"$\propto \Delta t^2$")
    ax[1].set_xticks(dts, [f"{v:g}" for v in dts])
    ax[1].minorticks_off()
    ax[1].set_xlabel(r"$\Delta t$ [$\gamma_L^{-1}$]")
    ax[1].set_ylabel("max |relative budget residual|")
    ax[1].set_title(r"(b) $s = 1$, $\gamma_d = 0.3$, $\nu_a = 0.2$, $t \leq 6$", fontsize=TITLE)
    ax[1].legend(fontsize=SMALL, ncol=2)
    fig.savefig(run.plot("budget.png"))
    plt.close(fig)


def plot_convergence(d, run):
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    dts, err = d["dts"], d["error"]
    ax.loglog(dts, err, "o-", color=plot_style.SERIES[0], label=r"Strang step, $s = 0$")
    ax.loglog(dts, err[-1] * (dts / dts[-1]) ** 2, color=plot_style.INK2, ls="--", lw=REF,
              label=r"$\propto \Delta t^2$")
    ax.set_xticks(dts, [f"{v:g}" for v in dts])
    ax.minorticks_off()
    ax.set_xlabel(r"$\Delta t$ [$\gamma_L^{-1}$]")
    ax.set_ylabel(r"relative error of $(A, g)$ at $t = 0.96$")
    ax.legend(fontsize=SMALL)
    fig.savefig(run.plot("convergence.png"))
    plt.close(fig)


def plot_regimes(d, run):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    dt, bound = float(d["dt"]), float(d["runaway_amplitude"])
    for i in range(3):
        absA = d[f"absA_{i}"]
        t = _t(len(absA), dt)
        past = np.nonzero(absA > bound)[0]
        stop = past[0] + 1 if len(past) else len(absA)       # runaway: up to the first crossing
        gd, na = d[f"knobs_{i}"]
        c = plot_style.SERIES[i]
        ax.semilogy(t[:stop], absA[:stop], color=c, label=rf"$\gamma_d={gd:g},\ \nu_a={na:g}$")
        mark = "" if str(d[f"verdict_{i}"]) == str(d[f"expect_{i}"]) else f" (expected {d[f'expect_{i}']})"
        ax.annotate(f"{d[f'verdict_{i}']}{mark}", (t[stop - 1], absA[stop - 1]), xytext=(4, -4),
                    textcoords="offset points", color=c, fontsize=SMALL, va="top")
    ax.axhline(bound, color=plot_style.INK2, ls=":", lw=REF, label=r"runaway bound $|A| = (0.4L)^2$")
    ax.set_xlim(right=ax.get_xlim()[1] * 1.12)
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(r"mode amplitude $|A|$")
    ax.set_title(r"$s = 1$, $L = 16$; text: classifier verdict", fontsize=TITLE)
    ax.legend(fontsize=SMALL, loc="center right")
    fig.savefig(run.plot("regimes.png"))
    plt.close(fig)


def plot_frequency_shift(d, run):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    dw, dt, u0 = d["dw"], float(d["dt"]), float(d["u0"])
    ax.plot(_t(len(dw), dt), dw, color=plot_style.SERIES[0], label=r"$-\,d\arg A/dt$")
    ax.axhline(u0, color=plot_style.INK2, ls="--", lw=REF, label=rf"$k u_0 = {u0:.3f}$")
    ax.set_ylim(u0 * 0.99, u0 * 1.01)
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(r"$\delta\omega$ [$\gamma_L$]")
    ax.legend(fontsize=SMALL)
    fig.savefig(run.plot("frequency_shift.png"))
    plt.close(fig)


PLOTS = {"linear_growth": [plot_linear_growth], "saturation": [plot_saturation, plot_phase_space],
         "budget": [plot_budget], "convergence": [plot_convergence], "regimes": [plot_regimes],
         "frequency_shift": [plot_frequency_shift]}


def summarize(data):
    lin = data["linear_growth"]
    sat = data["saturation"]
    peak = lambda a: next(a[j] for j in range(len(a) - 1) if a[j] > 1 and a[j + 1] < a[j])
    return {
        "linear_rate_theory": [float(lin[f"theory_{i}"]) for i in range(len(LINEAR_CASES))],
        "saturation_omega_b_over_gamma": float(np.sqrt(peak(sat["absA_256"])) / sat["gamma"]),
        "budget_defect_L16_dt0.04": float(data["budget"]["defect_L16"][0]),
        "budget_defect_L16_dt0.0025": float(data["budget"]["defect_L16"][-1]),
        "strang_error_ratio_0.08_over_0.04": float(data["convergence"]["error"][1] / data["convergence"]["error"][2]),
        "regime_verdicts": [str(data["regimes"][f"verdict_{i}"]) for i in range(3)],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", default="bb_solver_diagnostics")
    p.add_argument("--description", default="Verification diagnostics of the JAX Berk-Breizman "
                   "solver against linear theory, trapping saturation, the momentum-wave budget, "
                   "time-step convergence, the regime classifier and clump frequency shift.")
    p.add_argument("--from-run", default=None, help="re-plot the data/ of this run (no simulation)")
    a = p.parse_args()
    run = runs.create_run(a.name, {"from_run": a.from_run, "linear_cases": LINEAR_CASES,
                                   "regime_cells": REGIME_CELLS, "budget_dts": BUDGET_DTS,
                                   "budget_Ls": BUDGET_LS, "budget_taper": BUDGET_TAPER, "order_dts": ORDER_DTS, "x64": True},
                          a.description)
    if a.from_run:
        src = runs.open_run(a.from_run)
        data = {k: dict(np.load(src.data(f"{k}.npz"))) for k in PLOTS}
        for k, d in data.items():
            np.savez(run.data(f"{k}.npz"), **d)
    else:
        data = simulate()
        for k, d in data.items():
            np.savez(run.data(f"{k}.npz"), **d)
    for k, fns in PLOTS.items():
        for fn in fns:
            fn(data[k], run)
    run.write_summary(summarize(data))
    print(run.dir)


if __name__ == "__main__":
    main()
