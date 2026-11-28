"""
Side-by-side animation of a main_mppi.py run (needs --save-phase):
  top    : phase space (x, v) of the uncontrolled plasma (left) and the controlled one (right)
  bottom : total field energy of both runs, plus the applied feedback gains |G_m| (feedback
           runs) or the external-field energy (open-loop runs), with a moving time marker.

    python src/animate_pic.py results/runs/<run> [--stills-only]
        ->  <run>/plots/phase_snapshots.png and <run>/plots/control_animation.mp4
main_mppi.py calls the same functions with --snapshots / --video.
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

import plot_style
from runs import open_run
from plot_style import ENTITY, INK2, SERIES

plot_style.apply()
BEAM = (SERIES[0], SERIES[1])          # +v_b beam, -v_b beam


def main(run_dir, fps=15, stride=1):
    run = open_run(run_dir)
    ph = np.load(run.data("phase.npz"))
    res = np.load(run.data("results.npz"))
    cfg = run.params()
    ts = ph["ts"]
    L = float(ph["boxsize"])
    beam = ph["beam"]
    vmax = 1.05 * float(max(np.abs(ph["vel_unc"]).max(), np.abs(ph["vel_mppi"]).max()))

    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.35, 1), hspace=0.32, wspace=0.18)
    ax_u, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_e, ax_g = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    scat = {}
    for ax, key, title in ((ax_u, "unc", "Uncontrolled"), (ax_c, "mppi", "MPPI feedback control")):
        ax.set_xlim(0, L), ax.set_ylim(-vmax, vmax)
        ax.set_xlabel("x"), ax.set_ylabel("v"), ax.set_title(title)
        ax.grid(False)
        scat[key] = [ax.scatter([], [], s=0.25, color=BEAM[b], alpha=0.6, rasterized=True)
                     for b in (0, 1)]

    ax_e.semilogy(res["ts"], res["W_field_unc"], color=ENTITY["Uncontrolled"], label="uncontrolled")
    ax_e.semilogy(res["ts"], res["W_field_mppi"], color=ENTITY["MPPI"], label="MPPI control")
    ax_e.set_xlabel(r"t ($\omega_p^{-1}$)"), ax_e.set_ylabel(r"field energy $\frac{1}{2}\int E^2dx$")
    ax_e.legend(fontsize=8, loc="upper left")
    mark_e = ax_e.axvline(0, color=INK2, lw=1)

    if cfg.get("feedback"):
        G = res["applied_params"][:, :, 0]
        M = cfg["n_modes"]
        absG = np.abs(G[:, :M] + 1j * G[:, M:])
        tg = np.arange(1, len(G) + 1) * cfg["horizon_time"] / cfg["horizon"]
        for m in range(M):
            ax_g.plot(tg, absG[:, m], color=SERIES[m], label=f"m={m + 1}")
        ax_g.axhline(1.0, ls=":", color=INK2, lw=1)
        ax_g.set_ylabel(r"feedback gain $|G_m|$"), ax_g.legend(ncol=M, fontsize=8)
    else:
        ax_g.semilogy(res["ts"][1:], np.maximum(res["W_ext"][1:], 1e-12), color=ENTITY["LQR"])
        ax_g.set_ylabel("external-field energy")
    ax_g.set_xlabel(r"t ($\omega_p^{-1}$)")
    mark_g = ax_g.axvline(0, color=INK2, lw=1)
    title = fig.suptitle("")

    def update(i):
        for key in ("unc", "mppi"):
            x, v = ph[f"pos_{key}"][i], ph[f"vel_{key}"][i]
            for b in (0, 1):
                sel = beam == bool(b)
                scat[key][b].set_offsets(np.column_stack([x[sel], v[sel]]))
        mark_e.set_xdata([ts[i], ts[i]]), mark_g.set_xdata([ts[i], ts[i]])
        title.set_text(f"Two-stream instability, t = {ts[i]:.1f}")
        return []

    frames = range(0, len(ts), stride)
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    out = run.plot("control_animation.mp4")
    anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=4000), dpi=110)
    plt.close(fig)
    print(f"saved {out}")
    return out


def stills(run_dir, times=(0.0, 10.0, 15.0, 20.0)):
    """Grid of phase-space snapshots (uncontrolled top row, controlled bottom row)."""
    run = open_run(run_dir)
    ph = np.load(run.data("phase.npz"))
    ts, beam, L = ph["ts"], ph["beam"], float(ph["boxsize"])
    vmax = 1.05 * float(max(np.abs(ph["vel_unc"]).max(), np.abs(ph["vel_mppi"]).max()))
    fig, ax = plt.subplots(2, len(times), figsize=(3.4 * len(times), 6), sharex=True, sharey=True)
    for j, tq in enumerate(times):
        i = int(np.argmin(np.abs(ts - tq)))
        for r, key, lab in ((0, "unc", "uncontrolled"), (1, "mppi", "MPPI")):
            for b in (0, 1):
                sel = beam == bool(b)
                ax[r, j].scatter(ph[f"pos_{key}"][i][sel], ph[f"vel_{key}"][i][sel], s=0.15,
                                 color=BEAM[b], alpha=0.5, rasterized=True)
            ax[r, j].set_xlim(0, L), ax[r, j].set_ylim(-vmax, vmax), ax[r, j].grid(False)
            ax[r, j].set_title(f"{lab}, t = {ts[i]:.0f}", fontsize=9)
    for r in range(2):
        ax[r, 0].set_ylabel("v")
    for j in range(len(times)):
        ax[1, j].set_xlabel("x")
    out = run.plot("phase_snapshots.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    d = sys.argv[1]
    stills(d)
    if "--stills-only" not in sys.argv[2:]:
        main(d)
