import os
import itertools
import math
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from IPython.display import HTML


def _maybe_save_or_show(fig, save_path=None, dpi=200):
    """If save_path is None -> show; else save and close."""
    if save_path is None:
        plt.show()
    else:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def plot_pde_solution(y, dy, extent, name="", label="", varnames=None, save_path=None):
    if varnames is None: varnames = ["",""]

    # --- heatmap (PDE-style) ---
    fig = plt.figure(figsize=(8, 4))
    im = plt.imshow(
        y,
        origin="lower",                 # puts early time at bottom
        aspect="auto",                  # avoid squishing
        extent=[extent[0,0], extent[0,-1] + dy, extent[1,0], extent[1,-1]],
        interpolation="nearest",         # or "bilinear" if you prefer smoother look
    )
    plt.xlabel(varnames[0])
    plt.ylabel(varnames[1])
    plt.title(name)
    plt.colorbar(im, label=label)
    plt.tight_layout()

    _maybe_save_or_show(fig, save_path=save_path)

def _select_particles_xv_in_band(pic,x0,i,j):
    x = pic.positions[:, i]
    v = pic.velocities[:, j]
    # periodic distance
    dist = jnp.minimum(jnp.mod(x - x0, pic.boxsize[i]), jnp.mod(x0 - x, pic.boxsize[i]))
    mask = dist <= (pic.dx / 2.0)
    return x[mask], v[mask]

def scatter_animation(
    ts,
    history1,
    history2,
    lim1,
    lim2,
    Nh=0,
    fps=30,
    k=1,
    varnames=None,
    save_path=None,
    title_fmt="t = {t:.1f}",
):
    """
    Creates a 2D scatter plot animation using selected particle variables.

    Parameters
    ----------
    ts          : (Nt,) array
    history1.   : (Nt, Np) array
    history2.   : (Nt, Np) array
    lim1        : tuple # (min1, max1)
    lim2        : tuple # (min2, max2)
    Nh          : int   # first Nh particles blue, rest red
    fps         : int   # frames per second
    k           : int   # downsample factor for frames
    save_path   : str or None, e.g. "simulation.mp4"
    title_fmt   : str
    """
    Nt, Np = history1.shape
    assert history2.shape == (Nt, Np), "1 and 2 shapes must match"

    if varnames is None: varnames = ["",""]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(*lim1)
    ax.set_ylim(*lim2)
    ax.set_xlabel(varnames[0])
    ax.set_ylabel(varnames[1])

    sc_blue = ax.scatter([], [], s=0.4, color="blue", alpha=0.5)
    sc_red  = ax.scatter([], [], s=0.4, color="red",  alpha=0.5)

    empty_offsets = np.empty((0, 2), dtype=float)  # <-- key fix

    def init():
        sc_blue.set_offsets(empty_offsets)
        sc_red.set_offsets(empty_offsets)
        ax.set_title(title_fmt.format(t=ts[0]))
        return sc_blue, sc_red

    def update(t):
        # Build offsets as (N,2) arrays
        blue_offsets = np.column_stack([history1[t, :Nh], history2[t, :Nh]]) if Nh > 0 else empty_offsets
        red_offsets  = np.column_stack([history1[t, Nh:], history2[t, Nh:]]) if Nh < Np else empty_offsets

        sc_blue.set_offsets(blue_offsets)
        sc_red.set_offsets(red_offsets)
        ax.set_title(title_fmt.format(t=ts[t]))
        return sc_blue, sc_red

    # interval expects milliseconds; ensure it's an int
    frames = range(0, Nt, k)
    anim = FuncAnimation(fig, update, frames=frames, init_func=init,
                         blit=True, interval=int(1000 / fps))

    if save_path:
        # Requires ffmpeg installed
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        writer = FFMpegWriter(fps=fps, bitrate=-1)
        anim.save(save_path, writer=writer)
        print(f"Saved animation to {save_path}")

    plt.close(fig)  # avoid duplicate static image
    return #HTML(anim.to_jshtml())

def plot_diagnostics(pic,eps=1e-12,save_path=None):
    ts = pic.ts
    cell_vol = jnp.prod(pic.dx)
    w0 = (pic.n0) * (jnp.prod(pic.boxsize) / pic.N_particles)
    rho = pic.rho # number density
    spatial_axes = tuple([i+1 for i in range(pic.dim)])
    number = cell_vol * jnp.sum(rho,axis=spatial_axes)
    momentum = pic.m * cell_vol * jnp.sum(pic.momentum,axis=spatial_axes)
    kinetic = 0.5 * pic.m * cell_vol * jnp.sum(jnp.abs(pic.energy),axis=spatial_axes)
    potential = 0.5 * pic.eps0 * cell_vol * jnp.sum(jnp.linalg.norm(pic.E_field,axis=-1)**2,axis=spatial_axes).squeeze()
    energy = kinetic + potential

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    ax = axes
    
    ax[0, 0].plot(np.array(ts), np.array(number))
    ax[0, 0].set_title("Total number (∫rho)")
    ax[0, 0].set_ylabel("N")

    number_rel = (number - number[0]) / (jnp.abs(number[0]) + eps)
    ax[0, 1].plot(np.array(ts), np.array(number_rel))
    ax[0, 1].set_title("Relative number drift")
    ax[0, 1].set_ylabel("(N-N0)/|N0|")

    for i in range(pic.dim):
        ax[1, 0].plot(np.array(ts), np.array(momentum[...,i]), label=f"P_{i+1}")
        #ax[1, 0].plot(np.array(ts), np.array(momentum_particles[...,i]), label=f"P_{i+1} (particles)")
    ax[1, 0].set_title("Momentum")
    ax[1, 0].set_ylabel("P")
    ax[1, 0].legend()
    
    ax[1, 1].plot(np.array(ts), np.array(energy), label="Total")
    ax[1, 1].set_title("Total Energy")
    ax[1, 1].set_ylabel("Energy")
    ax[1, 1].legend()

    E_rel = (energy - energy[0]) / (jnp.abs(energy[0]) + eps)
    ax[2, 0].plot(np.array(ts), np.array(E_rel))
    ax[2, 0].set_title("Relative total energy drift")
    ax[2, 0].set_ylabel("(E-E0)/|E0|")
    ax[2, 0].set_xlabel("t")

    ax[2, 1].plot(np.array(ts), np.array(kinetic), label="Kinetic")
    #ax[2, 1].plot(np.array(ts), np.array(kinetic_particles), label="Kinetic (particles)")
    ax[2, 1].set_title("Kinetic Energy")
    ax[2, 1].set_ylabel(r"K")
    ax[2, 1].set_xlabel("t")
    ax[2, 1].legend()

    ax[3, 0].plot(np.array(ts), np.array(potential), label="Field")
    ax[3, 0].set_title("Potential Energy")
    ax[3, 0].set_ylabel(r"V")
    ax[3, 0].set_xlabel("t")

    plt.tight_layout()
    _maybe_save_or_show(fig, save_path=save_path)

def plot_mode_diagnostics(
    pic,
    field,
    field_name="",
    vector_field=False,
    modes=((1,0),(0,1),(1,1),(0,2),(2,0),(1,2),(2,1),(2,2)),
    zero_mean=True,
    save_path=None,
    eps=1e-12,
):
    """
    Extra mode diagnostics:
      (1) |A_k(t)| for selected modes (like your existing function)
      (2) growth rate gamma_k(t) = d/dt log(|A_k|)
      (3) low-vs-high spectral energy ratio over time

    Works for nD periodic grids using fftn.
    """
    ts = np.asarray(pic.ts)
    Nt = ts.shape[0]
    dim = int(pic.dim)
    N_mesh = tuple(int(n) for n in pic.N_mesh)

    # Normalize modes format for 1D convenience
    if dim == 1 and len(modes) > 0 and isinstance(modes[0], (int, np.integer)):
        modes = [(int(m),) for m in modes]

    def get_field(t):
        a = field[t]
        if vector_field:
            a = jnp.sqrt(jnp.sum(a**2, axis=-1))
        a = a.astype(jnp.result_type(float))
        if zero_mean:
            a = a - jnp.mean(a)
        return a

    # --- collect selected mode amplitudes ---
    amps = []
    labels = []
    for ms in modes:
        labels.append("(" + ",".join(str(m) for m in ms) + ")")
        c = jnp.zeros((Nt,), dtype=jnp.result_type(float))
        for t in range(Nt):
            A = jnp.fft.fftn(get_field(t))
            c = c.at[t].set(jnp.abs(A[ms]))
        amps.append(c)

    # --- compute growth rates gamma_k(t) via finite differences ---
    dt = float(ts[1] - ts[0]) if Nt >= 2 else 1.0
    gammas = []
    for c in amps:
        logc = jnp.log(c + eps)
        # central diff interior, one-sided at ends
        g = jnp.zeros_like(logc)
        if Nt >= 3:
            g = g.at[1:-1].set((logc[2:] - logc[:-2]) / (2*dt))
            g = g.at[0].set((logc[1] - logc[0]) / dt)
            g = g.at[-1].set((logc[-1] - logc[-2]) / dt)
        elif Nt == 2:
            g = (logc[1] - logc[0]) / dt * jnp.ones_like(logc)
        gammas.append(g)

    # --- banded spectral energy ratio: high/low ---
    # Define |k| using FFT index radii (grid units). Cheap + dimension-agnostic.
    # Build radius array once.
    grids = []
    for n in N_mesh:
        k = jnp.fft.fftfreq(n) * n  # integer-ish frequencies (…,-2,-1,0,1,2,…)
        grids.append(k)
    kk = jnp.meshgrid(*grids, indexing="ij")
    k2 = jnp.zeros(N_mesh, dtype=jnp.result_type(float))
    for d in range(dim):
        k2 = k2 + kk[d].astype(jnp.result_type(float)) ** 2
    kr = jnp.sqrt(k2)

    # Choose threshold: roughly first "shell" beyond the unit directions
    k0 = 2.0
    low_mask = (kr <= k0)
    high_mask = (kr > k0)

    ratio = jnp.zeros((Nt,), dtype=jnp.result_type(float))
    for t in range(Nt):
        A = jnp.fft.fftn(get_field(t))
        P = jnp.abs(A) ** 2
        low = jnp.sum(P * low_mask)
        high = jnp.sum(P * high_mask)
        ratio = ratio.at[t].set(high / (low + eps))

    # --- plot: 3 rows, 1 column ---
    fig, ax = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

    # (1) amplitudes
    for c, lab in zip(amps, labels):
        ax[0].plot(ts, np.array(c), label=lab)
    ax[0].set_title(f"Selected mode amplitudes ({field_name})")
    ax[0].set_ylabel(r"$|A_k(t)|$")
    ax[0].legend()

    # (2) growth rates
    for g, lab in zip(gammas, labels):
        ax[1].plot(ts, np.array(g), label=lab)
    ax[1].axhline(0.0, linewidth=1.0)
    ax[1].set_title("Instantaneous growth rates")
    ax[1].set_ylabel(r"$\gamma_k(t)=\frac{d}{dt}\log |A_k(t)|$")
    ax[1].legend()

    # (3) spectral ratio
    ax[2].plot(ts, np.array(ratio))
    ax[2].set_title(r"Spectral transfer proxy: $E_{\mathrm{high}}/E_{\mathrm{low}}$")
    ax[2].set_ylabel("ratio")
    ax[2].set_xlabel("t")

    plt.tight_layout()
    _maybe_save_or_show(fig, save_path=save_path)

def make_plots(
    pic,
    out_dir: str,
    *,
    plot_Eext=False,
    modes=None,
    zero_mean: bool = True,
    semilogy: bool = True,
    fps: int = 30,
    frame_stride: int = 2,
):
    """
    Minimal plotting suite for nDnV PIC simulations.

    Saves:
      - diagnostics.png
      - low_modes_rho.png
      - low_modes_E.png (if E_field exists)
      - rho_tx.png / E_tx.png for 1D space OR rho_slice_t0/tend and E_slice_t0/tend for >=2D
      - phase_x0_v0.mp4 if particle histories exist

    Notes:
      - Uses pic.dim (spatial dimension) to build default Fourier mode tuples.
      - Avoids relying on plot_low_mode_growth_2d's internal 'if pic.dim == 1' logic.
    """
    import os
    import numpy as np
    import jax.numpy as jnp

    os.makedirs(out_dir, exist_ok=True)

    ts = np.asarray(pic.ts)
    Nt = int(ts.shape[0])
    dim = pic.dim
    N_mesh = tuple(int(n) for n in pic.N_mesh)

    # dx can be scalar or array-like
    dx = pic.dx
    if hasattr(dx, "__len__"):
        dx = np.asarray(dx, dtype=float)
        if dx.size < dim:
            dx = np.pad(dx, (0, dim - dx.size), mode="edge")
    else:
        dx = float(dx) * np.ones((dim,), dtype=float)

    boxsize = pic.boxsize
    if boxsize is not None:
        boxsize = np.asarray(boxsize, dtype=float)
        if boxsize.size < dim:
            boxsize = np.pad(boxsize, (0, dim - boxsize.size), mode="edge")

    # --- default modes (length = dim) ---
    if modes is None:
        if dim == 1:
            modes = (1, 2, 3, 4, 5, 7, 8, 9, 10)
        else:
            modes = itertools.product([0, 1, 2, 3], repeat=int(dim))
            modes = [tuple(m) for m in modes]

    # --- diagnostics ---
    plot_diagnostics(pic, save_path=os.path.join(out_dir, "diagnostics.png"))

    # --- low-mode growth ---
    plot_mode_diagnostics(
        pic,
        field=pic.rho,
        field_name="rho",
        modes=modes,
        zero_mean=zero_mean,
        save_path=os.path.join(out_dir, "mode_details_rho.png"),
    )

    plot_mode_diagnostics(
        pic,
        field=pic.E_field,
        field_name="E",
        vector_field=True,
        modes=modes,
        zero_mean=zero_mean,
        save_path=os.path.join(out_dir, "mode_details_E.png"),
    )

    if plot_Eext:
        plot_mode_diagnostics(
            pic,
            field=pic.E_ext,
            field_name=r"E_{ext}",
            vector_field=True,
            modes=modes,
            zero_mean=zero_mean,
            save_path=os.path.join(out_dir, "mode_details_E_ext.png"),
        )

    # --- PDE-style plots (heatmaps/slices) ---
    pde_dir = os.path.join(out_dir, "pde")
    os.makedirs(pde_dir, exist_ok=True)

    rho = jnp.asarray(pic.rho, dtype=jnp.result_type(float))

    E_field = jnp.asarray(pic.E_field, dtype=jnp.result_type(float))
    E_mag = jnp.sqrt(jnp.sum(E_field**2, axis=-1))  # (Nt, *N_mesh)
    if plot_Eext:
        E_ext = jnp.asarray(pic.E_ext, dtype=jnp.result_type(float))
        E_ext_mag = jnp.sqrt(jnp.sum(E_ext**2, axis=-1))  # (Nt, *N_mesh)

    if dim == 1:
        # time-space heatmaps: y is (Nt, Nx)
        Nx = N_mesh[0]
        x_max = float(boxsize[0]) if boxsize is not None else Nx * dx[0]
        t_max = float(ts[-1]) if Nt > 0 else 1.0
        extent = np.array([[0.0, x_max], [0.0, t_max]], dtype=float)

        plot_pde_solution(
            y=np.asarray(rho),
            dy=float(dx[0]),
            extent=extent,
            name="rho(t,x)",
            label="rho",
            varnames=["x", "t"],
            save_path=os.path.join(pde_dir, "rho_tx.png"),
        )
        plot_pde_solution(
            y=np.asarray(E_mag),
            dy=float(dx[0]),
            extent=extent,
            name=r"|E|(t,x)",
            label=r"|E|",
            varnames=["x", "t"],
            save_path=os.path.join(pde_dir, "E_tx.png"),
        )
        if plot_Eext:
            plot_pde_solution(
                y=np.asarray(E_ext_mag),
                dy=float(dx[0]),
                extent=extent,
                name=r"|E_{ext}|(t,x)",
                label=r"|E_{ext}|",
                varnames=["x", "t"],
                save_path=os.path.join(pde_dir, "E_ext_tx.png"),
            )

    else:
        # 2D slice at midpoints of higher dim; keep axes 0,1
        def slice_to_2d(a_spatial):
            # a_spatial: (*N_mesh,)
            if dim == 2:
                return a_spatial
            slicer = []
            for ax, n in enumerate(N_mesh):
                slicer.append(slice(None) if ax < 2 else (n // 2))
            return a_spatial[tuple(slicer)]

        extent = np.array(
            [
                [0.0, float(boxsize[0]) if boxsize is not None else N_mesh[0] * dx[0]],
                [0.0, float(boxsize[1]) if boxsize is not None else N_mesh[1] * dx[1]],
            ],
            dtype=float,
        )

        for tag, t_idx in [("t0", 0), ("tend", Nt - 1)]:
            plot_pde_solution(
                y=np.asarray(slice_to_2d(rho[t_idx])),
                dy=float(dx[0]),
                extent=extent,
                name=f"rho slice ({tag})",
                label="rho",
                varnames=["x0", "x1"],
                save_path=os.path.join(pde_dir, f"rho_slice_{tag}.png"),
            )
            plot_pde_solution(
                y=np.asarray(slice_to_2d(E_mag[t_idx])),
                dy=float(dx[0]),
                extent=extent,
                name=f"|E| slice ({tag})",
                label="|E|",
                varnames=["x0", "x1"],
                save_path=os.path.join(pde_dir, f"E_slice_{tag}.png"),
            )
            if plot_Eext:
                plot_pde_solution(
                    y=np.asarray(slice_to_2d(E_ext_mag[t_idx])),
                    dy=float(dx[0]),
                    extent=extent,
                    name=f"|E_ext| slice ({tag})",
                    label=r"|E|",
                    varnames=["x0", "x1"],
                    save_path=os.path.join(pde_dir, f"E_ext_slice_{tag}.png"),
                )

    # --- optional phase animation (only if histories exist) ---
    pos_hist = pic.positions
    vel_hist = pic.velocities
    if pos_hist is None or vel_hist is None:
        return out_dir

    pos_hist = np.asarray(pos_hist)[::frame_stride]  # (Nt', Np, dimx)
    vel_hist = np.asarray(vel_hist)[::frame_stride]  # (Nt', Np, dimv)
    ts_sub = ts[::frame_stride]
    Nh = pic.N_particles // 2

    dimx = pos_hist.shape[-1]
    dimv = vel_hist.shape[-1]
    if dimx >= 1 and dimv >= 1:
        h1 = pos_hist[:, :, 0]
        h2 = vel_hist[:, :, 0]
        lim1 = (float(np.min(h1)), float(np.max(h1)))
        lim2 = (float(np.min(h2)), float(np.max(h2)))

        anim_dir = os.path.join(out_dir, "animations")
        os.makedirs(anim_dir, exist_ok=True)

        scatter_animation(
            ts_sub,
            h1,
            h2,
            lim1=lim1,
            lim2=lim2,
            Nh=Nh,
            fps=fps,
            k=1,
            varnames=["x1", "v1"],
            save_path=os.path.join(anim_dir, "phase_x1_v1.mp4"),
            title_fmt="t = {t:.3f}",
        )

    return out_dir