"""
Berk-Breizman (BB) plant: one wave driven by resonant fast ions, with sources and collisions.
Background and notation: docs/berk_breizman_primer.tex, "From the torus to one dimension".

Model, normalised so that the linear drive is gamma_L = s (drive) on an infinite u domain:
    d_t g + u d_xi g + E d_u g = -s E - nu_a g + nu_f^2 d_u g + nu_d^3 d_u^2 g,   E = Re(A e^{i xi})
    dA/dt = -(2/pi) J - gamma_d A,   J = int du <g e^{-i xi}>_xi
g = f - F0 is the perturbation of the fast-ion distribution, F0 = s u, xi in [0, 2 pi) periodic,
u in [-L, L] with g = 0 at u = +-L (particles arriving from outside are unperturbed).

One step is the symmetric Strang composition C(dt/2) W(dt/2) X(dt/2) U(dt) X(dt/2) W(dt/2) C(dt/2)
of sub-steps each solved exactly or by a standard second-order method (second order overall):
    X  free streaming in xi            exact spectral shift (rFFT in xi)
    U  motion in u at E - nu_f^2       semi-Lagrangian, cubic spline; the source -s E is exact
    W  mode equation with J frozen     exact exponential integrator
    C  Krook and diffusion             exact factor exp(-nu_a tau) times Crank-Nicolson
Drag nu_f^2 d_u g is a constant-velocity advection, so it is folded into U exactly instead of
being differenced. The knobs (gamma_d, nu_a, nu_f, nu_d, drive) are traced arrays: they are what
the actuators move (primer, "Acting on the mode").
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

C_MODE = 2.0 / np.pi            # coupling constant of the mode equation


class BBKnobs(eqx.Module):
    """Rates of the model in units of gamma_L (scalars or batched arrays)."""
    gamma_d: jax.Array          # linear damping of the wave
    nu_a: jax.Array             # Krook relaxation
    nu_f: jax.Array             # dynamical friction (drag)
    nu_d: jax.Array             # velocity diffusion, D = nu_d^3
    drive: jax.Array            # slope s of F0 = s u (beam drive)

    @classmethod
    def default(cls):
        """The explorer's default chirping case."""
        f = lambda v: jnp.asarray(v, float)
        return cls(gamma_d=f(0.5), nu_a=f(0.0), nu_f=f(0.05), nu_d=f(0.05), drive=f(1.0))


class BBState(eqx.Module):
    g: jax.Array                # (nu, nx) perturbation f - F0; rows 0 and nu-1 are the boundary (0)
    A: jax.Array                # complex mode amplitude, omega_b^2 = |A|


# ----------------------------------------------------------------------------- sub-steps

def _tridiag_solve(lower, diag, upper, rhs):
    """Solve a constant-coefficient tridiagonal system along axis 0 of rhs (columns independent)."""
    m = rhs.shape[0]
    full = lambda v: jnp.broadcast_to(jnp.asarray(v, rhs.dtype), (m,))
    dl = full(lower).at[0].set(0)
    du = full(upper).at[-1].set(0)
    return jax.lax.linalg.tridiagonal_solve(dl, full(diag), du, rhs)


def _dot(a, b):
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def stream_xi(g, u, tau):
    """Exact free streaming g(xi, u) -> g(xi - u tau, u) by a spectral shift in xi.

    Harmonic k of each row is rotated by exp(-i k u tau). The Nyquist harmonic (even nx) cannot be
    shifted by a real phase, so it is removed. The real DFT is done with explicit matrices
    (nx is small): XLA's CPU FFT rejects the array layouts this step produces."""
    nx = g.shape[-1]
    k = np.arange((nx + 1) // 2)                          # harmonics kept (no Nyquist)
    ang = np.outer(np.arange(nx), k) * (2 * np.pi / nx)
    cos, sin = jnp.asarray(np.cos(ang), g.dtype), jnp.asarray(np.sin(ang), g.dtype)
    re, im = _dot(g, cos), -_dot(g, sin)                  # g_hat_k = sum_i g_i e^{-i k xi_i}
    phase = -jnp.asarray(k, g.dtype)[None, :] * jnp.asarray(u, g.dtype)[:, None] * tau
    c, s = jnp.cos(phase), jnp.sin(phase)
    re, im = re * c - im * s, re * s + im * c
    weight = jnp.asarray(np.where(k == 0, 1.0, 2.0) / nx, g.dtype)   # real inverse transform
    return _dot(re * weight, cos.T) - _dot(im * weight, sin.T)


def _spline_second_derivatives(g, du):
    """Natural cubic spline through every column of g (boundary rows included): M = g''."""
    rhs = 6.0 / du ** 2 * (g[2:] - 2 * g[1:-1] + g[:-2])
    M = _tridiag_solve(1.0, 4.0, 1.0, rhs)
    zero = jnp.zeros_like(g[:1])
    return jnp.concatenate([zero, M, zero])


def advect_u(g, velocity, tau, du):
    """Semi-Lagrangian motion along u at a constant velocity per xi-column, g(u) -> g(u - v tau),
    by cubic-spline interpolation; zero inflow from outside [-L, L], boundary rows stay 0."""
    nu = g.shape[0]
    M = _spline_second_derivatives(g, du)
    q = -jnp.asarray(velocity, g.dtype) * tau / du        # departure offset in cells, per column
    fl = jnp.floor(q)
    th = (q - fl)[None, :]
    i0 = jnp.arange(nu)[:, None] + fl.astype(jnp.int32)[None, :]

    def at(a, i):                                         # a[i] per column, 0 outside the grid
        inside = (i >= 0) & (i < nu)
        return jnp.where(inside, jnp.take_along_axis(a, jnp.clip(i, 0, nu - 1), axis=0), 0)

    a, b = 1 - th, th
    out = (a * at(g, i0) + b * at(g, i0 + 1)
           + du ** 2 / 6 * ((a ** 3 - a) * at(M, i0) + (b ** 3 - b) * at(M, i0 + 1)))
    return out.at[0].set(0).at[-1].set(0)


def collide(g, nu_a, nu_d, tau, du):
    """Krook relaxation (exact factor) and diffusion D = nu_d^3 (Crank-Nicolson, Dirichlet)."""
    c = jnp.asarray(nu_d, g.dtype) ** 3 * tau / (2 * du ** 2)
    lap = g[2:] - 2 * g[1:-1] + g[:-2]
    interior = _tridiag_solve(-c, 1 + 2 * c, -c, g[1:-1] + c * lap)
    g = g.at[1:-1].set(interior)
    return jnp.exp(-jnp.asarray(nu_a, g.dtype) * tau) * g


def mode_current(g, xi, du):
    """J = int du <g e^{-i xi}>_xi."""
    xi = jnp.asarray(xi, g.dtype)
    re = jnp.sum(g * jnp.cos(xi)[None, :])
    im = -jnp.sum(g * jnp.sin(xi)[None, :])
    return jax.lax.complex(re, im) * (du / g.shape[-1])


def wave(A, J, gamma_d, tau):
    """Exact solution of dA/dt = -(2/pi) J - gamma_d A over tau with J frozen."""
    x = -jnp.asarray(gamma_d, A.real.dtype) * tau
    small = jnp.abs(x) < 1e-6
    exprel = jnp.where(small, 1 + x / 2, jnp.expm1(x) / jnp.where(small, 1, x))  # (e^x - 1)/x
    return A * jnp.exp(x) - C_MODE * J * (tau * exprel)


def wave_field(A, xi, dtype):
    """E(xi) = Re(A e^{i xi}) on the grid."""
    xi = jnp.asarray(xi, dtype)
    return A.real * jnp.cos(xi) - A.imag * jnp.sin(xi)


def drive_window(u, L, taper):
    """Window of the drive source: 1 for |u| <= L - a, cos^2 fall-off to 0 at |u| = L, 0 beyond
    (a = taper; a = 0: no window, w = 1). The source must vanish at the Dirichlet edges u = +-L:
    otherwise particles there carry a response ~|A|/L across the edge with momentum ~L, a leak
    ~s|A|^2 that does not shrink with L (docs/decisions.md)."""
    u = jnp.asarray(u)
    if taper == 0:
        return jnp.ones_like(u)
    y = jnp.clip((jnp.abs(u) - (L - taper)) / taper, 0.0, 1.0)
    return jnp.where(jnp.abs(u) > L, 0.0, jnp.cos(np.pi / 2 * y) ** 2)


def drive_window_integral(u, L, taper):
    """Odd antiderivative W of drive_window (W(0) = 0, W' = w); W(u) = u without a taper."""
    u = jnp.asarray(u)
    if taper == 0:
        return u
    y = jnp.clip(jnp.abs(u) - (L - taper), 0.0, taper)
    W = jnp.minimum(jnp.abs(u), L - taper) + y / 2 + taper / (2 * np.pi) * jnp.sin(np.pi * y / taper)
    return jnp.sign(u) * W


# ----------------------------------------------------------------------------- the plant

class BerkBreizman(eqx.Module):
    """BB plant with the MPPI interface step(x, n, u): u is a BBKnobs (None: the model's knobs)."""
    knobs: BBKnobs
    nx: int = eqx.field(static=True)
    nu: int = eqx.field(static=True)
    L: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    nu_d_floor: float = eqx.field(static=True)
    drive_taper: float = eqx.field(static=True)

    def __init__(self, knobs=None, nx=64, nu=256, L=16.0, dt=0.04, nu_d_floor=0.0, drive_taper=0.0):
        self.knobs = BBKnobs.default() if knobs is None else knobs
        self.nx, self.nu, self.L, self.dt = int(nx), int(nu), float(L), float(dt)
        self.nu_d_floor = float(nu_d_floor)
        self.drive_taper = float(drive_taper)

    @property
    def u(self):
        return np.linspace(-self.L, self.L, self.nu)

    @property
    def xi(self):
        return self.dx * np.arange(self.nx)

    @property
    def du(self):
        return 2 * self.L / (self.nu - 1)

    @property
    def dx(self):
        return 2 * np.pi / self.nx

    def initial_state(self, A0, g0=None):
        g = jnp.zeros((self.nu, self.nx)) if g0 is None else jnp.asarray(g0, float)
        A = jnp.asarray(A0, jnp.result_type(complex))
        return BBState(g=g.at[0].set(0).at[-1].set(0), A=A)

    def _collide(self, g, k, tau):
        return collide(g, k.nu_a, jnp.maximum(k.nu_d, self.nu_d_floor), tau, self.du)

    def _wave(self, g, A, k, tau):
        return wave(A, mode_current(g, self.xi, self.du), k.gamma_d, tau)

    def _move_u(self, g, A, k, tau):
        E = wave_field(A, self.xi, g.dtype)
        g = advect_u(g, E - k.nu_f ** 2, tau, self.du)
        if self.drive_taper == 0:
            return g.at[1:-1].add(-(k.drive * tau) * E[None, :])
        # exact source along the characteristics of the drag-free shift: s E int_0^tau w(u - E t) dt
        # = s [W(u) - W(u - E tau)]; applying s w(u) E tau instead is first order in dt where w varies
        u = jnp.asarray(self.u, g.dtype)[:, None]
        W = lambda v: drive_window_integral(v, self.L, self.drive_taper)
        return g.at[1:-1].add(-k.drive * (W(u) - W(u - E[None, :] * tau))[1:-1])

    def step(self, x, n, u=None):
        k = self.knobs if u is None else u
        h = self.dt / 2
        g = self._collide(x.g, k, h)
        A = self._wave(g, x.A, k, h)
        g = stream_xi(g, self.u, h)
        g = self._move_u(g, A, k, self.dt)
        g = stream_xi(g, self.u, h)
        A = self._wave(g, A, k, h)
        g = self._collide(g, k, h)
        return BBState(g=g, A=A)

    def run(self, x, n_steps, knobs=None):
        """n_steps steps with fixed knobs; returns (final state, A after each step)."""
        return _run(self, x, knobs, int(n_steps))


@eqx.filter_jit
def _run(model, x, knobs, n_steps):
    def body(x, n):
        x = model.step(x, n, knobs)
        return x, x.A
    return jax.lax.scan(body, x, jnp.arange(n_steps))


# ----------------------------------------------------------------------------- diagnostics

def bounce_frequency(x):
    return jnp.sqrt(jnp.abs(x.A))


def mode_energy(x):
    return jnp.abs(x.A) ** 2


def momentum(g, u, du, dx):
    """P = int u g du dxi (the u-moment; with (pi^2/2)|A|^2 it obeys the momentum-wave budget)."""
    return du * dx * jnp.sum(jnp.asarray(u, g.dtype)[:, None] * g)


def fast_ion_flux(x, model):
    """Wave-driven flux in u (radial, primer "The objective"): Gamma(u) = <Re(A e^{i xi}) g>_xi."""
    E = wave_field(x.A, model.xi, x.g.dtype)
    return jnp.mean(E[None, :] * x.g, axis=-1)


def frequency_shift(A, dt):
    """delta_omega = -d(arg A)/dt (a structure at u0 rings at +u0), central differences of the
    phase increments angle(A_{k+1} A_k*), one-sided at the ends; same length as A."""
    d = -jnp.angle(A[1:] * jnp.conj(A[:-1])) / dt
    return jnp.concatenate([d[:1], (d[1:] + d[:-1]) / 2, d[-1:]])


def classify_regime(A, dt, L, steady_tol=0.05, periodic_corr=0.7):
    """Regime of a run from its amplitude history (primer, "What the model does"), judged on the
    second half: runaway (the trapping width 2 omega_b exceeds 0.8 L, the explorer's stop rule, or
    a non-finite value) > damped (late amplitude below 1% of the peak) > steady (relative
    fluctuation below steady_tol) > periodic (the detrended signal repeats: correlation of the
    signal with a lagged copy above periodic_corr at some lag) > chaotic."""
    a = np.abs(np.asarray(A))
    if not np.all(np.isfinite(a)) or np.any(2 * np.sqrt(a) > 0.8 * L):
        return "runaway"
    late = a[len(a) // 2:]
    if late.mean() < 1e-2 * a.max():
        return "damped"
    if late.std() < steady_tol * late.mean():
        return "steady"
    return "periodic" if _max_lagged_correlation(late) > periodic_corr else "chaotic"


def _max_lagged_correlation(a):
    """Largest Pearson correlation between a and a lagged copy, over lags past the first zero of
    the autocorrelation and up to half the record."""
    a = a - a.mean()
    n = len(a)
    spec = np.fft.rfft(a, 2 * n)
    acf = np.fft.irfft(np.abs(spec) ** 2)[:n] / np.arange(n, 0, -1)
    below = np.nonzero(acf <= 0)[0]
    if len(below) == 0:
        return 0.0
    best = 0.0
    for lag in range(int(below[0]), n // 2):
        if acf[lag] > 0 and acf[lag] >= acf[lag - 1] and acf[lag] >= acf[lag + 1]:
            x, y = a[:-lag], a[lag:]
            best = max(best, float(np.corrcoef(x, y)[0, 1]))
    return best
