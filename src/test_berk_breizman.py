"""
Correctness tests for the Berk-Breizman (BB) plant (berk_breizman.py), checked against theory,
not against the explorer's numerics. Run on a CPU compute node:
    JAX_PLATFORMS=cpu python src/test_berk_breizman.py
Each test prints PASS/FAIL; the script exits non-zero if any test fails.

Model (primer, "From the torus to one dimension"):
    d_t g + u d_xi g + E d_u g = -s E - nu_a g + nu_f^2 d_u g + nu_d^3 d_u^2 g,  E = Re(A e^{i xi})
    dA/dt = -(2/pi) J - gamma_d A,   J = int du <g e^{-i xi}>_xi,   F0 = s u,  g = 0 at u = +-L.
With drive_taper = a > 0 the source is -s w(u) E, w tapered to 0 over the last a before +-L.
berk_breizman is imported inside each test, so that a missing or broken module fails each
test separately instead of stopping the file.
"""
import sys
import traceback

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

TESTS = []
test = lambda f: TESTS.append(f) or f


# ----------------------------------------------------------------------------- helpers

def _bb():
    import berk_breizman
    return berk_breizman


def _knobs(gamma_d=0.0, nu_a=0.0, nu_f=0.0, nu_d=0.0, drive=1.0, dtype=jnp.float64):
    f = lambda v: jnp.asarray(v, dtype)
    return _bb().BBKnobs(gamma_d=f(gamma_d), nu_a=f(nu_a), nu_f=f(nu_f), nu_d=f(nu_d),
                         drive=f(drive))


def _model(knobs=None, **kw):
    return _bb().BerkBreizman(knobs=knobs if knobs is not None else _knobs(), **kw)


def _interior(g):
    """Zero the boundary rows u = +-L (Dirichlet: they hold no perturbation)."""
    g = np.array(g, dtype=float)
    g[0] = 0.0
    g[-1] = 0.0
    return g


def _A_history(model, x, knobs, n):
    """A after steps 1..n (model.run returns A after each step)."""
    _, A = model.run(x, n, knobs)
    return np.asarray(A)


def _trajectory(model, x, knobs, n, observe):
    """Step n times, recording observe(state) after each step."""
    def body(x, _):
        x = model.step(x, 0, knobs)
        return x, observe(x)
    return jax.jit(lambda x: jax.lax.scan(body, x, None, length=n))(x)


def _truncated_rate(u, s, gamma_d, nu_a, weight=None):
    """Linear growth rate of the semi-discrete model on the truncated grid (no drag/diffusion).

    Each interior row responds locally, h_j = i s w_j A / (u_j - i Gamma) with Gamma = gamma + nu_a
    and w_j the drive window (1 without taper), and J = du sum_j h_j / 2. The odd part cancels on
    the symmetric grid, leaving the real root of
        gamma = (s/pi) Gamma sum_j w_j du / (u_j^2 + Gamma^2) - gamma_d,
    which tends to s - gamma_d (gamma_L = s) as L -> infinity. On L = 16 it is 0.962 for s = 1.
    """
    ui, du = np.asarray(u)[1:-1], float(u[1] - u[0])
    w = np.ones_like(ui) if weight is None else np.asarray(weight)[1:-1]
    g = 1.0
    for _ in range(500):                       # contraction: the right side varies by ~1/L in gamma
        G = g + nu_a
        g = s / np.pi * G * np.sum(w * du / (ui ** 2 + G ** 2)) - gamma_d
    return g


def _cos2_window(u, L, a):
    """Drive window, written out independently of the solver: 1 for |u| <= L - a,
    cos^2(pi/2 (|u| - (L - a))/a) on the taper, 0 beyond L."""
    au = np.abs(np.asarray(u, float))
    y = np.clip((au - (L - a)) / a, 0.0, 1.0)
    return np.where(au > L, 0.0, np.cos(np.pi / 2 * y) ** 2)


def _gaussian(u, c, sigma):
    return np.exp(-(np.asarray(u) - c) ** 2 / (2 * sigma ** 2))


def _first_peak(absA, floor=1.0):
    k = next(k for k in range(len(absA) - 1) if absA[k] > floor and absA[k + 1] < absA[k])
    return absA[k]


_SATURATION = {}


def _saturation_history(nu, n_steps):
    """Collisionless, undamped run from A0 = 1e-3 (cached: two tests use it)."""
    if (nu, n_steps) not in _SATURATION:
        k = _knobs()
        m = _model(k, nu=nu)
        _SATURATION[nu, n_steps] = (m, np.abs(_A_history(m, m.initial_state(1e-3), k, n_steps)))
    return _SATURATION[nu, n_steps]


def _budget_defect(model, x0, gamma_d, nu_a, knobs, n):
    """Relative defect of the momentum-wave budget (see momentum_wave_budget_* tests)."""
    bb = _bb()
    mom = lambda g: bb.momentum(g, model.u, model.du, model.dx)
    _, (A, P) = _trajectory(model, x0, knobs, n, lambda x: (x.A, mom(x.g)))
    A = np.concatenate([[complex(x0.A)], np.asarray(A)])
    P = np.concatenate([[float(mom(x0.g))], np.asarray(P)])
    Q = P + np.pi ** 2 / 2 * np.abs(A) ** 2
    sink = np.pi ** 2 * gamma_d * np.abs(A) ** 2 + nu_a * P
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (sink[1:] + sink[:-1]) * model.dt)])
    residual = Q - Q[0] + integral
    scale = np.max(np.abs(P - P[0])) + np.max(np.abs(integral))
    return np.max(np.abs(residual)) / scale


def _budget_end_defect(model, x0, gamma_d, nu_a, knobs, n):
    """Budget defect at the final time, |Q(T) - Q(0) + int_0^T sink dt| / |P(T) - P(0)|, with
    Q = P + (pi^2/2)|A|^2, sink = pi^2 gamma_d |A|^2 + nu_a P (trapezoid in time). For
    gamma_d = nu_a = 0 and g0 = 0 it is the measure |Q(T) - Q0| / |P(T)| of the measurements
    quoted in momentum_wave_budget_closes_with_drive_taper."""
    bb = _bb()
    mom = lambda g: bb.momentum(g, model.u, model.du, model.dx)
    _, (A, P) = _trajectory(model, x0, knobs, n, lambda x: (x.A, mom(x.g)))
    A = np.concatenate([[complex(x0.A)], np.asarray(A)])
    P = np.concatenate([[float(mom(x0.g))], np.asarray(P)])
    Q = P + np.pi ** 2 / 2 * np.abs(A) ** 2
    sink = np.pi ** 2 * gamma_d * np.abs(A) ** 2 + nu_a * P
    integral = np.sum(0.5 * (sink[1:] + sink[:-1]) * model.dt)
    return abs(Q[-1] - Q[0] + integral) / abs(P[-1] - P[0])


def _untapered_step(model, x, k):
    """Today's step (before drive_taper existed), verbatim from the public sub-steps: the source
    -s E tau is applied on the interior rows after the spline shift."""
    bb = _bb()
    h, dt = model.dt / 2, model.dt
    coll = lambda g: bb.collide(g, k.nu_a, jnp.maximum(k.nu_d, model.nu_d_floor), h, model.du)
    wav = lambda g, A: bb.wave(A, bb.mode_current(g, model.xi, model.du), k.gamma_d, h)
    g = coll(x.g)
    A = wav(g, x.A)
    g = bb.stream_xi(g, model.u, h)
    E = bb.wave_field(A, model.xi, g.dtype)
    g = bb.advect_u(g, E - k.nu_f ** 2, dt, model.du)
    g = g.at[1:-1].add(-(k.drive * dt) * E[None, :])
    g = bb.stream_xi(g, model.u, h)
    A = wav(g, A)
    g = coll(g)
    return bb.BBState(g=g, A=A)


# ----------------------------------------------------------------------------- physics

@test
def linear_growth_matches_truncated_dispersion_relation():
    # Primer "What the model does": |A| ~ exp((gamma_L - gamma_d) t), gamma_L = s. On the
    # truncated grid the exact linear rate is _truncated_rate; Krook must not change it (it only
    # widens the resonance). The Strang step's own linear eigenvalue differs from it by <= 2.2e-3
    # at dt = 0.04 (checked numerically from the step's linear map), hence the tolerance 4e-3.
    for s, gd, na in [(1.0, 0.0, 0.0), (1.0, 0.6, 0.0), (2.0, 0.5, 0.0), (1.0, 0.3, 0.4)]:
        k = _knobs(gamma_d=gd, nu_a=na, drive=s)
        m = _model(k)
        rate = _truncated_rate(m.u, s, gd, na)
        n = int(np.ceil((np.log(1e7) / rate + 3) / m.dt))
        absA = np.abs(_A_history(m, m.initial_state(1e-10), k, n))
        t = m.dt * np.arange(1, n + 1)
        sel = (absA > 1e-7) & (absA < 1e-3)            # past the transient, still linear
        assert sel.sum() > 50, (s, gd, na, sel.sum())
        fit = np.polyfit(t[sel], np.log(absA[sel]), 1)[0]
        assert abs(fit - rate) < 4e-3, (s, gd, na, fit, rate)


@test
def linear_rate_with_drive_taper_matches_windowed_dispersion():
    # With drive_taper = a the source is -s w(u) E, so each row's linear response carries the
    # window: gamma = (s/pi) Gamma sum_j w_j du / (u_j^2 + Gamma^2) - gamma_d (_truncated_rate with
    # weight w). The step's linear source s (W(u) - W(u - E tau)) linearises to s w(u) E tau. The
    # tolerance 4e-3 is that of linear_growth_matches_truncated_dispersion_relation (Strang
    # eigenvalue within 2.2e-3 of the semi-discrete rate at dt = 0.04, measured without taper);
    # that it carries over with the taper is an estimate (the window only touches |u| > 12, where
    # the response ~ 1/u is small). The window lowers the semi-discrete rate by 5.2e-3, 5.7e-3 and
    # 1.4e-2 for the three cases (computed from _truncated_rate): only the s = 2 case separates
    # tapered from untapered by much more than the tolerance.
    a = 4.0
    for s, gd, na in [(1.0, 0.0, 0.0), (1.0, 0.3, 0.4), (2.0, 0.5, 0.0)]:
        k = _knobs(gamma_d=gd, nu_a=na, drive=s)
        m = _model(k, drive_taper=a)
        rate = _truncated_rate(m.u, s, gd, na, weight=_cos2_window(m.u, m.L, a))
        assert rate < _truncated_rate(m.u, s, gd, na) - 4e-3, "the taper must lower the rate"
        n = int(np.ceil((np.log(1e7) / rate + 3) / m.dt))
        absA = np.abs(_A_history(m, m.initial_state(1e-10), k, n))
        t = m.dt * np.arange(1, n + 1)
        sel = (absA > 1e-7) & (absA < 1e-3)            # past the transient, still linear
        assert sel.sum() > 50, (s, gd, na, sel.sum())
        fit = np.polyfit(t[sel], np.log(absA[sel]), 1)[0]
        assert abs(fit - rate) < 4e-3, (s, gd, na, fit, rate)


@test
def drive_scaling_is_exact():
    # With t' = s t, u' = u/s, (A', g') = (A, g)/s^2, (gamma_d', nu_a', nu_f', nu_d') = (...)/s, the
    # model with drive s maps onto drive 1. Every operator respects it on the grid (spectral shift:
    # u'tau' = u tau; spline advection: departure points scale with the grid; Krook, CN: nu_a tau
    # and D tau/du^2 invariant; wave: J' = J/s^3). s = 2 makes all rescalings exact in floating point.
    k1 = _knobs(gamma_d=0.5, nu_a=0.2, nu_f=0.2, nu_d=0.2, drive=2.0)
    k2 = _knobs(gamma_d=0.25, nu_a=0.1, nu_f=0.1, nu_d=0.1, drive=1.0)
    m1 = _model(k1, L=16.0, dt=0.04)
    m2 = _model(k2, L=8.0, dt=0.08)
    xi = np.asarray(m1.xi)
    g0 = _interior(0.02 * _gaussian(m1.u, 0.0, 2.0)[:, None] * np.cos(xi + 0.3)[None, :])
    A0 = 0.01 + 0.004j
    x1 = m1.initial_state(A0, g0)
    x2 = m2.initial_state(A0 / 4, g0 / 4)
    n = 300                                            # t = 12 at drive 2: max|A1| ~ 18, saturated
    f1, A1 = m1.run(x1, n, k1)
    f2, A2 = m2.run(x2, n, k2)
    A1, A2 = np.asarray(A1), np.asarray(A2)
    assert np.max(np.abs(A1)) > 1.0, "the run must reach the nonlinear phase"
    assert np.allclose(A2, A1 / 4, rtol=0, atol=1e-9 * np.max(np.abs(A1))), \
        np.max(np.abs(A2 - A1 / 4))
    g1, g2 = np.asarray(f1.g), np.asarray(f2.g)
    assert np.allclose(g2, g1 / 4, rtol=0, atol=1e-9 * np.max(np.abs(g1))), \
        np.max(np.abs(g2 - g1 / 4))


@test
def collisionless_saturation_near_3_2_gamma():
    # Single-wave trapping saturation, omega_b ~ 3.2 gamma_L at the first maximum (Fried, Liu,
    # Means & Sagdeev 1971; O'Neil, Winfrey & Malmberg, Phys. Fluids 14, 1204 (1971); primer
    # "What the model does"), followed by a BGK plateau with decaying bounce oscillations.
    m, absA = _saturation_history(256, 1000)           # t = 40
    gamma = _truncated_rate(m.u, 1.0, 0.0, 0.0)
    ratio = np.sqrt(_first_peak(absA)) / gamma
    assert 2.9 <= ratio <= 3.5, ratio
    assert absA[-250:].mean() >= 0.4 * _first_peak(absA), (absA[-250:].mean(), _first_peak(absA))


@test
def saturation_peak_converges_in_u_resolution():
    # The first saturation peak (t ~ 12-15) must be resolved by the default grid: doubling nu at
    # fixed L changes it by < 1%.
    _, a256 = _saturation_history(256, 1000)
    _, a512 = _saturation_history(512, 625)            # t = 25, past the first peak
    p256, p512 = _first_peak(a256), _first_peak(a512)
    assert abs(p256 - p512) / p512 < 0.01, (p256, p512)


@test
def momentum_wave_budget_closes_without_drive():
    # From the model equations (nu_f = nu_d = 0, g = 0 at +-L): with P = int u g du dxi,
    #   dP/dt = 2 pi Re(A J*) - nu_a P,   d|A|^2/dt = -(4/pi) Re(A* J) - 2 gamma_d |A|^2,
    # so d/dt [P + (pi^2/2)|A|^2] = -pi^2 gamma_d |A|^2 - nu_a P (conserved if gamma_d = nu_a = 0).
    # With drive 0 and a compact clump nothing reaches the u boundary, so the budget closes up to
    # the O(dt^2) splitting error. The tolerance 2e-3 is estimated (about 6x the expected defect).
    for gd, na in [(0.0, 0.0), (0.4, 0.3)]:
        k = _knobs(gamma_d=gd, nu_a=na, drive=0.0)
        m = _model(k)
        xi = np.asarray(m.xi)
        g0 = _interior(0.2 * _gaussian(m.u, 1.0, 1.5)[:, None] * np.cos(xi)[None, :])
        defect = _budget_defect(m, m.initial_state(0.3 + 0.0j, g0), gd, na, k, 100)
        assert defect < 2e-3, (gd, na, defect)


@test
def momentum_wave_budget_closes_with_drive_taper():
    # Budget d/dt [P + (pi^2/2)|A|^2] = -pi^2 gamma_d |A|^2 - nu_a P (see
    # momentum_wave_budget_closes_without_drive). With drive and no taper it does not close: the
    # source acts up to u = +-L, particles near the Dirichlet edge carry a response ~ |A|/L and
    # cross it, each with momentum ~ L, so the leak ~ s |A|^2 does not shrink with L (defect ~0.1
    # at dt = 0.04, ~0.027 as dt -> 0). Tapering the source to zero over the last a = 4 removes the
    # leak, and the exact source s (W(u) - W(u - E tau)) keeps the step second order (with the
    # naive w(u) E tau source the defect was first order, 0.23 at dt = 0.04).
    # Measure: _budget_end_defect, |Q(T) - Q0 + int sink| / |P(T) - P0| at T = 3 (A0 = 0.05,
    # g0 = 0, L = 16, nu = 256). Measured without sinks: 1.26e-3 (dt 0.04), 2.99e-4 (dt 0.02),
    # ratio 4.2; bounds 3e-3 (dt 0.04), 1e-3 (dt 0.02) and ratio in [3, 5]. With sinks (0.3, 0.2) no measurement: the bounds
    # 1e-2 (dt 0.04) and 3e-3 (dt 0.02) are estimates (the trapezoid of the sink adds its own
    # O(dt^2) term, so no ratio is asserted; a leak or a first-order source gives ~0.1).
    bound = {(0.0, 0.0): (3e-3, 1e-3), (0.3, 0.2): (1e-2, 3e-3)}
    for gd, na in [(0.0, 0.0), (0.3, 0.2)]:
        defect = {}
        for dt, n in [(0.04, 75), (0.02, 150)]:
            k = _knobs(gamma_d=gd, nu_a=na, drive=1.0)
            m = _model(k, L=16.0, nu=256, dt=dt, drive_taper=4.0)
            defect[dt] = _budget_end_defect(m, m.initial_state(0.05 + 0.0j), gd, na, k, n)
        assert defect[0.04] < bound[gd, na][0] and defect[0.02] < bound[gd, na][1], (gd, na, defect)
        if (gd, na) == (0.0, 0.0):
            assert 3.0 <= defect[0.04] / defect[0.02] <= 5.0, defect


@test
def phase_rotation_maps_solutions_to_solutions():
    # The model is invariant under xi -> xi + alpha, A -> A e^{-i alpha}: if (g(xi), A) is a
    # solution, so is (g(xi - alpha), A e^{-i alpha}). On the grid, alpha = 5 dx is exact.
    k = _knobs(gamma_d=0.3, nu_a=0.1, nu_f=0.2, nu_d=0.15, drive=1.3)
    m = _model(k)
    xi, u = np.asarray(m.xi), np.asarray(m.u)
    g0 = _interior(0.05 * _gaussian(u, 0.0, 2.0)[:, None] * (np.cos(xi) + 0.5 * np.sin(2 * xi + 1))
                   + 0.03 * _gaussian(u, 2.0, 1.0)[:, None] * np.cos(3 * xi))
    A0 = 0.3 + 0.4j
    rot = np.exp(-1j * 5 * m.dx)
    f, A = m.run(m.initial_state(A0, g0), 150, k)
    fr, Ar = m.run(m.initial_state(A0 * rot, np.roll(g0, 5, axis=1)), 150, k)
    A, Ar = np.asarray(A), np.asarray(Ar)
    assert np.allclose(Ar, A * rot, rtol=0, atol=1e-10 * np.max(np.abs(A))), np.max(np.abs(Ar - A * rot))
    g, gr = np.asarray(f.g), np.asarray(fr.g)
    assert np.allclose(gr, np.roll(g, 5, axis=1), rtol=0, atol=1e-10 * np.max(np.abs(g)))


@test
def clump_at_u0_rings_at_delta_omega_u0():
    # Primer, holes and clumps: a structure at u0 carries a wave at delta_omega = u0. With drive 0,
    # no damping and a tiny clump c cos(xi) at u0, the clump streams as g(xi - u0 t), so
    # J = J0 e^{-i u0 t}; with A0 = (2/pi) J0 / (i u0), A(t) = A0 e^{-i u0 t} exactly, i.e.
    # delta_omega = -d(arg A)/dt = u0 at constant |A|. The trapezoidal wave half-steps leave an
    # O((u0 dt)^2/12) ~ 6e-4 ripple.
    bb = _bb()
    k = _knobs(drive=0.0)
    m = _model(k)
    j0 = int(round((2.0 + m.L) / m.du))
    u0 = float(m.u[j0])
    g0 = np.zeros((m.nu, m.nx))
    g0[j0] = 1e-6 * np.cos(np.asarray(m.xi))
    J0 = complex(bb.mode_current(jnp.asarray(g0), m.xi, m.du))
    A0 = 2 / np.pi * J0 / (1j * u0)
    A = _A_history(m, m.initial_state(A0, g0), k, 250)
    dw = np.asarray(bb.frequency_shift(A, m.dt))
    assert abs(dw.mean() - u0) < 1e-3 * u0, (dw.mean(), u0)
    absA = np.abs(A)
    assert absA.max() / absA.min() - 1 < 5e-3, (absA.min(), absA.max())


# ----------------------------------------------------------------------------- operators

@test
def stream_xi_is_exact():
    # X = exact free streaming g(xi, u) -> g(xi - u tau, u), done spectrally in xi.
    bb = _bb()
    rng = np.random.default_rng(0)
    nx, dx, tau = 16, 2 * np.pi / 16, 0.1
    def band_limited(rows):                            # no Nyquist content (see report)
        c = rng.standard_normal((rows, nx // 2 + 1)) + 1j * rng.standard_normal((rows, nx // 2 + 1))
        c[:, 0] = c[:, 0].real
        c[:, -1] = 0.0
        return np.fft.irfft(c, n=nx, axis=1)
    # whole cells: row j moves by m_j cells
    m_j = np.arange(-3, 4)
    g = band_limited(len(m_j))
    out = np.asarray(bb.stream_xi(jnp.asarray(g), jnp.asarray(m_j * dx / tau), tau))
    for j, mj in enumerate(m_j):
        assert np.allclose(out[j], np.roll(g[j], mj), atol=1e-13), (mj, out[j] - np.roll(g[j], mj))
    # group property X(a) X(b) = X(a + b)
    u = jnp.linspace(-4.0, 4.0, 9)
    g = jnp.asarray(band_limited(9))
    ab = bb.stream_xi(bb.stream_xi(g, u, 0.13), u, 0.29)
    assert np.allclose(ab, bb.stream_xi(g, u, 0.42), atol=1e-13)
    # row sums (density at each u) are untouched for any shift, Nyquist content or not
    g = jnp.asarray(rng.standard_normal((9, nx)))
    assert np.allclose(bb.stream_xi(g, u, 0.37).sum(axis=1), g.sum(axis=1), atol=1e-12)


@test
def advect_u_order_and_inflow():
    # U = semi-Lagrangian advection along u at a constant velocity per xi-column:
    # g(u) -> g(u - v tau), with unperturbed (zero) inflow from outside [-L, L].
    bb = _bb()
    rng = np.random.default_rng(1)
    # whole-cell shifts are exact; positive velocity moves structures to +u; inflow is zero
    nu, du, tau = 33, 0.25, 0.5
    g = _interior(rng.standard_normal((nu, 3)))
    cells = np.array([2, -3, 0])
    out = np.asarray(bb.advect_u(jnp.asarray(g), jnp.asarray(cells * du / tau), tau, du))
    for i, c in enumerate(cells):
        expect = np.zeros(nu)
        src = np.arange(nu) - c
        ok = (src >= 0) & (src < nu)
        expect[ok] = g[src[ok], i]
        assert np.allclose(out[1:-1, i], expect[1:-1], atol=1e-12), (c, out[1:-1, i] - expect[1:-1])
    # sub-cell shift of a smooth bump: cubic-spline accuracy, error ratio >= 10 when du halves
    L, shift, errs = 10.0, 0.37, []
    for nu in (81, 161):                               # du = 0.25, 0.125
        u = np.linspace(-L, L, nu)
        du = u[1] - u[0]
        g = _interior(_gaussian(u, 0.0, 1.5)[:, None] * np.array([1.0, -0.5])[None, :])
        out = np.asarray(bb.advect_u(jnp.asarray(g), jnp.full(2, shift), 1.0, du))
        exact = _gaussian(u, shift, 1.5)[:, None] * np.array([1.0, -0.5])[None, :]
        errs.append(np.max(np.abs(out[1:-1] - exact[1:-1])))
    assert errs[1] < 1e-4 and errs[0] / errs[1] >= 10, errs


@test
def drag_moves_structures_down_at_nu_f_squared():
    # d_t g = nu_f^2 d_u g is advection at velocity -nu_f^2: a bump at u_c moves to u_c - nu_f^2 t
    # unchanged in shape. A = 0, a xi-uniform g and drive 0 keep the wave out of it (with drive,
    # round-off in J grows: the bump's positive slope is itself unstable).
    k = _knobs(nu_f=0.5, drive=0.0)
    m = _model(k)
    u = np.asarray(m.u)
    g0 = _interior(np.repeat(_gaussian(u, 3.0, 1.5)[:, None], m.nx, axis=1))
    f, A = m.run(m.initial_state(0.0 + 0.0j, g0), 200, k)   # t = 8: moves by 2
    assert np.max(np.abs(np.asarray(A))) < 1e-12
    g = np.asarray(f.g)
    exact = _gaussian(u, 3.0 - 0.25 * 8.0, 1.5)
    assert np.max(np.abs(g - exact[:, None])[1:-1]) < 1e-3, np.max(np.abs(g - exact[:, None])[1:-1])
    centroid = np.sum(u * g[:, 0]) / np.sum(g[:, 0])
    assert abs(centroid - 1.0) < 1e-3, centroid


@test
def collide_krook_exact_and_cn_matches_dense():
    # C = exact Krook factor exp(-nu_a tau) times Crank-Nicolson diffusion with D = nu_d^3,
    # Dirichlet zero at +-L.
    bb = _bb()
    rng = np.random.default_rng(2)
    nu, du, tau = 65, 0.25, 0.1
    g = _interior(rng.standard_normal((nu, 3)))
    # Krook alone (nu_d = 0): exact exponential decay
    out = bb.collide(jnp.asarray(g), 0.7, 0.0, tau, du)
    assert np.allclose(out, np.exp(-0.7 * tau) * g, rtol=1e-14, atol=0)
    # against a dense Crank-Nicolson solve on the interior rows
    D = 0.6 ** 3
    n = nu - 2
    lap = (np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / du ** 2
    I = np.eye(n)
    expect = np.exp(-0.7 * tau) * np.linalg.solve(I - tau * D / 2 * lap, (I + tau * D / 2 * lap) @ g[1:-1])
    out = np.asarray(bb.collide(jnp.asarray(g), 0.7, 0.6, tau, du))
    assert np.allclose(out[1:-1], expect, rtol=1e-12, atol=1e-13), np.max(np.abs(out[1:-1] - expect))
    # diffusion theory: mass conserved, variance grows by 2 D t. CN keeps both exactly
    # (sum_j u_j^2 lap(g)_j = 2 sum_j g_j for data away from the boundary).
    u = np.linspace(-16.0, 16.0, 257)
    du = u[1] - u[0]
    g = jnp.asarray(_interior(_gaussian(u, 0.0, np.sqrt(0.5))[:, None] * np.ones((1, 2))))
    step = jax.jit(lambda g: bb.collide(g, 0.0, 0.8, 0.04, du))
    m0 = np.asarray(g[:, 0]).sum()
    for _ in range(100):                               # t = 4
        g = step(g)
    gc = np.asarray(g[:, 0])
    var = np.sum(u ** 2 * gc) / gc.sum()
    assert abs(gc.sum() / m0 - 1) < 1e-10
    assert np.isclose(var, 0.5 + 2 * 0.8 ** 3 * 4.0, rtol=1e-8), var


@test
def step_is_second_order_in_dt():
    # The symmetric Strang composition C W X U X W C is second order: against a dt/8 reference,
    # halving dt divides the error by ~4 (expected (64-1)/(16-1) = 4.2). Drive 0 with a compact,
    # smooth initial g keeps the u boundary out; nu = 1024 makes the spline error negligible next
    # to the splitting error.
    knobs = _knobs(gamma_d=0.3, nu_a=0.2, nu_f=0.3, nu_d=0.3, drive=0.0)
    final = {}
    for dt, n in [(0.08, 12), (0.04, 24), (0.01, 96)]:     # T = 0.96
        m = _model(knobs, nu=1024, dt=dt)
        xi, u = np.asarray(m.xi), np.asarray(m.u)
        g0 = _interior(0.1 * _gaussian(u, 0.0, 1.5)[:, None] * np.cos(xi + 0.4)[None, :]
                       + 0.05 * _gaussian(u, 0.0, 2.0)[:, None])
        f, _ = m.run(m.initial_state(0.5 + 0.0j, g0), n, knobs)
        final[dt] = (complex(f.A), np.asarray(f.g))
    A_ref, g_ref = final[0.01]
    err = {dt: abs(final[dt][0] - A_ref) / abs(A_ref)
               + np.max(np.abs(final[dt][1] - g_ref)) / np.max(np.abs(g_ref))
           for dt in (0.08, 0.04)}
    assert 3.0 <= err[0.08] / err[0.04] <= 5.0, err


@test
def drive_window_and_integral():
    # The drive source -s w(u) E is tapered to zero near the Dirichlet edge: w = 1 for
    # |u| <= L - a, cos^2(pi/2 (|u| - (L - a))/a) on the taper, 0 beyond L; C^1 everywhere.
    # W is its odd antiderivative (W(0) = 0, W' = w), constant L - a/2 beyond L. Taper 0: w = 1,
    # W(u) = u exactly (the untapered source).
    bb = _bb()
    L, a = 16.0, 4.0
    u = np.linspace(-L - 2, L + 2, 2001)
    w = np.asarray(bb.drive_window(u, L, a), float)
    assert np.allclose(w, _cos2_window(u, L, a), rtol=0, atol=1e-14), np.max(np.abs(w - _cos2_window(u, L, a)))
    assert np.all((w >= 0) & (w <= 1))
    assert np.all(w[np.abs(u) <= L - a] == 1.0)
    assert np.all(np.abs(w[np.abs(u) >= L]) < 1e-15)
    # even: compare at -u itself (the reversed linspace differs from -u by an ulp)
    assert np.array_equal(w, np.asarray(bb.drive_window(-u, L, a), float)), "w must be even"
    # C^1 at |u| = L - a and L: one-sided slopes are both 0 to O(h |w''|), |w''| <= (pi/a)^2/2
    h = 1e-6
    for c in (L - a, L, -(L - a), -L):
        wc = np.asarray(bb.drive_window(np.array([c - h, c, c + h]), L, a), float)
        assert abs(wc[2] - wc[0]) < 1e-10, (c, wc)            # continuous
        assert abs((wc[1] - wc[0]) / h) < 1e-5 and abs((wc[2] - wc[1]) / h) < 1e-5, (c, wc)
    W = lambda v: np.asarray(bb.drive_window_integral(v, L, a), float)
    assert W(np.array([0.0]))[0] == 0.0
    assert np.allclose(W(u), -W(-u), rtol=0, atol=1e-13), "W must be odd"
    # centred difference of W is w to O(h^2 |w''|/6) ~ 5e-8 at h = 1e-3
    h = 1e-3
    fd = (W(u + h) - W(u - h)) / (2 * h)
    assert np.allclose(fd, _cos2_window(u, L, a), rtol=0, atol=1e-6), np.max(np.abs(fd - _cos2_window(u, L, a)))
    beyond = W(np.array([L, L + 0.5, L + 3.0]))
    assert np.allclose(beyond, L - a / 2, rtol=0, atol=1e-13), beyond
    # no taper: w = 1 and W(u) = u exactly on [-L, L]
    ui = np.linspace(-L, L, 257)
    assert np.all(np.asarray(bb.drive_window(ui, L, 0.0)) == 1.0)
    assert np.array_equal(np.asarray(bb.drive_window_integral(ui, L, 0.0), float), ui)


@test
def tapered_source_is_exact_for_frozen_E():
    # Sub-step U with E frozen: d_t g = -E d_u g - s w(u) E has the exact solution
    #   g(u, tau) = g0(u - E tau) - s E int_0^tau w(u - E t) dt = g0(u - E tau) - s (W(u) - W(u - E tau)).
    # The source the step applies, s (W(u) - W(u - E tau)), must equal a fine quadrature of the
    # integral, including shifts that cross the whole taper and the edge. The trapezoid with
    # 2e5 intervals has error s E tau (E tau)^2 |w''| / (12 N^2) < 1e-10 here (worst E = -45).
    bb = _bb()
    L, a, s, tau = 16.0, 4.0, 1.3, 0.1
    u = np.array([0.0, 5.0, 11.9, 12.0, 12.5, 14.0, 15.9, 16.0, -12.3, -14.5, -15.95, -16.0])
    t = np.linspace(0.0, tau, 200001)
    for E in (0.5, -2.0, 7.0, -45.0, 0.0):
        source = s * (np.asarray(bb.drive_window_integral(u, L, a), float)
                      - np.asarray(bb.drive_window_integral(u - E * tau, L, a), float))
        for j, uj in enumerate(u):
            f = _cos2_window(uj - E * t, L, a)
            quad = s * E * np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t))
            assert abs(source[j] - quad) < 1e-9, (E, uj, source[j], quad)


@test
def drive_taper_zero_is_bit_identical():
    # drive_taper = 0 (the default) means no taper: the step must be bit-identical to the step
    # before the taper existed (source -s E tau on the interior rows, _untapered_step), run eagerly
    # op by op so both see the same arithmetic. An explicit 0.0 and the default give identical runs;
    # a taper of 4 changes them (sanity: the source differs for |u| > 12 whenever E != 0).
    k = _knobs(gamma_d=0.3, nu_a=0.1, nu_f=0.2, nu_d=0.15, drive=1.3)
    explicit = _model(k, drive_taper=0.0)
    default = _model(k)
    tapered = _model(k, drive_taper=4.0)
    xi, u = np.asarray(default.xi), np.asarray(default.u)
    g0 = _interior(0.05 * _gaussian(u, 0.0, 6.0)[:, None] * (np.cos(xi) + 0.5 * np.sin(2 * xi + 1))
                   + 0.03 * _gaussian(u, 13.0, 1.5)[:, None] * np.cos(xi + 0.2))
    x0 = default.initial_state(0.3 + 0.4j, g0)
    fe, Ae = explicit.run(x0, 50, k)
    fd, Ad = default.run(x0, 50, k)
    assert np.array_equal(np.asarray(fe.g), np.asarray(fd.g)) and np.array_equal(np.asarray(Ae), np.asarray(Ad))
    x, y = x0, x0
    for _ in range(50):
        x = default.step(x, 0, k)
        y = _untapered_step(default, y, k)
    assert np.array_equal(np.asarray(x.g), np.asarray(y.g)), np.max(np.abs(np.asarray(x.g) - np.asarray(y.g)))
    assert np.array_equal(np.asarray(x.A), np.asarray(y.A)), (complex(x.A), complex(y.A))
    ft, _ = tapered.run(x0, 50, k)
    gd, gt = np.asarray(fd.g), np.asarray(ft.g)
    assert np.max(np.abs(gt - gd)) > 1e-3 * np.max(np.abs(gd)), np.max(np.abs(gt - gd))


@test
def step_is_second_order_with_drive():
    # With drive and a taper the step must stay second order (step_is_second_order_in_dt covers
    # drive 0). The source applied as s w(u) E tau after the shift is only first order in dt; the
    # exact form s (W(u) - W(u - E tau)) restores the order. Setup as measured: s = 1, a = 4,
    # L = 16, nu = 256, no sinks, A0 = 0.05, g0 = 0, T = 3. Measured against a dt = 3.125e-4
    # reference: error of A 1.99e-3 / 4.96e-4, of P 1.2e-2 / 2.97e-3, of g 2.07e-3 / 5.2e-4 at
    # dt = 0.04 / 0.02 (ratios ~4.0; the naive source gave an error of P of 0.65 at dt = 0.04).
    # Here the reference is dt = 0.005: its own error shifts the expected ratio to (64-1)/(16-1)
    # = 4.2. P is relative to |P_ref| (~2.8); the bound 2e-2 at dt = 0.04 is ~5x the measured
    # 1.2e-2 / 2.8 and far below the naive source's ~0.2.
    bb = _bb()
    k = _knobs(drive=1.0)
    final = {}
    for dt, n in [(0.04, 75), (0.02, 150), (0.005, 600)]:
        m = _model(k, L=16.0, nu=256, dt=dt, drive_taper=4.0)
        f, _ = m.run(m.initial_state(0.05 + 0.0j), n, k)
        final[dt] = (complex(f.A), float(bb.momentum(f.g, m.u, m.du, m.dx)), np.asarray(f.g))
    A_ref, P_ref, g_ref = final[0.005]
    err = {dt: (abs(final[dt][0] - A_ref), abs(final[dt][1] - P_ref) / abs(P_ref),
                np.max(np.abs(final[dt][2] - g_ref)))
           for dt in (0.04, 0.02)}
    assert err[0.04][1] < 2e-2, err
    for i, name in enumerate(("A", "P", "g")):
        assert 3.0 <= err[0.04][i] / err[0.02][i] <= 5.0, (name, err)


# ----------------------------------------------------------------------------- interface

@test
def step_interface_defaults_and_traced_knobs():
    # MPPI plant interface step(x, n, u) (guide, Interfaces): u = None means the model's knobs,
    # the plant is time-invariant, and knobs are traced arrays (vmap, a single trace under jit).
    bb = _bb()
    k0 = _knobs(gamma_d=0.3, nu_a=0.1, nu_f=0.1, nu_d=0.1)
    m = _model(k0, nx=16, nu=65, L=8.0)
    xi, u = np.asarray(m.xi), np.asarray(m.u)
    x = m.initial_state(0.2 + 0.1j, _interior(0.05 * _gaussian(u, 0.5, 1.5)[:, None] * np.cos(xi)[None, :]))
    a, b, c = m.step(x, 0, None), m.step(x, 0, k0), m.step(x, 7, k0)
    for y in (b, c):
        assert np.array_equal(a.g, y.g) and np.array_equal(a.A, y.A)
    ks = [k0, _knobs(gamma_d=0.5, nu_a=0.3, nu_f=0.0, nu_d=0.2, drive=0.7),
          _knobs(gamma_d=0.0, nu_a=0.0, nu_f=0.3, nu_d=0.05, drive=1.5)]
    stacked = jax.tree.map(lambda *v: jnp.stack(v), *ks)
    batch = jax.vmap(lambda k: m.step(x, 0, k))(stacked)
    for i, k in enumerate(ks):
        y = m.step(x, 0, k)
        assert np.allclose(batch.g[i], y.g, rtol=1e-13, atol=1e-15)
        assert np.allclose(batch.A[i], y.A, rtol=1e-13, atol=1e-15)
    traces = []
    f = jax.jit(lambda k: (traces.append(None), m.step(x, 0, k))[1])
    f(ks[0])
    y = f(ks[1])
    assert len(traces) == 1, "knobs must be traced, not static"
    assert np.allclose(y.A, m.step(x, 0, ks[1]).A, rtol=1e-13)
    # float32 / complex64 state stays in single precision and tracks float64
    k32 = _knobs(gamma_d=0.3, nu_a=0.1, nu_f=0.1, nu_d=0.1, dtype=jnp.float32)
    x32 = bb.BBState(g=jnp.asarray(x.g, jnp.float32), A=jnp.asarray(x.A, jnp.complex64))
    y32 = m.step(x32, 0, k32)
    assert y32.g.dtype == jnp.float32 and y32.A.dtype == jnp.complex64, (y32.g.dtype, y32.A.dtype)
    _, A32 = m.run(x32, 50, k32)
    _, A64 = m.run(x, 50, k0)
    assert A32.dtype == jnp.complex64
    A32, A64 = np.asarray(A32), np.asarray(A64)
    assert np.max(np.abs(A32 - A64)) < 1e-4 * np.max(np.abs(A64)), np.max(np.abs(A32 - A64))


# ----------------------------------------------------------------------------- diagnostics

@test
def fast_ion_flux_of_a_single_harmonic():
    # Gamma(u) = <Re(A e^{i xi}) g>_xi; for g = h(u) cos(xi + phi), A = a e^{i theta}:
    # Gamma = (a/2) h cos(theta - phi). omega_b = sqrt|A|, mode energy |A|^2.
    bb = _bb()
    m = _model(nx=16, nu=65, L=8.0)
    xi, u = np.asarray(m.xi), np.asarray(m.u)
    h = _interior(_gaussian(u, 0.0, 2.0)[:, None])[:, 0]
    g = h[:, None] * np.cos(xi + 0.7)[None, :]
    x = m.initial_state(0.8 * np.exp(0.3j), g)
    assert np.allclose(bb.fast_ion_flux(x, m), 0.4 * h * np.cos(0.3 - 0.7), atol=1e-13)
    assert np.allclose(bb.fast_ion_flux(m.initial_state(0.0 + 0.0j, g), m), 0.0, atol=1e-15)
    assert np.isclose(float(bb.bounce_frequency(x)), np.sqrt(0.8), rtol=1e-13)
    assert np.isclose(float(bb.mode_energy(x)), 0.64, rtol=1e-13)


@test
def frequency_shift_recovers_a_synthetic_chirp():
    # Primer convention delta_omega = -d(arg A)/dt (a structure at u0 has delta_omega = u0).
    # Linear chirp from -2 to +6 through many 2 pi wraps, amplitude-modulated.
    bb = _bb()
    dt, w0, c = 0.04, -2.0, 0.1
    t = dt * np.arange(2001)
    A = (1 + 0.5 * np.sin(t)) * np.exp(-1j * (w0 * t + 0.5 * c * t ** 2))
    dw = np.asarray(bb.frequency_shift(jnp.asarray(A), dt))
    assert dw.shape == A.shape
    assert np.allclose(dw[1:-1], (w0 + c * t)[1:-1], atol=c * dt), np.max(np.abs(dw - (w0 + c * t))[1:-1])


@test
def classify_regime_on_synthetic_signals():
    # Clear-cut synthetic |A| histories, each after a linear-growth transient where relevant.
    bb = _bb()
    dt, L = 0.04, 16.0
    t = dt * np.arange(1, 10001)                       # 400 time units
    growth = 0.8 / (1 + (0.8 / 1e-3 - 1) * np.exp(-0.8 * t))
    rng = np.random.default_rng(3)
    x = [0.123]
    for _ in range(int(t[-1] / 2) + 2):                # logistic map r = 4: chaotic
        x.append(4 * x[-1] * (1 - x[-1]))
    chaos = np.interp(t, 2.0 * np.arange(len(x)), x)
    rotate = np.exp(-0.2j * t)
    cases = {
        "damped": np.exp(-0.1 * t) * rotate,
        "steady": growth * (1 + 0.01 * np.sin(3 * t)) * rotate,
        "steady ": growth * (1 + 0.02 * rng.standard_normal(t.size)) * rotate,   # noisy steady
        "periodic": growth * (1 + 0.5 * np.sin(0.3 * t)) * rotate,
        "chaotic": growth * np.exp(np.asarray(chaos) - 0.5) * rotate,
        "runaway": np.minimum(1e-3 * np.exp(0.6 * t), 60.0) * rotate,         # 2 omega_b > 0.8 L
    }
    for expect, A in cases.items():
        got = bb.classify_regime(jnp.asarray(A), dt, L)
        assert got == expect.strip(), (expect, got)


@test
def classify_regime_from_theory_cells():
    # Knob settings whose regime follows from theory (drive 1, no drag or diffusion, A0 = 1e-3):
    # - damped: gamma_d = 1.5 > linear drive (truncated rate < 0; the step's linear map gives
    #   -0.44), so the mode decays.
    # - steady: gamma_d = 0.7, nu_a = 2: net linear rate 0.21 and nu_a / 0.21 ~ 9, well above the
    #   ~4.4 (gamma_L - gamma_d) Krook threshold for a stable steady state near marginality (Berk,
    #   Breizman & Pekker 1996); Krook saturation omega_b ~ 1.2 nu_a gamma_L/gamma_d ~ 3.4 stays
    #   well inside the runaway bound 0.4 L = 6.4 (Berk & Breizman 1990).
    # - runaway: gamma_d = 0, nu_a = 2: Krook keeps re-supplying the drive and there is no wave
    #   sink (budget: d/dt[P + (pi^2/2)|A|^2] = -nu_a P > 0), so the island grows past the domain.
    bb = _bb()
    for expect, gd, na, n in [("damped", 1.5, 0.5, 2500), ("steady", 0.7, 2.0, 7500),
                              ("runaway", 0.0, 2.0, 3750)]:
        k = _knobs(gamma_d=gd, nu_a=na)
        m = _model(k)
        A = _A_history(m, m.initial_state(1e-3), k, n)
        got = bb.classify_regime(jnp.asarray(A), m.dt, m.L)
        assert got == expect, (expect, gd, na, got, np.abs(A).max())


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {t.__name__}", flush=True)
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} tests passed")
    sys.exit(1 if failed else 0)
