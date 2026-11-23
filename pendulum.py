"""
Torque-actuated pendulum testbed for MPPI (simulator + cost + LQR baseline).

Convention: theta = 0 is UPRIGHT (unstable), theta = pi is hanging down (stable):
    theta' = omega
    omega' = (g/L) sin(theta) - b omega/(m L^2) + (u + d(t)) / (m L^2)
with viscous friction b and an optional (unmodelled) disturbance d(t) = A sin(w t).
Integrated with RK4 (n_sub substeps per control interval dt, zero-order-hold u).
"""
import numpy as np
import scipy.linalg
import jax
import jax.numpy as jnp
import equinox as eqx


class Pendulum(eqx.Module):
    dt: float = eqx.field(static=True)
    m: float = eqx.field(static=True)
    L: float = eqx.field(static=True)
    g: float = eqx.field(static=True)
    b: float = eqx.field(static=True)
    n_sub: int = eqx.field(static=True)
    dist_amp: float = eqx.field(static=True)
    dist_freq: float = eqx.field(static=True)

    def __init__(self, dt=0.05, m=1.0, L=1.0, g=10.0, b=0.0, n_sub=2, dist_amp=0.0, dist_freq=1.7):
        self.dt, self.m, self.L, self.g, self.b = float(dt), float(m), float(L), float(g), float(b)
        self.n_sub, self.dist_amp, self.dist_freq = int(n_sub), float(dist_amp), float(dist_freq)

    def f(self, x, u, t):
        th, om = x[0], x[1]
        I = self.m * self.L ** 2
        d = self.dist_amp * jnp.sin(self.dist_freq * t)
        return jnp.stack([om, (self.g / self.L) * jnp.sin(th) - self.b * om / I + (u + d) / I])

    def step(self, x, n, u):
        u = jnp.reshape(u, ())
        h = self.dt / self.n_sub
        t0 = n * self.dt

        def rk4(i, x):
            t = t0 + i * h
            k1 = self.f(x, u, t)
            k2 = self.f(x + 0.5 * h * k1, u, t + 0.5 * h)
            k3 = self.f(x + 0.5 * h * k2, u, t + 0.5 * h)
            k4 = self.f(x + h * k3, u, t + h)
            return x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        return jax.lax.fori_loop(0, self.n_sub, rk4, x)


class PendulumCost(eqx.Module):
    """
    stage    = state_cost + w_u * u^2,     terminal = w_terminal * state_cost
    state_cost = w_theta * A(theta - ref(t)) + w_omega * omega^2
               + w_energy * ((E - E_ref) / (m g L))^2
    with E = m L^2 omega^2 / 2 + m g L cos(theta) and E_ref = m g L cos(ref) (energy of
    resting at the reference). A(e) = 2(1-cos e) (angle_cost="cos") or wrap(e)^2 ("quad");
    both equal e^2 near e = 0, but "cos" is flat at e = pi. The energy
    term (energy shaping) rewards pumping/removing energy towards the reference orbit and
    removes the "lean" local minimum of the pure angle cost in torque-limited swing-up.
    ref(t) is a constant (ref_period=None) or a square wave ref_a (first half) / ref_b.
    """
    dt: float = eqx.field(static=True)
    w_theta: float = eqx.field(static=True)
    w_omega: float = eqx.field(static=True)
    w_u: float = eqx.field(static=True)
    w_terminal: float = eqx.field(static=True)
    ref_a: float = eqx.field(static=True)
    ref_b: float = eqx.field(static=True)
    ref_period: float = eqx.field(static=True)
    w_energy: float = eqx.field(static=True)
    angle_cost: str = eqx.field(static=True)
    m: float = eqx.field(static=True)
    g: float = eqx.field(static=True)
    L: float = eqx.field(static=True)

    def __init__(self, dt, w_theta=1.0, w_omega=0.1, w_u=0.01, w_terminal=5.0,
                 ref_a=0.0, ref_b=0.0, ref_period=None, w_energy=0.0, m=1.0, g=10.0, L=1.0,
                 angle_cost="cos"):
        if angle_cost not in ("cos", "quad"):
            raise ValueError(angle_cost)
        self.angle_cost = angle_cost
        self.w_energy, self.m, self.g, self.L = float(w_energy), float(m), float(g), float(L)
        self.dt, self.w_theta, self.w_omega, self.w_u = float(dt), float(w_theta), float(w_omega), float(w_u)
        self.w_terminal, self.ref_a, self.ref_b = float(w_terminal), float(ref_a), float(ref_b)
        self.ref_period = None if ref_period is None else float(ref_period)

    def ref(self, t):
        if self.ref_period is None:
            return jnp.full_like(jnp.asarray(t, dtype=jnp.result_type(float)), self.ref_a)
        return jnp.where(jnp.mod(t, self.ref_period) < 0.5 * self.ref_period, self.ref_a, self.ref_b)

    def state_cost(self, x, n):
        ref = self.ref(n * self.dt)
        e = x[0] - ref
        if self.angle_cost == "cos":     # 2(1 - cos e): periodic, flat (zero slope) at e = pi
            c = self.w_theta * 2.0 * (1.0 - jnp.cos(e))
        else:                            # wrap(e)^2: same near 0, steep far from the target
            c = self.w_theta * jnp.arctan2(jnp.sin(e), jnp.cos(e)) ** 2
        c = c + self.w_omega * x[1] ** 2
        if self.w_energy:
            mgL = self.m * self.g * self.L
            E = 0.5 * self.m * self.L ** 2 * x[1] ** 2 + mgL * jnp.cos(x[0])
            c = c + self.w_energy * ((E - mgL * jnp.cos(ref)) / mgL) ** 2
        return c

    def running(self, sim, x, u, n):
        return self.state_cost(x, n) + self.w_u * jnp.sum(u ** 2)

    def terminal(self, sim, x, n):
        return self.w_terminal * self.state_cost(x, n)


# ---------------------------------------------------------------------- baselines
def lqr_gain(sim: Pendulum, Q, R):
    """Discrete-time LQR gain K (u = -K x) for the linearisation about the upright state."""
    I = sim.m * sim.L ** 2
    A = np.array([[0.0, 1.0], [sim.g / sim.L, -sim.b / I]])
    B = np.array([[0.0], [1.0 / I]])
    M = scipy.linalg.expm(np.block([[A, B], [np.zeros((1, 3))]]) * sim.dt)  # ZOH discretisation
    Ad, Bd = M[:2, :2], M[:2, 2:]
    P = scipy.linalg.solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)


def simulate_policy(sim: Pendulum, x0, policy, n_steps):
    """Closed loop with a state-feedback policy(x, n) -> u. Returns (states (n+1,2), u (n,))."""
    def body(x, n):
        u = policy(x, n)
        return sim.step(x, n, u), (x, u)
    xT, (xs, us) = jax.lax.scan(body, jnp.asarray(x0), jnp.arange(n_steps))
    return np.vstack([np.asarray(xs), np.asarray(xT)[None]]), np.asarray(us)


def computed_torque_policy(sim: Pendulum, cost, u_max, wn=10.0, zeta=1.0):
    """
    Feedback-linearising PD tracker using the exact model (a strong reference baseline):
        u = I (-wn^2 e - 2 zeta wn omega) - mgL sin(theta) + b omega,  saturated at u_max,
    with e = wrap(theta - ref(t_next)).
    """
    I, mgL = sim.m * sim.L ** 2, sim.m * sim.g * sim.L

    def pol(x, n):
        r = cost.ref((n + 1) * sim.dt)
        e = jnp.arctan2(jnp.sin(x[0] - r), jnp.cos(x[0] - r))
        u = I * (-wn ** 2 * e - 2 * zeta * wn * x[1]) - mgL * jnp.sin(x[0]) + sim.b * x[1]
        return jnp.clip(u, -u_max, u_max)
    return pol
