"""
Correctness tests for the MPPI stack. Run:  python test_mppi.py
Each test prints PASS/FAIL; the script exits non-zero if any test fails.
"""
import os
import sys
import traceback

# Emulate 4 devices on the host so that the sharded (multi-GPU) code path is tested too.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from mppi_optimizer import MPPI, colored_noise, ess_weights
from control import TrajectoryControl, FourierModeActuator, FeedbackModeActuator
from pendulum import Pendulum, PendulumCost, simulate_policy
from pic_control import PICSimulation
from costs import ModeEnergyCost

TESTS = []
test = lambda f: TESTS.append(f) or f


@test
def colored_noise_marginal_std():
    key = jax.random.key(0)
    for T in (10, 11, 50):
        for g in (0.0, 1.0, 2.0, 5.0):
            eps = colored_noise(key, 20000, T, (2,), 0.7, g)
            assert eps.shape == (20000, T, 2)
            std_t = np.asarray(eps.std(axis=(0, 2)))           # per time step
            assert np.allclose(std_t, 0.7, rtol=0.04), (T, g, std_t.min(), std_t.max())


@test
def colored_noise_is_smoother_for_larger_gamma():
    key = jax.random.key(1)
    rough = [float(jnp.mean(jnp.diff(colored_noise(key, 4000, 50, (1,), 1.0, g), axis=1) ** 2))
             for g in (0.0, 1.0, 2.0, 3.0)]
    assert all(a > b for a, b in zip(rough, rough[1:])), rough


@test
def ess_weights_hit_target_and_are_affine_invariant():
    c = jax.random.exponential(jax.random.key(2), (4096,)) ** 2
    for frac in (0.01, 0.1, 0.5):
        w, lam, ess = ess_weights(c, frac)
        assert abs(float(ess) / 4096 - frac) < 1e-3 * 4096 / 4096 + 0.002, (frac, float(ess))
        w2, lam2, _ = ess_weights(3e-5 * c + 17.0, frac)    # tiny scale + offset
        assert np.allclose(w, w2, atol=1e-10), "weights must be affine invariant"
        assert np.isclose(float(lam2), 3e-5 * float(lam), rtol=1e-6)
    w, lam, ess = ess_weights(jnp.ones(100), 0.1)            # degenerate costs
    assert np.allclose(w, 0.01) and np.isinf(float(lam))


def _pendulum_problem(n_samples=256, horizon=20, u_max=2.0, cost_kw=None):
    sim = Pendulum(dt=0.05)
    cost = PendulumCost(0.05, **(cost_kw or {}))
    mppi = MPPI(horizon=horizon, n_samples=n_samples, running_cost=cost.running,
                terminal_cost=cost.terminal, sigma=2 * u_max, gamma=1.0, ess_frac=0.1, n_iter=2)
    control = TrajectoryControl(horizon, shape=(1,), u_max=u_max)
    return sim, cost, mppi, control


@test
def projection_idempotent_and_update_feasible():
    sim, cost, mppi, control = _pendulum_problem(u_max=2.0)
    p = jnp.linspace(-5, 5, 20)[:, None]
    assert np.array_equal(control.project(control.project(p)), control.project(p))
    x0s = jnp.array([[jnp.pi, 0.0]])
    new, info = mppi.plan(sim, control, x0s, control.params, jax.random.key(0), 0)
    assert float(jnp.max(jnp.abs(new))) <= 2.0 + 1e-12      # sigma = 2 u_max: heavy clipping
    act = jax.vmap(lambda n: control(n, new))(jnp.arange(20))
    assert np.array_equal(act, new), "actuation of a feasible plan must equal the plan"


@test
def multiple_initial_conditions():
    sim, cost, mppi, control = _pendulum_problem()
    x0s = jnp.array([[0.3, 0.0], [-0.2, 0.1], [0.1, -0.3]])
    new, info = mppi.plan(sim, control, x0s, control.params, jax.random.key(0), 0)
    assert new.shape == control.params.shape and info["ess"].shape == (2,)
    res = mppi.run(sim, control, x0s, 5, key=jax.random.key(0), verbose=False)
    assert res["records"].shape == (5, 3, 2)


@test
def mpc_improves_on_nominal_and_cost_decreases():
    sim, cost, mppi, control = _pendulum_problem(n_samples=512)
    x0s = jnp.array([[0.5, 0.0]])
    new, info = mppi.plan(sim, control, x0s, control.params, jax.random.key(3), 0)
    c0 = mppi.predicted_cost(sim, control, x0s, control.params, 0)
    c1 = mppi.predicted_cost(sim, control, x0s, new, 0)
    assert float(c1) < float(c0), (float(c0), float(c1))


@test
def absolute_time_reaches_the_cost():
    # ref = 0 on [0, 2), pi on [2, 4). Upright state with zero torque stays at theta = 0.
    kw = dict(ref_a=0.0, ref_b=np.pi, ref_period=4.0)
    sim, cost, mppi, control = _pendulum_problem(cost_kw=kw)
    x0 = jnp.array([0.0, 0.0])
    p = jnp.zeros((20, 1))
    c_early = mppi.rollout_cost(sim, control, x0, p, 0)     # states at t in (0, 1]: ref 0
    c_late = mppi.rollout_cost(sim, control, x0, p, 40)     # states at t in (2, 3]: ref pi
    assert np.isclose(float(c_early), 0.0, atol=1e-12), float(c_early)
    assert np.isclose(float(c_late), 4.0 + 5.0 * 4.0, rtol=1e-12), float(c_late)  # mean 4 + terminal 5*4


@test
def replay_reproduces_closed_loop():
    sim, cost, mppi, control = _pendulum_problem()
    x0s = jnp.array([[jnp.pi, 0.0]])
    res = mppi.run(sim, control, x0s, 30, key=jax.random.key(0), chunk=7, verbose=False)
    rep = TrajectoryControl(30, shape=(1,), u_max=2.0, init=res["applied_params"])
    xs, us = simulate_policy(sim, x0s[0], lambda x, n: rep(n), 30)
    assert np.array_equal(np.ravel(us), np.ravel(res["actuations"])), "replayed actuations differ"
    assert np.allclose(xs[1:], res["records"][:, 0], atol=1e-12)


@test
def n_apply_shift_consistency():
    sim, cost, mppi, control = _pendulum_problem()
    mppi3 = MPPI(horizon=20, n_samples=128, running_cost=cost.running, terminal_cost=cost.terminal,
                 sigma=1.0, n_apply=3)
    res = mppi3.run(sim, control, jnp.array([[0.2, 0.0]]), 4, key=jax.random.key(0), verbose=False)
    assert res["records"].shape == (12, 1, 2) and res["info"]["ess"].shape == (4,)


@test
def fourier_actuator_modes_dc_and_projection():
    N = 64
    act = FourierModeActuator(1, (N,), (10.0,), n_modes_space=3, include_dc=True, trajectory=5, u_max=0.5)
    p = jnp.zeros(act.params.shape).at[2, 1, 0].set(0.3)     # Re of mode 1 at time step 2
    p = p.at[2, 0, 0].set(0.2)                               # DC at time step 2
    E = act(2, p)
    x = jnp.arange(N) * 10.0 / N
    expect = 0.2 / np.sqrt(N) + 2 * 0.3 / np.sqrt(N) * np.cos(2 * np.pi * x / 10.0)
    assert E.shape == (N, 1) and np.allclose(E[:, 0], expect, atol=1e-12)
    big = p * 10
    assert np.array_equal(act.project(act.project(big)), act.project(big))
    assert np.allclose(act(2, big), act(2, act.project(big)))


def _small_pic(**kw):
    return PICSimulation(1, (10.0,), 8000, (64,), 1.0, 2.4, 0.5, 0.1, 1.0, **kw)


@test
def mode_energy_matches_field_energy():
    sim = _small_pic()
    x = sim.create_y0(jax.random.key(0), eps_pos=5.0)
    E, _ = sim.poisson_solver(x[3])
    W_grid = 0.5 * float(jnp.prod(sim.dx)) * float(jnp.sum(E ** 2))
    # all non-DC modes except Nyquist (m=32): poisson_solver takes .real of ifft(-ik phi),
    # which drops the (purely imaginary) Nyquist field, so it is excluded from the comparison
    cost_all = ModeEnergyCost(sim, modes=list(range(1, 32)))
    assert np.isclose(float(cost_all.mode_energy(x[3])), W_grid, rtol=1e-10)
    c12 = ModeEnergyCost(sim, modes=[1, 2])
    assert 0 < float(c12.mode_energy(x[3])) < W_grid


@test
def pic_sorting_keeps_dynamics():
    a, b = _small_pic(), _small_pic(n_sort=1)
    x0 = a.create_y0(jax.random.key(1), eps_pos=5.0)
    xa, xb = x0, x0
    for n in range(10):
        xa, xb = a.step(xa, n), b.step(xb, n)
    assert np.allclose(xa[3], xb[3], atol=1e-10), "sorted run diverged (acc not permuted?)"
    assert np.allclose(np.sort(xa[1][:, 0]), np.sort(xb[1][:, 0]), atol=1e-10)


@test
def pic_mppi_smoke():
    sim = _small_pic()
    cost = ModeEnergyCost(sim, modes=[1, 2], control_weight=0.05)
    act = FourierModeActuator(1, sim.N_mesh, sim.boxsize, n_modes_space=2, trajectory=5, u_max=0.5)
    mppi = MPPI(horizon=5, n_samples=16, running_cost=cost.running, terminal_cost=cost.terminal,
                sigma=0.2, gamma=1.0)
    x0 = sim.create_y0(jax.random.key(0))
    x0s = jax.tree.map(lambda a: a[None], x0)
    res = mppi.run(sim, act, x0s, 3, key=jax.random.key(0), verbose=False,
                   record_fn=lambda x: x[3])
    assert res["records"].shape == (3, 1, 64) and np.all(np.isfinite(res["info"]["cost_pred"]))


@test
def two_scale_noise_mixture():
    sim, cost, mppi, control = _pendulum_problem()
    m = MPPI(horizon=20, n_samples=4000, running_cost=cost.running, terminal_cost=cost.terminal,
             sigma=3.0, gamma=2.0, sigma_small=0.3, small_frac=0.25)
    eps = m.sample_noise(jax.random.key(0), jnp.zeros((20, 1)))
    assert m.n_small == 1000
    assert np.isclose(float(eps[:3000].std()), 3.0, rtol=0.03), float(eps[:3000].std())
    assert np.isclose(float(eps[3000:].std()), 0.3, rtol=0.03), float(eps[3000:].std())


@test
def state_dependent_sigma():
    sim, cost, mppi, control = _pendulum_problem()
    f = lambda x: 0.5 + jnp.abs(x[0])                        # scale grows with |theta|
    m = MPPI(horizon=20, n_samples=256, running_cost=cost.running, terminal_cost=cost.terminal,
             sigma=1.0, gamma=1.0, sigma_fn=f)
    _, info = m.plan(sim, control, jnp.array([[1.5, 0.0]]), control.params, jax.random.key(0), 0)
    assert np.allclose(info["sigma_scale"], 2.0)
    eps = m.sample_noise(jax.random.key(0), jnp.zeros((20, 1)), 2.0)
    assert np.isclose(float(eps.std()), 2.0, rtol=0.05)


@test
def elitist_updates_never_worsen_the_plan():
    sim = Pendulum(dt=0.05)
    cost = PendulumCost(0.05, w_u=1e-4, w_terminal=0.0, angle_cost="quad")
    ctl = TrajectoryControl(20, (1,), u_max=40.0)
    x0 = jnp.array([[1e-3, 0.0]])
    kw = dict(horizon=20, n_samples=512, n_iter=10, running_cost=cost.running,
              terminal_cost=cost.terminal, sigma=20.0, gamma=3.0)
    c0 = float(MPPI(**kw).predicted_cost(sim, ctl, x0, ctl.params, 0))
    for el in (True, False):
        m = MPPI(**kw, elitist=el)
        p, info = m.plan(sim, ctl, x0, ctl.params, jax.random.key(0), 0)
        c = float(m.predicted_cost(sim, ctl, x0, p, 0))
        if el:
            assert c <= c0 + 1e-15 and np.all(np.diff(info["cost_accepted"]) <= 1e-15), (c0, c)
    # (without elitism the noisy average typically degrades this near-optimal plan)


@test
def frozen_cost_time_hides_future_reference():
    sim = Pendulum(dt=0.05)
    cost = PendulumCost(0.05, ref_a=0.0, ref_b=np.pi, ref_period=2.0, w_terminal=0.0)
    ctl = TrajectoryControl(20, (1,), u_max=2.0)
    x0 = jnp.array([0.0, 0.0])
    kw = dict(horizon=20, n_samples=16, running_cost=cost.running, terminal_cost=cost.terminal, sigma=1.0)
    p = jnp.zeros((20, 1))
    # plan starting at t = 0.5 s: the reference switches to pi at t = 1.0 s (inside the horizon)
    assert float(MPPI(**kw).rollout_cost(sim, ctl, x0, p, 10)) > 1.0
    assert float(MPPI(**kw, freeze_cost_time=True).rollout_cost(sim, ctl, x0, p, 10)) == 0.0


@test
def feedback_actuator_measures_and_cancels():
    sim = _small_pic()
    x = sim.create_y0(jax.random.key(0), eps_pos=5.0)
    E, _ = sim.poisson_solver(x[3])
    fb = FeedbackModeActuator(sim, n_modes=3, trajectory=4, u_max=10.0, g_init=1.0)
    a = fb.measure(x[3])
    a_ref = 2.0 * jnp.fft.rfft(E[:, 0])[1:4] / sim.N_mesh[0]
    assert np.allclose(a, a_ref, rtol=1e-10, atol=1e-14)
    u = fb(2, None, x)                                          # G = 1 (unclipped)
    tot = jnp.fft.rfft((E + u)[:, 0])
    assert np.allclose(tot[1:4], 0.0, atol=1e-12 * float(jnp.abs(jnp.fft.rfft(E[:, 0])).max()))
    assert np.allclose(tot[4:], jnp.fft.rfft(E[:, 0])[4:])      # other modes untouched
    # complex gain i: response rotated by 90 degrees; clipping respected
    p = jnp.zeros(fb.params.shape).at[:, 3:6, 0].set(1.0)       # G = i
    assert np.allclose(jnp.fft.rfft(fb(0, p, x)[:, 0])[1:4] * 2 / sim.N_mesh[0], -1j * a, atol=1e-12)
    small = FeedbackModeActuator(sim, n_modes=3, trajectory=1, u_max=1e-4, g_init=1.0)
    c = jnp.fft.rfft(small(0, None, x)[:, 0])[1:4] * 2 / sim.N_mesh[0]
    assert float(jnp.max(jnp.abs(c.real))) <= 1e-4 + 1e-12 and float(jnp.max(jnp.abs(c.imag))) <= 1e-4 + 1e-12


@test
def mppi_over_feedback_gains():
    from pic_control import ParticleSubsample
    plant = _small_pic()
    planner = PICSimulation(1, (10.0,), 4000, (64,), 1.0, 2.4, 0.5, 0.1, 1.0)
    obs = ParticleSubsample(planner, plant.N_particles)
    cost = ModeEnergyCost(planner, modes=[1, 2])
    fb = FeedbackModeActuator(planner, n_modes=2, trajectory=5, u_max=0.5, g_init=0.0)
    mesh = jax.make_mesh((4,), ("samples",), axis_types=(jax.sharding.AxisType.Auto,))
    x0s = jax.tree.map(lambda a: a[None], plant.create_y0(jax.random.key(0)))
    for m in (None, mesh):
        mp = MPPI(horizon=5, n_samples=16, running_cost=cost.running, terminal_cost=cost.terminal,
                  sigma=0.3, gamma=2.0, mesh=m)
        r = mp.run(planner, fb, x0s, 3, key=jax.random.key(0), plant=plant, observe=obs,
                   verbose=False, record_fn=lambda x: x[3])
        assert r["actuations"].shape == (3, 1, 64, 1)              # one actuation per plant state
        assert r["applied_params"].shape == (3, 4, 1)
        assert np.all(np.isfinite(r["info"]["cost_pred"]))
        assert float(np.abs(r["applied_params"]).max()) <= 3.0
    # stationary (constant) gains: 1 x (2M, 1) policy, not shifted between replans
    fb1 = FeedbackModeActuator(planner, n_modes=2, trajectory=1, u_max=0.5, g_init=1.0)
    ms = MPPI(horizon=5, n_samples=16, running_cost=cost.running, terminal_cost=cost.terminal,
              sigma=0.3, stationary=True)
    r = ms.run(planner, fb1, x0s, 3, key=jax.random.key(0), plant=plant, observe=obs,
               verbose=False, record_fn=lambda x: x[3])
    assert r["applied_params"].shape == (3, 4, 1) and r["final_params"].shape == (1, 4, 1)
    assert np.allclose(r["applied_params"][-1], r["final_params"][0])
    # planner ensemble: 2 disjoint subsets per plant state; cost = mean over the subsets
    obs2 = ParticleSubsample(planner, plant.N_particles, ensemble=2)
    xo = obs2(jax.tree.map(lambda a: a[0], x0s))
    assert xo[0].shape == (2, 4000, 1) and not np.allclose(xo[0][0], xo[0][1])
    r = ms.run(planner, fb1, x0s, 2, key=jax.random.key(0), plant=plant, observe=obs2,
               verbose=False, record_fn=lambda x: x[3])
    c_ens = float(ms.predicted_cost(planner, fb1, xo, r["final_params"], 0))
    c_sep = np.mean([float(ms.predicted_cost(planner, fb1, jax.tree.map(lambda a: a[i:i + 1], xo),
                                             r["final_params"], 0)) for i in range(2)])
    assert np.isclose(c_ens, c_sep, rtol=1e-10)


@test
def fourier_actuator_amplitude_norm():
    N, L = 64, 10.0
    act = FourierModeActuator(1, (N,), (L,), n_modes_space=3, include_dc=True, trajectory=2,
                              u_max=1.0, norm="amplitude")
    p = jnp.zeros(act.params.shape).at[1, 0, 0].set(0.1)    # DC
    p = p.at[1, 2, 0].set(0.4).at[1, 2 + 3, 0].set(-0.2)    # mode 2: a = 0.4, b = -0.2
    x = jnp.arange(N) * L / N
    k = 2 * np.pi * 2 / L
    assert np.allclose(act(1, p)[:, 0], 0.1 + 0.4 * np.cos(k * x) + 0.2 * np.sin(k * x), atol=1e-12)


@test
def planner_with_fewer_particles():
    from pic_control import ParticleSubsample
    plant = _small_pic()                                         # 8000 particles
    planner = PICSimulation(1, (10.0,), 4000, (64,), 1.0, 2.4, 0.5, 0.1, 1.0)
    obs = ParticleSubsample(planner, plant.N_particles)
    x0 = plant.create_y0(jax.random.key(0))
    xo = obs(x0)
    assert xo[0].shape == (4000, 1) and np.isclose(float(xo[3].mean()), 1.0, rtol=1e-6)
    assert np.isclose(float(jnp.mean(xo[1][:2000])), -float(jnp.mean(xo[1][2000:])), rtol=0.05)
    cost = ModeEnergyCost(planner, modes=[1, 2])
    act = FourierModeActuator(1, plant.N_mesh, plant.boxsize, n_modes_space=2, trajectory=5,
                              u_max=0.5, norm="amplitude")
    m = MPPI(horizon=5, n_samples=16, running_cost=cost.running, terminal_cost=cost.terminal,
             sigma=0.1, gamma=2.0)
    x0s = jax.tree.map(lambda a: a[None], x0)
    r = m.run(planner, act, x0s, 3, key=jax.random.key(0), plant=plant, observe=obs,
              verbose=False, record_fn=lambda x: x[0], warmup_plans=1)
    assert r["records"].shape == (3, 1, 8000, 1)             # plant state is recorded
    assert np.all(np.isfinite(r["info"]["cost_pred"]))


@test
def sharded_costs_match_unsharded():
    assert len(jax.devices()) >= 4, jax.devices()
    sim = _small_pic()
    cost = ModeEnergyCost(sim, modes=[1, 2], control_weight=0.05)
    act = FourierModeActuator(1, sim.N_mesh, sim.boxsize, n_modes_space=2, trajectory=5, u_max=0.5)
    mesh = jax.make_mesh((4,), ("samples",), axis_types=(jax.sharding.AxisType.Auto,))
    kw = dict(horizon=5, n_samples=8, running_cost=cost.running, terminal_cost=cost.terminal,
              sigma=0.2, gamma=1.0)
    m1, m4 = MPPI(**kw, elitist=False), MPPI(**kw, mesh=mesh, elitist=False)
    x0s = jax.tree.map(lambda a: a[None], sim.create_y0(jax.random.key(0)))
    p1, i1 = eqx_jit_plan(m1, sim, act, x0s)
    p4, i4 = eqx_jit_plan(m4, sim, act, x0s)
    assert np.allclose(p1, p4, atol=1e-12) and np.allclose(i1["cost_mean"], i4["cost_mean"], rtol=1e-12)
    r = m4.run(sim, act, x0s, 2, key=jax.random.key(0), verbose=False, record_fn=lambda x: x[3])
    assert np.all(np.isfinite(r["info"]["cost_pred"]))
    # elitist acceptance under sharding (its extra single rollout runs replicated)
    e1, e4 = MPPI(**kw, elitist=True), MPPI(**kw, mesh=mesh, elitist=True)
    q1, j1 = eqx_jit_plan(e1, sim, act, x0s)
    q4, j4 = eqx_jit_plan(e4, sim, act, x0s)
    assert np.allclose(q1, q4, atol=1e-12) and np.allclose(j1["cost_accepted"], j4["cost_accepted"], rtol=1e-12)


def eqx_jit_plan(m, sim, act, x0s):
    import equinox as eqx
    f = eqx.filter_jit(lambda m, sim, act, x0s: m.plan(sim, act, x0s, act.params, jax.random.key(1), 0))
    return f(m, sim, act, x0s)


@test
def energy_shaping_zero_on_reference():
    c = PendulumCost(0.05, w_energy=1.0, ref_a=0.0, ref_b=np.pi, ref_period=4.0)
    assert float(c.state_cost(jnp.array([0.0, 0.0]), 0)) == 0.0           # upright at rest, ref up
    assert float(c.state_cost(jnp.array([np.pi, 0.0]), 50)) < 1e-24       # down at rest, ref down
    assert np.isclose(float(c.state_cost(jnp.array([np.pi, 0.0]), 0)), 4.0 + 4.0)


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
