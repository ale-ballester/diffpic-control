"""
Model Predictive Path Integral (MPPI) control in JAX / Equinox.

Interfaces
----------
Simulator ``sim`` (an eqx.Module) must provide
    sim.step(x, n, u) -> x_next
        Advance the state ``x`` (any pytree) by one time step. ``n`` is the absolute
        integer step index at the start of the step, ``u`` the actuation applied.

Controller ``control`` (an eqx.Module) must provide
    control._params                  raw parameter trajectory, shape (horizon, *param_shape)
    control.project(params) -> params
        Idempotent projection onto a convex feasible set (e.g. a box). Used on the
        perturbed samples, so the MPPI update (a convex combination of feasible
        samples) is feasible by construction and never needs clamping again.
    control(n, params) -> u
        Actuation for local horizon step ``n`` given a parameter trajectory.
    Feedback controllers set the class attribute ``uses_state = True`` and are called as
    control(n, params, x) with the current state x (before the step): the parameters are
    then a policy (e.g. feedback gains) rather than an actuation sequence. In rollouts x is
    the planner's state; when applied to the plant, x is each plant state.

Costs (callables, may be eqx.Modules / bound methods holding arrays)
    running_cost(sim, x_next, u, n_next) -> scalar   evaluated after every step
    terminal_cost(sim, x_H, n_H) -> scalar           evaluated at the end of the horizon
    The rollout cost is   mean_n running_cost  +  terminal_cost.
    ``n_next`` / ``n_H`` are absolute step indices of the state passed in, so
    time-dependent references (tracking) see the true time, not horizon-local time.

Temperature
-----------
The inverse temperature is chosen adaptively at every MPPI iteration so that the
effective sample size of the importance weights equals ``ess_frac * n_samples``
(bisection in log-temperature). The resulting weights are invariant to any affine
rescaling of the cost (L -> a L + b, a > 0), so no cost-scale-dependent tuning of a
temperature is required.
"""
import time
from typing import Any, Callable, Optional

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from jax.sharding import Mesh, PartitionSpec as P


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
def identity(x):
    return x


def _observe_batch(observe, xs):
    """Planner states for a batch of plant states. An observe map with ``ensemble = E > 1``
    returns E planner states per plant state; they are flattened into the batch, so MPPI
    averages every sample's cost over all of them."""
    xo = jax.vmap(observe)(xs)
    E = getattr(observe, "ensemble", 1)
    if E > 1:
        xo = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), xo)
    return xo


def _actuate(control, n, params, x):
    """Actuation at local step n: feedback controllers also receive the current state."""
    if getattr(control, "uses_state", False):
        return control(n, params, x)
    return control(n, params)


def set_params(control, new_params):
    """Return a copy of ``control`` with its raw parameter trajectory replaced."""
    return eqx.tree_at(lambda c: c._params, control, new_params, is_leaf=lambda x: x is None)


def colored_noise(key, n_samples, horizon, param_shape, sigma, gamma, dtype=None):
    """
    Gaussian noise of shape (n_samples, horizon, *param_shape), correlated along the time
    axis with power spectral density S(f) ~ f^(-gamma). gamma = 0 gives white noise.

    The marginal (per time step) standard deviation is exactly ``sigma`` for every gamma:
    with x = irfft(X) (norm='backward'), Re/Im X_k ~ N(0, a_k^2) independently,
        Var(x_t) = (1/T^2) [a_0^2 + 4 sum_{0<k<T/2} a_k^2 + a_{T/2}^2 (T even)],
    because irfft discards the imaginary parts of the DC and Nyquist bins.
    ``sigma`` may be a scalar or an array broadcastable to ``param_shape``.
    """
    dtype = dtype or jnp.result_type(float)
    T = int(horizon)
    nf = T // 2 + 1
    f = jnp.arange(nf, dtype=dtype) / T
    f = jnp.maximum(f, 1.0 / T)                       # regularise the DC bin
    amp = f ** (-jnp.asarray(gamma, dtype) / 2.0)      # (nf,)
    w = jnp.full((nf,), 4.0, dtype).at[0].set(1.0)
    if T % 2 == 0:
        w = w.at[-1].set(1.0)
    var = jnp.sum(w * amp ** 2) / T ** 2
    amp = amp / jnp.sqrt(var)                          # unit marginal variance
    shape = (2, n_samples, nf) + tuple(param_shape)
    z = jax.random.normal(key, shape, dtype)
    amp = amp.reshape((1, 1, nf) + (1,) * len(param_shape))
    z = amp * z
    eps = jnp.fft.irfft(z[0] + 1j * z[1], n=T, axis=1)
    return jnp.asarray(sigma, dtype) * eps


def ess_weights(costs, ess_frac, n_bisect=60):
    """
    Importance weights w_i ~ exp(-(c_i - min c)/lam) with lam chosen such that
    ESS = (sum w)^2 / sum w^2 = ess_frac * N.

    ESS is monotonically increasing in lam (d log ESS / d(1/lam) = 2(E_q[c] - E_p[c]) <= 0
    with p ~ e^{-c/lam}, q ~ e^{-2c/lam}), so bisection in log(lam) is exact up to tolerance.
    Costs are normalised by their standard deviation before the bisection (numerical
    conditioning only; the weights do not depend on it).

    Returns (weights, lam in original cost units, achieved ESS).
    """
    N = costs.shape[0]
    c = costs - jnp.min(costs)
    scale = jnp.std(c)
    degenerate = scale <= 1e-30 * (1.0 + jnp.abs(jnp.min(costs)))
    c = c / jnp.where(degenerate, 1.0, scale)
    target = jnp.clip(ess_frac * N, 1.0, N)

    def ess(loglam):
        w = jnp.exp(-c / jnp.exp(loglam))
        return jnp.sum(w) ** 2 / jnp.sum(w ** 2)

    def body(_, lohi):
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        too_peaked = ess(mid) < target          # need a larger temperature
        return jnp.where(too_peaked, mid, lo), jnp.where(too_peaked, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_bisect, body, (jnp.log(1e-6), jnp.log(1e6)))
    loglam = 0.5 * (lo + hi)
    w = jnp.exp(-c / jnp.exp(loglam))
    w = jnp.where(degenerate, jnp.ones_like(w), w)
    w = w / jnp.sum(w)
    lam = jnp.where(degenerate, jnp.inf, jnp.exp(loglam) * scale)
    return w, lam, 1.0 / jnp.sum(w ** 2)


def replicate(tree, mesh):
    """device_put all array leaves of a pytree replicated over ``mesh``."""
    if mesh is None:
        return tree
    sh = jax.sharding.NamedSharding(mesh, P())
    dyn, static = eqx.partition(tree, eqx.is_array)
    return eqx.combine(jax.device_put(dyn, sh), static)


# ----------------------------------------------------------------------------------
# MPPI
# ----------------------------------------------------------------------------------
@eqx.filter_jit
def _mpc_chunk_jit(me, sim, plant, control, xs, p, key, n0, n, record_fn, observe):
    # module-level so the compilation cache is shared across MPPI.run calls
    return me.mpc_chunk(sim, plant, control, xs, p, key, n0, n, record_fn, observe)


@eqx.filter_jit
def _observe_jit(observe, xs):
    return _observe_batch(observe, xs)


@eqx.filter_jit
def _plan_jit(me, sim, control, xs, p, key, n0):
    return me.plan(sim, control, xs, p, key, n0)


class MPPI(eqx.Module):
    horizon: int = eqx.field(static=True)          # planning horizon (steps)
    n_samples: int = eqx.field(static=True)        # rollouts per iteration (incl. nominal)
    n_iter: int = eqx.field(static=True)           # MPPI iterations per replan (warm-started)
    n_apply: int = eqx.field(static=True)          # plant steps executed per replan
    sample_batch_size: Optional[int] = eqx.field(static=True)  # lax.map chunking (memory)
    mesh: Optional[Mesh] = eqx.field(static=True)  # shard samples over devices if given
    sigma: jax.Array                               # exploration std (scalar or per-param)
    sigma_small: jax.Array                         # std of the "fine" sample population
    n_small: int = eqx.field(static=True)          # number of samples drawn with sigma_small
    gamma: jax.Array                               # noise colour exponent (0 = white)
    ess_frac: jax.Array                            # target ESS / n_samples
    running_cost: Callable
    terminal_cost: Callable
    sigma_fn: Optional[Callable]                   # state-dependent multiplier of sigma(s)
    elitist: bool = eqx.field(static=True)         # monotone acceptance of updates
    freeze_cost_time: bool = eqx.field(static=True)  # costs see the plan start time only
    stationary: bool = eqx.field(static=True)      # params are a time-invariant policy

    def __init__(self, *, horizon, n_samples, running_cost, terminal_cost, sigma,
                 gamma=0.0, ess_frac=0.1, n_iter=1, n_apply=1,
                 sample_batch_size=None, mesh=None, sigma_small=None, small_frac=0.0,
                 sigma_fn=None, elitist=True, freeze_cost_time=False, stationary=False):
        self.horizon = int(horizon)
        self.n_samples = int(n_samples)
        self.n_iter = int(n_iter)
        self.n_apply = int(n_apply)
        if not 1 <= self.n_apply <= self.horizon:
            raise ValueError("need 1 <= n_apply <= horizon")
        self.sample_batch_size = sample_batch_size
        self.mesh = mesh
        if mesh is not None and self.n_samples % mesh.size != 0:
            raise ValueError(f"n_samples={n_samples} must be divisible by #devices={mesh.size}")
        # Stored as arrays so that changing them does not trigger recompilation.
        self.sigma = jnp.asarray(sigma, dtype=jnp.result_type(float))
        # Two-scale exploration: a fraction of the samples uses a smaller std (fine
        # regulation near equilibria), the rest uses sigma (large moves). Valid because the
        # update weights depend only on rollout costs, not on the sampling density.
        self.sigma_small = jnp.asarray(sigma if sigma_small is None else sigma_small,
                                       dtype=jnp.result_type(float))
        self.n_small = 0 if sigma_small is None else int(round(small_frac * self.n_samples))
        self.gamma = jnp.asarray(gamma, dtype=jnp.result_type(float))
        self.ess_frac = jnp.asarray(ess_frac, dtype=jnp.result_type(float))
        self.running_cost = running_cost
        self.terminal_cost = terminal_cost
        # Optional state-dependent exploration: at each replan both stds are multiplied by
        # mean_i sigma_fn(x0_i) (e.g. proportional to the current field amplitude).
        self.sigma_fn = sigma_fn
        # Elitist acceptance: after each update, evaluate the averaged plan (one extra
        # rollout) and keep the cheapest of {averaged plan, best sample}. Since the nominal
        # plan is sample 0, the plan's cost from the current state never increases within a
        # replan. Without it the ESS-normalised average adds ~sigma/sqrt(ESS) of noise per
        # iteration even when the plan is already (near-)optimal.
        self.elitist = bool(elitist)
        # freeze_cost_time=True: the costs receive the plan's start index n0 for every stage,
        # so time-varying references are held constant over the horizon (no preview; the
        # controller reacts to reference changes only once they happen).
        self.freeze_cost_time = bool(freeze_cost_time)
        # stationary=True: the parameters are a time-invariant policy (e.g. constant feedback
        # gains, leading dimension 1) rather than a per-step plan: they are not shifted
        # between replans and need not have length ``horizon``.
        self.stationary = bool(stationary)

    # ---------------------------------------------------------------- rollouts
    def rollout_cost(self, sim, control, x0, params, n0):
        """Cost of the parameter trajectory ``params`` starting from state x0 at step n0."""
        def body(carry, n):
            x, c = carry
            u = _actuate(control, n, params, x)
            x = sim.step(x, n0 + n, u)
            c = c + self.running_cost(sim, x, u, n0 if self.freeze_cost_time else n0 + n + 1)
            return (x, c), None

        zero = jnp.zeros((), jnp.result_type(float))
        (xH, c), _ = jax.lax.scan(body, (x0, zero), jnp.arange(self.horizon))
        return c / self.horizon + self.terminal_cost(
            sim, xH, n0 if self.freeze_cost_time else n0 + self.horizon)

    def _costs_local(self, sim, control, x0s, samples, n0):
        """Costs of a batch of samples, averaged over the initial-condition batch x0s."""
        def one(p):
            return jax.vmap(lambda x0: self.rollout_cost(sim, control, x0, p, n0))(x0s).mean()
        if self.sample_batch_size is None:
            return jax.vmap(one)(samples)
        return jax.lax.map(one, samples, batch_size=self.sample_batch_size)

    def sample_costs(self, sim, control, x0s, samples, n0):
        if self.mesh is None:
            return self._costs_local(sim, control, x0s, samples, n0)
        # Explicit data parallelism: each device rolls out its slice of the samples.
        dyn, static = eqx.partition((self, sim, control, x0s), eqx.is_array)

        def local(dyn, samples_local, n0):
            me, sim_, control_, x0s_ = eqx.combine(dyn, static)
            return me._costs_local(sim_, control_, x0s_, samples_local, n0)

        axis = self.mesh.axis_names[0]
        f = jax.shard_map(local, mesh=self.mesh, in_specs=(P(), P(axis), P()),
                          out_specs=P(axis), check_vma=False)
        return f(dyn, samples, n0)

    # ---------------------------------------------------------------- planning
    def sample_noise(self, key, params, scale=1.0):
        """(n_samples, horizon, *param_shape): the last n_small samples use sigma_small."""
        eps = colored_noise(key, self.n_samples, params.shape[0], params.shape[1:],
                            1.0, self.gamma, params.dtype)
        scale_all = scale
        which = jnp.where(jnp.arange(self.n_samples) < self.n_samples - self.n_small, 0, 1)
        scale = jnp.stack([jnp.broadcast_to(self.sigma, params.shape[1:]),
                           jnp.broadcast_to(self.sigma_small, params.shape[1:])])[which]
        return eps * scale[:, None] * scale_all         # broadcast over time

    def mppi_iter(self, sim, control, x0s, params, key, n0, scale=1.0):
        """One MPPI update of the (feasible) parameter trajectory ``params``."""
        eps = self.sample_noise(key, params, scale)
        eps = eps.at[0].set(0.0)                       # always evaluate the nominal plan
        samples = control.project(params[None] + eps)  # feasible samples
        costs = self.sample_costs(sim, control, x0s, samples, n0)
        w, lam, ess = ess_weights(costs, self.ess_frac)
        new_params = jnp.tensordot(w, samples, axes=1)  # convex combination -> feasible
        info = dict(cost_nominal=costs[0], cost_min=jnp.min(costs), cost_mean=jnp.mean(costs),
                    cost_std=jnp.std(costs), lam=lam, ess=ess,
                    sigma_scale=jnp.asarray(scale, costs.dtype))
        if self.elitist:
            # replicated single rollout (not sharded: 1 sample is not divisible over devices)
            c_avg = self._costs_local(sim, control, x0s, new_params[None], n0)[0]
            i_best = jnp.argmin(costs)
            take_avg = c_avg <= costs[i_best]
            new_params = jnp.where(take_avg, new_params, samples[i_best])
            info["accepted_avg"] = take_avg.astype(costs.dtype)
            info["cost_accepted"] = jnp.minimum(c_avg, costs[i_best])
        return new_params, info

    def plan(self, sim, control, x0s, params, key, n0):
        """n_iter warm-started MPPI iterations. Returns params and per-iteration info."""
        scale = 1.0 if self.sigma_fn is None else jnp.mean(jax.vmap(self.sigma_fn)(x0s))

        def body(p, k):
            return self.mppi_iter(sim, control, x0s, p, k, n0, scale)
        return jax.lax.scan(body, params, jax.random.split(key, self.n_iter))

    def predicted_cost(self, sim, control, x0s, params, n0):
        return jax.vmap(lambda x0: self.rollout_cost(sim, control, x0, params, n0))(x0s).mean()

    # ---------------------------------------------------------------- receding horizon
    def mpc_chunk(self, sim, plant, control, x0s, params, key, n0, n_replans, record_fn,
                  observe=None):
        """
        ``n_replans`` receding-horizon replans starting at absolute step n0.
        Each replan: plan with ``sim`` from ``observe(x)`` (the planner's view of each plant
        state; identity by default), apply the first ``n_apply`` actuations to every
        state in ``x0s`` using ``plant``, shift the plan by n_apply (repeat last entry).
        """
        observe = identity if observe is None else observe
        def replan(carry, k):
            xs, p = carry
            n_abs = n0 + k * self.n_apply
            xo = _observe_batch(observe, xs)
            p, info = self.plan(sim, control, xo, p, jax.random.fold_in(key, k), n_abs)
            info = jax.tree.map(lambda a: a[-1], info)               # last iteration
            info["cost_pred"] = self.predicted_cost(sim, control, xo, p, n_abs)

            def apply(xs, j):
                if getattr(control, "uses_state", False):     # per-state feedback actuation
                    u = jax.vmap(lambda x: control(j, p, x))(xs)
                    xs = jax.vmap(lambda x, ui: plant.step(x, n_abs + j, ui))(xs, u)
                else:
                    u = control(j, p)
                    xs = jax.vmap(lambda x: plant.step(x, n_abs + j, u))(xs)
                return xs, (jax.vmap(record_fn)(xs), u)

            xs, (rec, us) = jax.lax.scan(apply, xs, jnp.arange(self.n_apply))
            if self.stationary:
                applied = jnp.repeat(p[:1], self.n_apply, axis=0)
            else:
                applied = p[:self.n_apply]
                p = jnp.concatenate([p[self.n_apply:], jnp.repeat(p[-1:], self.n_apply, axis=0)])
            return (xs, p), (rec, us, applied, info)

        (xs, params), (rec, us, applied, info) = jax.lax.scan(
            replan, (x0s, params), jnp.arange(n_replans))
        # merge (n_replans, n_apply, ...) -> (n_replans * n_apply, ...)
        merge = lambda a: a.reshape((-1,) + a.shape[2:])
        return xs, params, jax.tree.map(merge, rec), merge(us), merge(applied), info

    def run(self, sim, control, x0s, n_replans, *, key, plant=None, chunk=None,
            record_fn=None, callback=None, verbose=True, warmup_plans=0, observe=None):
        """
        Closed-loop receding-horizon control for ``n_replans`` replans
        (``n_replans * n_apply`` plant steps), executed in jitted chunks of ``chunk``
        replans so that progress can be logged / checkpointed between chunks.

        Returns a dict of host (numpy) arrays:
            records  : record_fn(x) after every plant step, shape (n_steps, n_ics, ...)
            actuations : applied actuations u, (n_steps, ...); for feedback controllers
                (uses_state) one per initial condition, (n_steps, n_ics, ...)
            applied_params : applied raw params, (n_steps, *param_shape). Feeding these
                to ``control`` (trajectory of length n_steps) replays exactly the
                applied actuations (projection is idempotent).
            info     : per-replan MPPI diagnostics (n_replans,)
            final_states, final_params
        ``observe(x)`` maps a plant state to the planner's state (e.g. a particle subset for
        a cheaper planning model); identity by default.
        ``warmup_plans`` extra plan() calls (n_iter iterations each) are made at the
        initial state before the first actuation is applied (cold-start refinement).
        """
        plant = sim if plant is None else plant
        record_fn = record_fn or identity
        observe = observe or identity
        chunk = n_replans if chunk is None else int(chunk)
        if not self.stationary and control._params.shape[0] != self.horizon:
            raise ValueError(f"control trajectory length {control._params.shape[0]} "
                             f"!= horizon {self.horizon}")
        me, sim, plant, control, x0s = replicate((self, sim, plant, control, x0s), self.mesh)
        params = control.project(control._params)
        step_fn = _mpc_chunk_jit
        for w in range(int(warmup_plans)):
            params, _ = _plan_jit(me, sim, control, _observe_jit(observe, x0s), params,
                                  jax.random.fold_in(key, 10_000_019 + w), jnp.asarray(0))
        out = dict(records=[], actuations=[], applied_params=[], info=[])
        xs, done, t_start = x0s, 0, time.perf_counter()
        while done < n_replans:
            n = min(chunk, n_replans - done)
            t0 = time.perf_counter()
            xs, params, rec, us, applied, info = step_fn(
                me, sim, plant, control, xs, params, jax.random.fold_in(key, done),
                jnp.asarray(done * self.n_apply), n, record_fn, observe)
            rec, us, applied, info = jax.device_get((rec, us, applied, info))
            for name, val in zip(("records", "actuations", "applied_params", "info"),
                                 (rec, us, applied, info)):
                out[name].append(val)
            done += n
            dt = time.perf_counter() - t0
            if verbose:
                print(f"[MPPI] replans {done:5d}/{n_replans}  chunk {dt:8.2f}s "
                      f"({dt / n:.3f}s/replan)  ESS {np.mean(info['ess']):7.1f}  "
                      f"cost_pred {info['cost_pred'][-1]:.4e}  "
                      f"elapsed {time.perf_counter() - t_start:8.1f}s", flush=True)
            if callback is not None:
                callback(done, out)
        cat = lambda xs: jax.tree.map(lambda *a: np.concatenate(a, axis=0), *xs)
        return dict(records=cat(out["records"]), actuations=cat(out["actuations"]),
                    applied_params=cat(out["applied_params"]), info=cat(out["info"]),
                    final_states=jax.device_get(xs), final_params=jax.device_get(params))
