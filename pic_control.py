"""
Electrostatic nDnV PIC simulation (CIC deposition/gather, spectral Poisson, KDK leapfrog)
exposing the MPPI simulator interface:

    state x = (pos, vel, acc, rho)
        pos, vel, acc : (N_particles, dim)
        rho           : (*N_mesh,) number density deposited from ``pos`` (used by costs)
    sim.step(x, n, u) -> x_next      u: external field on the grid, (*N_mesh, dim), or None
"""
import itertools
import math
from typing import Tuple

import jax
import jax.numpy as jnp
import equinox as eqx


class PICSimulation(eqx.Module):
    dim: int = eqx.field(static=True)
    boxsize: jax.Array
    N_particles: int = eqx.field(static=True)
    N_mesh: Tuple[int, ...] = eqx.field(static=True)
    Ng: int = eqx.field(static=True)
    dx: jax.Array
    n0: float = eqx.field(static=True)
    vb: float = eqx.field(static=True)
    vth: float = eqx.field(static=True)
    debye: float = eqx.field(static=True)
    plasma_freq: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    t0: float = eqx.field(static=True)
    t1: float = eqx.field(static=True)
    n_steps: int = eqx.field(static=True)
    m: float = eqx.field(static=True)
    q: float = eqx.field(static=True)
    eps0: float = eqx.field(static=True)
    n_sort: int = eqx.field(static=True)

    # Frequency
    kvec: Tuple[jax.Array, ...]
    k2: jax.Array
    nonzero_k: jax.Array

    # Histories (filled by with_history / run_simulation, for plotting)
    ts: jax.Array
    positions: jax.Array
    velocities: jax.Array
    accelerations: jax.Array
    E_field: jax.Array
    E_ext: jax.Array
    rho: jax.Array
    higher_moments: bool = eqx.field(static=True)
    momentum: jax.Array
    energy: jax.Array

    def __init__(self, dim, boxsize, N_particles, N_mesh, n0, vb, vth, dt, t1, m=1, q=1, Z=1,
                 eps0=1, t0=0, higher_moments=False, n_sort=None):
        self.dim = int(dim)
        self.boxsize = jnp.asarray(boxsize, dtype=jnp.result_type(float))
        self.N_particles = int(N_particles)
        self.N_mesh = tuple(int(n) for n in N_mesh)
        self.Ng = math.prod(self.N_mesh)
        self.dx = self.boxsize / jnp.array(self.N_mesh)
        self.n0 = float(n0)
        self.vb = float(vb)
        self.vth = float(vth)
        self.dt = float(dt)
        self.t0 = float(t0)
        self.t1 = float(t1)
        self.n_steps = int(math.floor((self.t1 - self.t0) / self.dt))
        self.m = float(m)
        self.q = float(q)
        self.eps0 = float(eps0)
        self.plasma_freq = math.sqrt(self.n0 * self.q ** 2 / (self.eps0 * self.m))
        self.debye = math.sqrt(self.eps0 * self.m * self.vth ** 2 / (self.q ** 2 * self.n0))
        self.n_sort = n_sort

        max_dx = max(float(b) / n for b, n in zip(boxsize, self.N_mesh))
        assert self.dt < 1 / (2 * self.plasma_freq), \
            f"Underresolving plasma frequency (safety factor 2): {self.plasma_freq=}, {self.dt=}"
        assert max_dx < self.debye / 2, \
            f"Underresolving Debye length (safety factor 2): {self.debye=}, {max_dx=}"
        assert self.N_particles / min(self.N_mesh) >= 50, \
            f"Need more particles per cell! Now {self.N_particles / min(self.N_mesh)}"

        d = len(self.N_mesh)
        k1d = [(2 * jnp.pi) * jnp.fft.fftfreq(self.N_mesh[a], d=float(boxsize[a]) / self.N_mesh[a])
               for a in range(d)]
        self.kvec = tuple(jnp.meshgrid(*k1d, indexing="ij"))
        self.k2 = sum(kc ** 2 for kc in self.kvec)
        self.nonzero_k = jnp.ones(self.N_mesh, dtype=bool).at[(0,) * d].set(False)

        self.ts = self.t0 + self.dt * jnp.arange(self.n_steps)
        self.positions = None
        self.velocities = None
        self.accelerations = None
        self.E_field = None
        self.E_ext = None
        self.rho = None
        self.higher_moments = higher_moments
        self.momentum = None
        self.energy = None

    # ------------------------------------------------------------------ initial state
    def sample_particles(self, key, *, eps_pos=1e-2, mode=1, axis=0, phase=0.0, eps_vel=0.0):
        """Two counter-streaming Maxwellian beams with a small sinusoidal perturbation."""
        key_pos, key_vel = jax.random.split(key, 2)
        shape = (self.N_particles, self.dim)
        pos = jax.random.uniform(key_pos, shape=shape, minval=jnp.zeros(self.dim), maxval=self.boxsize)
        pos = jnp.mod(pos, self.boxsize)

        vel = self.vth * jax.random.normal(key_vel, shape=shape) + self.vb
        Nh = self.N_particles // 2
        vel = vel.at[Nh:, :].set(-vel[Nh:, :])
        vel = vel - jnp.mean(vel, axis=0, keepdims=True)

        L = self.boxsize[axis]
        k = 2.0 * jnp.pi * mode / L
        amp = eps_pos * self.dx[axis]
        x_ax = pos[:, axis]
        pos = pos.at[:, axis].set(jnp.mod(x_ax + amp * jnp.sin(k * x_ax + phase), L))

        if eps_vel != 0.0:
            vel = vel.at[:, axis].add(eps_vel * self.vth * jnp.sin(k * pos[:, axis] + phase))
            vel = vel - jnp.mean(vel, axis=0, keepdims=True)

        if self.n_sort is not None:
            pos, vel, _ = self.sort_particles(pos, vel, jnp.zeros_like(vel))
        return pos, vel

    def init_state(self, pos, vel, u=None):
        """Self-consistent state (pos, vel, acc, rho) for given particles."""
        pos = jnp.mod(pos, self.boxsize)
        rho = self.cic_deposition(pos)[..., 0]
        E_grid, _ = self.poisson_solver(rho)
        acc = -self.q * self.cic_gather(pos, E_grid, E_ext=u) / self.m
        return (pos, vel, acc, rho)

    def create_y0(self, key, *, eps_pos=1e-2, mode=1, axis=0, phase=0.0, eps_vel=0.0):
        pos, vel = self.sample_particles(key, eps_pos=eps_pos, mode=mode, axis=axis,
                                         phase=phase, eps_vel=eps_vel)
        return self.init_state(pos, vel)

    # ------------------------------------------------------------------ sorting
    def sort_particles(self, pos, vel, acc):
        """Sort particles by cell index (memory locality). All per-particle arrays are
        permuted together (the original code left ``acc`` unpermuted)."""
        cell = jnp.floor(pos / self.dx).astype(jnp.int32)
        cell = jnp.mod(cell, jnp.array(self.N_mesh))
        perm = jnp.argsort(self._ravel_multi_index(cell, jnp.array(self.N_mesh)))
        return pos[perm], vel[perm], acc[perm]

    def maybe_sort(self, pos, vel, acc, n):
        return jax.lax.cond((n % self.n_sort) == 0,
                            lambda s: self.sort_particles(*s), lambda s: s, (pos, vel, acc))

    # ------------------------------------------------------------------ mesh operations
    def _ravel_multi_index(self, idxs, dims):
        """idxs: (..., d) in [0, dims); dims: (d,) ints -> linear index (...,)"""
        dims = jnp.asarray(dims, dtype=jnp.int32)
        strides = jnp.concatenate([jnp.cumprod(dims[::-1])[::-1][1:], jnp.array([1], jnp.int32)])
        return jnp.sum(idxs * strides, axis=-1)

    def cic_deposition(self, pos, vel=None, higher_moments=None):
        """Number density (and, if higher_moments, momentum and energy densities)."""
        higher_moments = self.higher_moments if higher_moments is None else higher_moments
        pos = jnp.mod(pos, self.boxsize)
        N_mesh = jnp.asarray(self.N_mesh, dtype=jnp.int32)
        x = pos / self.dx
        j0 = jnp.floor(x).astype(jnp.int32)
        frac = x - j0.astype(x.dtype)
        j0 = jnp.mod(j0, N_mesh)
        d = frac.shape[-1]
        w0 = self.n0 * (jnp.prod(self.boxsize) / self.N_particles) / jnp.prod(self.dx)

        def deposit(qty):
            moment_flat = jnp.zeros((self.Ng, qty.shape[-1]), dtype=pos.dtype)
            for bits in itertools.product([0, 1], repeat=int(d)):
                b = jnp.array(bits, dtype=jnp.int32)
                lin = self._ravel_multi_index(jnp.mod(j0 + b, N_mesh), N_mesh)
                w = jnp.prod(jnp.where(b[None, :] == 1, frac, 1.0 - frac), axis=-1)
                moment_flat = moment_flat.at[lin].add(w0 * w[:, None] * qty)
            return moment_flat.reshape((*self.N_mesh, qty.shape[-1]))

        moments = deposit(jnp.ones((pos.shape[0], 1), dtype=pos.dtype))
        if higher_moments and vel is not None:
            momentum = deposit(vel)                                         # x m later
            energy = deposit(jnp.sum(vel ** 2, axis=-1, keepdims=True))     # x m/2 later
            moments = jnp.concatenate((moments, momentum, energy), axis=-1)
        return moments

    def cic_shape_factor(self):
        S = 1.0
        for a in range(self.dim):
            S = S * (jnp.sinc(self.kvec[a] * self.dx[a] / (2 * jnp.pi)) ** 2)
        return S

    def poisson_solver(self, rho):
        rho_k = jnp.fft.fftn(-self.q * (rho - self.n0))     # neutralising ion background
        rho_k = jnp.where(self.nonzero_k, rho_k, 0.0)
        phi_k = jnp.where(self.nonzero_k, rho_k / (self.eps0 * jnp.where(self.nonzero_k, self.k2, 1.0)), 0.0)
        E = jnp.stack([jnp.fft.ifftn(-1j * kc * phi_k).real for kc in self.kvec], axis=-1)
        return E, rho_k

    def all_corner_bits(self, d: int, dtype=jnp.int32):
        c = jnp.arange(1 << d, dtype=jnp.uint32)[:, None]
        shifts = jnp.arange(d, dtype=jnp.uint32)[None, :]
        return ((c >> shifts) & jnp.uint32(1)).astype(dtype)

    def cic_gather(self, pos, E_grid, E_ext=None):
        """Field at particles, (Np, d). E_grid, E_ext: (*N_mesh, d)."""
        pos = jnp.mod(pos, self.boxsize)
        x = pos / self.dx
        j0 = jnp.floor(x).astype(jnp.int32)
        frac = x - j0.astype(x.dtype)
        N_mesh = jnp.asarray(self.N_mesh, dtype=jnp.int32)
        j0 = jnp.mod(j0, N_mesh)
        d = frac.shape[-1]
        B = self.all_corner_bits(d, dtype=jnp.int32)
        jj = jnp.mod(j0[None, :, :] + B[:, None, :], N_mesh[None, None, :])
        w = jnp.prod(jnp.where(B[:, None, :] == 1, frac[None], 1.0 - frac[None]), axis=-1)
        if E_ext is not None:
            E_grid = E_grid + E_ext
        idx = tuple(jj[..., a] for a in range(d))
        return jnp.sum(w[..., None] * E_grid[idx], axis=0)

    # ------------------------------------------------------------------ time stepping
    def step(self, state, n, u=None):
        """KDK leapfrog step with optional external grid field u (*N_mesh, dim)."""
        pos, vel, acc, _ = state
        vel = vel + acc * self.dt / 2.0
        pos = jnp.mod(pos + vel * self.dt, self.boxsize)
        rho = self.cic_deposition(pos)[..., 0]
        E_grid, _ = self.poisson_solver(rho)
        acc = -self.q * self.cic_gather(pos, E_grid, E_ext=u) / self.m
        vel = vel + acc * self.dt / 2.0
        if self.n_sort is not None:   # rho is permutation invariant
            pos, vel, acc = self.maybe_sort(pos, vel, acc, n)
        return (pos, vel, acc, rho)

    @eqx.filter_jit
    def rollout(self, state, actuations=None, n_steps=None, n0=0):
        """
        Step ``state`` forward with a given actuation array (n_steps, *N_mesh, dim) or no
        control. Returns (final_state, (pos_hist, vel_hist)) excluding the initial state.
        """
        if actuations is None:
            n_steps = self.n_steps if n_steps is None else n_steps

            def body(x, n):
                x = self.step(x, n0 + n, None)
                return x, (x[0], x[1])
            return jax.lax.scan(body, state, jnp.arange(n_steps))

        def body(x, nu):
            n, u = nu
            x = self.step(x, n0 + n, u)
            return x, (x[0], x[1])
        return jax.lax.scan(body, state, (jnp.arange(actuations.shape[0]), actuations))

    # ------------------------------------------------------------------ diagnostics
    @eqx.filter_jit
    def _moments_and_field(self, pos, vel):
        mom = self.cic_deposition(pos, vel, higher_moments=True)
        E_grid, _ = self.poisson_solver(mom[..., 0])
        return mom, E_grid

    def with_history(self, pos_hist, vel_hist, E_ext_hist=None, t0=0.0):
        """
        Return a copy of the simulation object carrying full histories (for plotting.py)
        reconstructed from recorded particle states pos_hist, vel_hist (Nt, Np, dim).
        E_ext_hist (Nt, *N_mesh, dim) is the external field that acted on each state.
        """
        mom, E = jax.lax.map(lambda pv: self._moments_and_field(*pv), (pos_hist, vel_hist),
                             batch_size=16)
        acc = None
        Nt = pos_hist.shape[0]
        return eqx.tree_at(
            lambda s: (s.ts, s.positions, s.velocities, s.accelerations, s.E_field, s.E_ext,
                       s.rho, s.momentum, s.energy),
            self,
            (t0 + self.dt * jnp.arange(Nt), pos_hist, vel_hist, acc, E, E_ext_hist,
             mom[..., 0], mom[..., 1:1 + self.dim], mom[..., 1 + self.dim]),
            is_leaf=lambda x: x is None,
        )


class ParticleSubsample(eqx.Module):
    """
    MPPI ``observe`` map for planning with fewer particles than the plant: the planner's
    state is every ``stride``-th plant particle (positions, velocities and the plant's
    accelerations, i.e. the true current force including the external field), with rho
    re-deposited by the planner model so that its density normalisation is consistent.
    With the beam-ordered initial condition (first half +vb, second half -vb), a stride
    dividing N/2 keeps both beams equally represented.
    """
    planner: PICSimulation
    stride: int = eqx.field(static=True)
    ensemble: int = eqx.field(static=True)

    def __init__(self, planner, plant_particles, ensemble=1):
        if plant_particles % planner.N_particles != 0:
            raise ValueError("planner particle count must divide the plant particle count")
        self.planner = planner
        self.stride = plant_particles // planner.N_particles
        if not 1 <= ensemble <= self.stride:
            raise ValueError("ensemble must be between 1 and the stride (disjoint subsets)")
        self.ensemble = int(ensemble)

    def _subset(self, x, offset):
        pos, vel, acc, _ = x
        s = self.stride
        pos, vel, acc = pos[offset::s], vel[offset::s], acc[offset::s]
        return (pos, vel, acc, self.planner.cic_deposition(pos)[..., 0])

    def __call__(self, x):
        """One planner state (ensemble=1) or a stack of ``ensemble`` planner states built from
        disjoint particle subsets (offsets 0..ensemble-1), i.e. independent shot-noise
        realisations; MPPI then averages each sample's cost over them."""
        if self.ensemble == 1:
            return self._subset(x, 0)
        subs = [self._subset(x, o) for o in range(self.ensemble)]
        return jax.tree.map(lambda *a: jnp.stack(a), *subs)
