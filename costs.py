"""
Cost functions for MPPI on the PIC simulation (interface: see mppi_optimizer.py).

ModeEnergyCost penalises the electrostatic energy contained in a chosen set of Fourier
modes of the self-consistent field,

    W_M = (eps0/2) * Vol * sum_{k in M, +-} |E_k|^2 ,   E_k = q rho_k / (eps0 |k|)

(rho_k = fftn(rho)/Ng, so rho(x) = sum_k rho_k e^{ikx}; Parseval gives
 (eps0/2) int |E|^2 dx = (eps0/2) Vol sum_k |E_k|^2), plus an optional penalty on the
energy of the external field, (eps0/2) int |E_ext|^2 dx, in the same units:

    running  = W_M(x_{n+1}) + control_weight * W_ext(u_n)
    terminal = terminal_weight * W_M(x_H)

MPPI then minimises  mean_n running + terminal  over the horizon.
"""
import itertools
from typing import Sequence

import jax
import jax.numpy as jnp
import equinox as eqx


def _mode_mask(N_mesh, modes):
    """Boolean mask on the full fftn grid selecting +-m for each integer mode tuple m."""
    mask = jnp.zeros(N_mesh, dtype=bool)
    for m in modes:
        m = (m,) if isinstance(m, int) else tuple(m)
        if len(m) != len(N_mesh):
            raise ValueError(f"mode {m} has wrong dimension for mesh {N_mesh}")
        for sgn in (1, -1):
            mask = mask.at[tuple((sgn * mi) % n for mi, n in zip(m, N_mesh))].set(True)
    return mask


class ModeEnergyCost(eqx.Module):
    weight: jax.Array                       # q^2/eps0 / k^2 on selected modes, 0 elsewhere
    vol: float = eqx.field(static=True)
    cell_vol: float = eqx.field(static=True)
    eps0: float = eqx.field(static=True)
    n0: float = eqx.field(static=True)
    control_weight: float = eqx.field(static=True)
    terminal_weight: float = eqx.field(static=True)

    def __init__(self, sim, modes: Sequence, control_weight=0.0, terminal_weight=1.0):
        mask = _mode_mask(sim.N_mesh, modes)
        inv_k2 = jnp.where(sim.nonzero_k, 1.0 / jnp.where(sim.nonzero_k, sim.k2, 1.0), 0.0)
        self.weight = jnp.where(mask & sim.nonzero_k, inv_k2, 0.0) * sim.q ** 2 / sim.eps0
        self.vol = float(jnp.prod(sim.boxsize))
        self.cell_vol = float(jnp.prod(sim.dx))
        self.eps0 = float(sim.eps0)
        self.n0 = float(sim.n0)
        self.control_weight = float(control_weight)
        self.terminal_weight = float(terminal_weight)

    def mode_energy(self, rho):
        rho_k = jnp.fft.fftn(rho - self.n0) / rho.size
        return 0.5 * self.vol * jnp.sum(self.weight * jnp.abs(rho_k) ** 2)

    def control_energy(self, u):
        return 0.5 * self.eps0 * self.cell_vol * jnp.sum(u ** 2)

    def running(self, sim, x, u, n):
        c = self.mode_energy(x[3])
        if self.control_weight != 0.0 and u is not None:
            c = c + self.control_weight * self.control_energy(u)
        return c

    def terminal(self, sim, x, n):
        return self.terminal_weight * self.mode_energy(x[3])


class FieldAmplitudeSigma(eqx.Module):
    """
    State-dependent exploration for MPPI (``sigma_fn``): returns
        clip(kappa * A, sigma_min, sigma_max),   A = sqrt(4 W_M / L_vol)
    i.e. proportional to the real-space amplitude of the field in the cost modes (for a
    single mode a cos(kx), W = a^2 Vol / 4). Use with MPPI(sigma=1.0, ...) so that the
    exploration std in actuator amplitude units equals this value. Rationale: cancelling
    a mode needs a control field of the order of that mode's own field.
    """
    cost: ModeEnergyCost
    kappa: float = eqx.field(static=True)
    sigma_min: float = eqx.field(static=True)
    sigma_max: float = eqx.field(static=True)

    def __call__(self, x):
        A = jnp.sqrt(4.0 * self.cost.mode_energy(x[3]) / self.cost.vol)
        return jnp.clip(self.kappa * A, self.sigma_min, self.sigma_max)
