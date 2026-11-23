import json
import itertools
import math
import jax
import jax.numpy as jnp
import jax.nn as jnn
import equinox as eqx
from typing import ClassVar, Optional, Tuple


class TrajectoryControl(eqx.Module):
    """
    Open-loop actuation trajectory u_n = params[n], box-constrained to [-u_max, u_max].
    Satisfies the MPPI controller interface (see mppi_optimizer.py).
    """
    u_max: Optional[float] = eqx.field(static=True)
    _params: jax.Array

    def __init__(self, trajectory, shape=(1,), u_max=None, *, init=None):
        self.u_max = None if u_max is None else float(u_max)
        self._params = jnp.zeros((int(trajectory),) + tuple(shape)) if init is None else jnp.asarray(init)

    @property
    def params(self):
        return self._params

    def project(self, params):
        # Idempotent: project(project(p)) == project(p)
        if self.u_max is None:
            return params
        return jnp.clip(params, -self.u_max, self.u_max)

    def __call__(self, n, params=None):
        params = self._params if params is None else params
        return self.project(params[n])


class FourierModeActuator(eqx.Module):
    """
    External field built from the low Fourier modes {1..n_modes_space}^dim (rfftn layout,
    Hermitian symmetry enforced), one independent spectrum per field component.

    Raw parameters (per time step): (out_size, dim) with out_size = 2*n_modes [+1 if DC]
    ordered as [DC?, Re(modes), Im(modes)].
    norm="ortho":     field = irfftn(spec, norm="ortho"); a coefficient c gives a real-space
                      amplitude 2|c|/sqrt(prod(N_mesh)) (mesh dependent; original behaviour).
    norm="amplitude": coefficients are physical field amplitudes: (a, b) for mode k gives
                      a cos(k.x) - b sin(k.x); a DC coefficient d gives the constant d.
    Each coefficient is box-constrained to
    [-u_max, u_max] by ``project`` (idempotent), which MPPI applies to its samples;
    ``__call__`` applies it again, which is a no-op on feasible parameters.
    """
    # -------------------------
    # Static hyperparameters
    # -------------------------
    dim: int = eqx.field(static=True)
    boxsize: jax.Array
    N_mesh: Tuple[int, ...] = eqx.field(static=True)

    n_modes_space: int = eqx.field(static=True)

    include_dc: bool = eqx.field(static=True)
    zero: bool = eqx.field(static=True)
    closed_loop: bool = eqx.field(static=True)
    trajectory: int = eqx.field(static=True)
    u_max: float = eqx.field(static=True)
    norm: str = eqx.field(static=True)

    # -------------------------
    # Precomputed index helpers
    # -------------------------
    idx: jax.Array               # (n_out_modes, dim) int32
    idx_conj: jax.Array          # (n_out_modes, dim) int32
    has_conj_partner: jax.Array  # (n_out_modes,) bool

    # -------------------------
    # Raw parameters
    # -------------------------
    _params: jax.Array

    def __init__(
            self,
            dim,
            N_mesh,
            boxsize,
            include_dc=False,
            zero=False,
            closed_loop=False,
            n_modes_space=4,
            trajectory=0,
            u_max=0.5,
            norm="ortho",
            *,
            key=None,
        ):
        if norm not in ("ortho", "amplitude"):
            raise ValueError(f"unknown norm {norm}")
        self.norm = norm
        self.dim = int(dim)
        self.N_mesh = tuple(int(x) for x in N_mesh)
        self.boxsize = jnp.asarray(boxsize)
        self.include_dc = bool(include_dc)
        self.closed_loop = bool(closed_loop)
        self.zero = bool(zero)
        self.n_modes_space = int(n_modes_space)

        if self.dim != len(self.N_mesh):
            raise ValueError(f"dim={self.dim} must match len(N_mesh)={len(self.N_mesh)}")
        if self.dim != self.boxsize.size:
            raise ValueError(f"dim={self.dim} must match len(boxsize)={self.boxsize.size}")

        # Controlled modes: tensor product {1,...,n_modes}^dim (non-DC low modes)
        mode_list = list(itertools.product(range(1, self.n_modes_space + 1), repeat=self.dim))
        self.idx = jnp.array(mode_list, dtype=jnp.int32)

        # Conjugate partners for the full complex axes 0..dim-2 of the rfftn layout.
        if self.dim == 1:
            self.idx_conj = self.idx
            self.has_conj_partner = jnp.zeros((self.idx.shape[0],), dtype=bool)
        else:
            N0 = jnp.array(self.N_mesh[:-1], dtype=jnp.int32)
            conj = self.idx.at[:, :-1].set(jnp.mod(-self.idx[:, :-1], N0))
            self.idx_conj = conj
            self.has_conj_partner = jnp.logical_not(jnp.all(conj == self.idx, axis=1))

        self.u_max = float(u_max)
        out_size = 2 * int(self.idx.shape[0]) + (1 if self.include_dc else 0)
        self.trajectory = int(trajectory)
        if self.trajectory > 1:
            self._params = jnp.zeros((self.trajectory, out_size, self.dim))
        else:
            self._params = jnp.zeros((out_size, self.dim))

    @property
    def params(self):
        """Raw parameters (already feasible if produced by MPPI)."""
        return self._params

    def project(self, params):
        """Idempotent box projection of the coefficients onto [-u_max, u_max]."""
        return jnp.clip(params, -self.u_max, self.u_max)

    def _scatter_modes_with_symmetry(self, idx: jax.Array, vals: jax.Array) -> jax.Array:
        """Scatter complex vals (M,) at idx (M, dim) into an rfftn-layout spectrum."""
        spec_shape = tuple(self.N_mesh[:-1]) + (self.N_mesh[-1] // 2 + 1,)
        spec = jnp.zeros(spec_shape, dtype=vals.dtype)
        inds = tuple(idx[:, d] for d in range(self.dim))
        spec = spec.at[inds].set(vals)
        if self.dim > 1:
            inds_conj = tuple(self.idx_conj[:, d] for d in range(self.dim))
            mask = self.has_conj_partner
            spec = spec.at[tuple(a[mask] for a in inds_conj)].set(jnp.conj(vals[mask]))
        return spec

    def __call__(self, n=None, params=None):
        """Real-space field of shape (*N_mesh, dim) for local step n."""
        if self.zero:
            return jnp.zeros(self.N_mesh + (self.dim,))
        if self.closed_loop:
            raise NotImplementedError("Closed loop control has not yet been implemented")

        modes = self._params if params is None else params
        if self.trajectory > 1:
            if n is None:
                raise ValueError("You must provide n if trajectory > 1")
            modes = modes[jnp.asarray(n).astype(int)]
        modes = self.project(modes)          # no-op for feasible params

        if self.include_dc:
            dc, modes = modes[0], modes[1:]  # (dim,), (2*n_modes, dim)

        n_modes = self.idx.shape[0]
        modes_complex = jax.lax.complex(modes[:n_modes], modes[n_modes:])  # (n_modes, dim)
        spec = jax.vmap(self._scatter_modes_with_symmetry, in_axes=(None, -1), out_axes=-1)(
            self.idx, modes_complex)
        axes = tuple(range(self.dim))
        if self.norm == "ortho":
            if self.include_dc:
                spec = spec.at[(0,) * self.dim].set(dc.astype(spec.dtype))
            return jnp.fft.irfftn(spec, s=self.N_mesh, axes=axes, norm="ortho")
        Ng = math.prod(self.N_mesh)          # backward irfft: X_k -> (2/Ng) Re(X_k e^{ikx})
        spec = spec * (Ng / 2.0)
        if self.include_dc:
            spec = spec.at[(0,) * self.dim].set((dc * Ng).astype(spec.dtype))
        return jnp.fft.irfftn(spec, s=self.N_mesh, axes=axes, norm="backward")

    # -----------------------
    # Save / Load
    # -----------------------
    def save_model(self, filename: str):
        with open(filename, "wb") as f:
            hyperparams = {
                "zero": bool(self.zero),
                "closed_loop": bool(self.closed_loop),
                "dim": int(self.dim),
                "N_mesh": list(map(int, self.N_mesh)),
                "boxsize": list(map(float, jnp.atleast_1d(self.boxsize).tolist())),
                "n_modes_space": int(self.n_modes_space),
                "include_dc": bool(self.include_dc),
                "trajectory": int(self.trajectory),
                "u_max": float(self.u_max),
                "norm": self.norm,
            }
            f.write((json.dumps(hyperparams) + "\n").encode())
            eqx.tree_serialise_leaves(f, self)

    @classmethod
    def load_model(cls, filename: str):
        with open(filename, "rb") as f:
            hyperparams = json.loads(f.readline().decode())
            model = cls(
                dim=int(hyperparams["dim"]),
                N_mesh=tuple(hyperparams["N_mesh"]),
                boxsize=jnp.array(hyperparams["boxsize"]),
                include_dc=hyperparams.get("include_dc", False),
                zero=hyperparams.get("zero", False),
                closed_loop=hyperparams.get("closed_loop", False),
                n_modes_space=hyperparams.get("n_modes_space", 4),
                trajectory=hyperparams.get("trajectory", 0),
                u_max=hyperparams.get("u_max", 0.5),
                norm=hyperparams.get("norm", "ortho"),
            )
            return eqx.tree_deserialise_leaves(f, model)

class FeedbackModeActuator(eqx.Module):
    """
    Mode-wise linear feedback on the self-consistent field (1D), for MPPI over gains:

        a_m(x)  = complex real-space amplitude of the self-field in mode m (from rho in x):
                  E_self(x) = sum_m Re(a_m e^{i k_m x}) + other modes
        c_m     = clip(-G_m(t) * a_m,  +-u_max) (Re and Im separately; same bound as
                  FourierModeActuator(norm="amplitude"))
        E_ext   = sum_{m=1..M} Re(c_m e^{i k_m x})

    G_m(t) is complex (gain magnitude and phase shift). Parameters per horizon step:
    (2M, 1) = [Re G_1..G_M, Im G_1..G_M], box-constrained to [-g_max, g_max] by ``project``.
    G = 1 cancels the self-field in the actuated modes (the proportional baseline).
    trajectory=1 gives constant gains (use with MPPI(stationary=True)).
    Uses the PIC state convention x = (pos, vel, acc, rho).
    """
    uses_state: ClassVar[bool] = True
    N: int = eqx.field(static=True)
    n_modes: int = eqx.field(static=True)
    u_max: float = eqx.field(static=True)
    g_max: float = eqx.field(static=True)
    n0: float = eqx.field(static=True)
    q_over_eps0: float = eqx.field(static=True)
    k: jax.Array                  # (M,) wavenumbers of modes 1..M
    _params: jax.Array            # (trajectory, 2M, 1)

    def __init__(self, sim, n_modes=4, trajectory=1, u_max=0.5, g_max=3.0, g_init=1.0):
        if sim.dim != 1:
            raise NotImplementedError("FeedbackModeActuator is implemented for 1D")
        self.N = int(sim.N_mesh[0])
        self.n_modes = int(n_modes)
        self.u_max, self.g_max = float(u_max), float(g_max)
        self.n0, self.q_over_eps0 = float(sim.n0), float(sim.q / sim.eps0)
        L = float(sim.boxsize[0])
        self.k = 2 * jnp.pi * jnp.arange(1, self.n_modes + 1) / L
        init = jnp.zeros((2 * self.n_modes, 1)).at[:self.n_modes, 0].set(g_init)
        self._params = jnp.tile(init[None], (int(trajectory), 1, 1))

    @property
    def params(self):
        return self._params

    def project(self, params):
        return jnp.clip(params, -self.g_max, self.g_max)

    def measure(self, rho):
        """Complex amplitudes a_m of the self-field, m = 1..M. With the solver's convention
        rho_charge = -q (rho - n0), phi_k = rho_charge_k / (eps0 k^2), E_k = -i k phi_k."""
        rk = jnp.fft.rfft(rho - self.n0)[1:self.n_modes + 1]
        Ek = 1j * self.q_over_eps0 * rk / self.k
        return 2.0 * Ek / self.N

    def __call__(self, n, params=None, x=None):
        if x is None:
            raise ValueError("FeedbackModeActuator needs the state x")
        params = self._params if params is None else params
        idx = 0 if params.shape[0] == 1 else jnp.asarray(n).astype(int)   # trajectory=1: constant gains
        G = self.project(params[idx])[:, 0]
        G = jax.lax.complex(G[:self.n_modes], G[self.n_modes:])
        c = -G * self.measure(x[3])
        c = jax.lax.complex(jnp.clip(c.real, -self.u_max, self.u_max),
                            jnp.clip(c.imag, -self.u_max, self.u_max))
        spec = jnp.zeros(self.N // 2 + 1, dtype=c.dtype).at[1:self.n_modes + 1].set(c * self.N / 2.0)
        return jnp.fft.irfft(spec, n=self.N)[:, None]


"""
class ModeFeedbackActuator(eqx.Module):
    # -------------------------
    # Static hyperparameters
    # -------------------------
    dim: int = eqx.field(static=True)
    boxsize: jax.Array = eqx.field(static=True)
    N_mesh: Tuple[int, ...] = eqx.field(static=True)

    n_modes_space_in: int = eqx.field(static=True)
    n_modes_space_out: int = eqx.field(static=True)
    init_scale: float = eqx.field(static=True)

    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    use_linear: bool = eqx.field(static=True)
    include_dc: bool = eqx.field(static=True)
    u_max: float | None = eqx.field(static=True)

    zero: bool = eqx.field(static=True)
    closed_loop: bool = eqx.field(static=True)

    # -------------------------
    # Precomputed index helpers
    # -------------------------
    in_idx: jax.Array = eqx.field(static=True)        # (n_in_modes, dim) int32
    out_idx: jax.Array = eqx.field(static=True)       # (n_out_modes, dim) int32
    out_idx_conj: jax.Array = eqx.field(static=True)  # (n_out_modes, dim) int32
    out_has_conj_partner: jax.Array = eqx.field(static=True)  # (n_out_modes,) bool

    # -------------------------
    # Learnable / leaf params
    # -------------------------
    mlp: eqx.Module | None
    K0: jax.Array | None           # (n_out_modes, n_in_modes) complex64 if linear
    dc_value: jax.Array | None     # (1,) float if include_dc else None

    def __init__(
        self,
        dim,
        N_mesh,
        boxsize,
        use_linear=False,
        width=64,
        depth=2,
        include_dc=False,
        u_max=None,
        zero=False,
        closed_loop=True,
        n_modes_space_in=4,
        n_modes_space_out=4,
        init_scale=1.0,
        *,
        key,
    ):
        self.dim = int(dim)
        self.N_mesh = tuple(int(x) for x in N_mesh)
        self.boxsize = boxsize
        self.include_dc = bool(include_dc)
        self.u_max = u_max
        self.zero = bool(zero)
        self.closed_loop = bool(closed_loop)
        self.n_modes_space_in = int(n_modes_space_in)
        self.n_modes_space_out = int(n_modes_space_out)
        self.init_scale = float(init_scale)
        self.use_linear = bool(use_linear)
        self.width = int(width)
        self.depth = int(depth)

        if self.dim != len(self.N_mesh):
            raise ValueError(f"dim={self.dim} must match len(N_mesh)={len(self.N_mesh)}")

        # -------------------------
        # Precompute mode index sets
        # -------------------------
        # We control/use ONLY "non-DC low modes" as a tensor product:
        #   {1,...,n_modes}^dim  (size n_modes^dim)
        def _cart_prod_1_to_n(n):
            return list(itertools.product(range(1, n + 1), repeat=self.dim))

        in_list = _cart_prod_1_to_n(self.n_modes_space_in)
        out_list = _cart_prod_1_to_n(self.n_modes_space_out)

        self.in_idx = jnp.array(in_list, dtype=jnp.int32)    # (n_in^dim, dim)
        self.out_idx = jnp.array(out_list, dtype=jnp.int32)  # (n_out^dim, dim)

        # Conjugate partner indices for real nD irfftn format:
        # For axes 0..dim-2 (full complex axes), partner is (-k) mod N.
        # For the last axis (rfft axis), we keep k as-is (no negative stored).
        if self.dim == 1:
            # No extra symmetry needed beyond rfft axis.
            self.out_idx_conj = self.out_idx
            self.out_has_conj_partner = jnp.zeros((self.out_idx.shape[0],), dtype=bool)
        else:
            N0 = jnp.array(self.N_mesh[:-1], dtype=jnp.int32)  # (dim-1,)
            idx = self.out_idx
            conj = idx.at[:, :-1].set(jnp.mod(-idx[:, :-1], N0))  # wrap negative
            # If all first dim-1 components are 0, partner is same; but our idx has 1..n, so always partner != idx.
            # Still keep a robust check:
            same = jnp.all(conj == idx, axis=1)
            self.out_idx_conj = conj
            self.out_has_conj_partner = jnp.logical_not(same)

        # -------------------------
        # Parameters
        # -------------------------
        n_in_modes = int(self.in_idx.shape[0])    # n_modes_space_in**dim
        n_out_modes = int(self.out_idx.shape[0])  # n_modes_space_out**dim

        if self.use_linear:
            k1, k2, k3 = jax.random.split(key, num=3)
            shape = (n_out_modes, n_in_modes)
            self.K0 = self.init_scale * (
                jax.random.normal(k1, shape, dtype=jnp.float64)
                + 1j * jax.random.normal(k2, shape, dtype=jnp.float64)
            )
            self.K0 = self.K0.astype(jnp.complex64)
            if self.include_dc:
                self.dc_value = self.init_scale * jax.random.normal(k3, (1,), dtype=jnp.float64)
            else:
                self.dc_value = None
            self.mlp = None
        else:
            self.K0 = None
            self.dc_value = None

            in_size = 2 * n_in_modes
            out_size = 2 * n_out_modes
            if self.include_dc:
                in_size += 1
                out_size += 1

            self.mlp = eqx.nn.MLP(
                in_size=in_size,
                out_size=out_size,
                width_size=width,
                depth=depth,
                activation=jnn.tanh,
                key=key,
            )

    def _gather_modes(self, state: jax.Array, idx: jax.Array) -> jax.Array:
        # For feeding back state
        # Build tuple of index arrays for advanced indexing
        inds = tuple(idx[:, d] for d in range(self.dim))
        return state[inds]

    def _scatter_modes_with_symmetry(self, spec: jax.Array, idx: jax.Array, vals: jax.Array) -> jax.Array:
        inds = tuple(idx[:, d] for d in range(self.dim))
        spec = spec.at[inds].set(vals)

        if self.dim > 1:
            # Add conjugate partner along full complex axes (0..dim-2).
            idx_conj = self.out_idx_conj  # (M, dim) aligned with out_idx
            # We only call this with out_idx, so use the precomputed conj partners.
            inds_conj = tuple(idx_conj[:, d] for d in range(self.dim))
            # Avoid overwriting if partner == original (rare here but safe).
            mask = self.out_has_conj_partner
            spec = spec.at[tuple(a[mask] for a in inds_conj)].set(jnp.conj(vals[mask]))

        return spec

    def __call__(self, *, state=None):
        if self.zero:
            return jnp.zeros(self.N_mesh, dtype=jnp.float32)

        if self.closed_loop and state is None:
            raise ValueError("state must be provided for closed-loop control.")

        # Build empty spectrum in rfftn-format
        spec_shape = tuple(self.N_mesh[:-1]) + (self.N_mesh[-1] // 2 + 1,)
        spec = jnp.zeros(spec_shape, dtype=jnp.complex64)

        # Optional DC
        if self.include_dc:
            if self.use_linear:
                spec = spec.at[(0,) * self.dim].set(jnp.array(self.dc_value[0], dtype=jnp.complex64))
            # for MLP, we set DC after we compute u_m

        if self.use_linear:
            if self.K0 is None:
                raise ValueError("use_linear=True but K0 is None.")

            # Gather measurement modes (non-DC low modes)
            meas = self._gather_modes(state, self.in_idx)  # (n_in_modes,)

            # Feedback in Fourier domain: u = -K * meas
            u_m = (-self.K0) @ meas  # (n_out_modes,)

            # Optional magnitude clipping (in complex plane)
            if self.u_max is not None:
                mag = jnp.abs(u_m)
                u_m = jnp.where(mag > self.u_max, u_m * (self.u_max / (mag + 1e-12)), u_m)

            # Scatter output modes + enforce Hermitian symmetry
            spec = self._scatter_modes_with_symmetry(spec, self.out_idx, u_m.astype(jnp.complex64))

        else:
            if self.mlp is None:
                raise ValueError("use_linear=False but mlp is None.")

            # Gather measurement modes
            s = self._gather_modes(state, self.in_idx)  # (n_in_modes,)

            x = jnp.concatenate([jnp.real(s), jnp.imag(s)], axis=0)  # (2*n_in_modes,)
            if self.include_dc:
                dc = jnp.real(state[(0,) * self.dim])
                x = jnp.concatenate([jnp.array([dc], dtype=x.dtype), x], axis=0)  # (+1)

            u = self.mlp(x)  # (2*n_out_modes [+1]) real

            if self.include_dc:
                spec = spec.at[(0,) * self.dim].set(jnp.array(u[0], dtype=jnp.complex64))
                u = u[1:]

            n_out_modes = self.out_idx.shape[0]
            u_re = u[:n_out_modes]
            u_im = u[n_out_modes:]
            modes = (u_re + 1j * u_im).astype(jnp.complex64)

            # Optional magnitude clipping (in complex plane)
            if self.u_max is not None:
                mag = jnp.abs(modes)
                modes = jnp.where(mag > self.u_max, modes * (self.u_max / (mag + 1e-12)), modes)

            spec = self._scatter_modes_with_symmetry(spec, self.out_idx, modes)

        # Back to real space on the full grid
        E_ext = jnp.fft.irfftn(spec, s=self.N_mesh).real.astype(jnp.float32)
        return E_ext

    # -----------------------
    # Save / Load
    # -----------------------
    def save_model(self, filename: str):
        with open(filename, "wb") as f:
            hyperparams = {
                "zero": bool(self.zero),
                "closed_loop": bool(self.closed_loop),
                "dim": int(self.dim),
                "N_mesh": list(map(int, self.N_mesh)),
                # boxsize might be float or array/tuple; store a JSON-friendly representation
                "boxsize": (
                    float(self.boxsize)
                    if jnp.ndim(self.boxsize) == 0
                    else list(map(float, jnp.asarray(self.boxsize).tolist()))
                ),
                "width": int(self.width),
                "depth": int(self.depth),
                "n_modes_space_in": int(self.n_modes_space_in),
                "n_modes_space_out": int(self.n_modes_space_out),
                "init_scale": float(self.init_scale),
                "include_dc": bool(self.include_dc),
                "use_linear": bool(self.use_linear),
                "u_max": float(self.u_max) if self.u_max is not None else None,
            }
            f.write((json.dumps(hyperparams) + "\n").encode())
            eqx.tree_serialise_leaves(f, self)

    @classmethod
    def load_model(cls, filename: str):
        with open(filename, "rb") as f:
            hyperparams = json.loads(f.readline().decode())

            N_mesh = tuple(hyperparams["N_mesh"])
            dim = int(hyperparams.get("dim", len(N_mesh)))

            boxsize = hyperparams.get("boxsize", 1.0)
            # If stored as list, keep it as an array; else float.
            if isinstance(boxsize, list):
                boxsize = jnp.array(boxsize, dtype=jnp.float32)
            else:
                boxsize = float(boxsize)

            model = cls(
                dim=dim,
                N_mesh=N_mesh,
                boxsize=boxsize,
                use_linear=hyperparams.get("use_linear", False),
                width=hyperparams.get("width", 64),
                depth=hyperparams.get("depth", 2),
                include_dc=hyperparams.get("include_dc", False),
                u_max=hyperparams.get("u_max", None),
                zero=hyperparams.get("zero", False),
                closed_loop=hyperparams.get("closed_loop", True),
                n_modes_space_in=hyperparams.get("n_modes_space_in", 4),
                n_modes_space_out=hyperparams.get("n_modes_space_out", 4),
                init_scale=hyperparams.get("init_scale", 1.0),
                key=jax.random.PRNGKey(0),  # overwritten by deserialised leaves
            )
            return eqx.tree_deserialise_leaves(f, model)
"""