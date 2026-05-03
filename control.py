import json
import itertools
import jax
import jax.numpy as jnp
import jax.nn as jnn
import equinox as eqx
import scipy
from typing import Optional, Tuple


class FourierModeActuator(eqx.Module):
    # -------------------------
    # Static hyperparameters
    # -------------------------
    dim: int = eqx.field(static=True)
    boxsize: jax.Array #= eqx.field(static=True)
    N_mesh: Tuple[int, ...] = eqx.field(static=True)

    n_modes_space: int = eqx.field(static=True)

    include_dc: bool = eqx.field(static=True)
    zero: bool = eqx.field(static=True)
    closed_loop: bool = eqx.field(static=True)
    trajectory: int = eqx.field(static=True)
    u_max: float = eqx.field(static=True)

    # -------------------------
    # Precomputed index helpers
    # -------------------------
    idx: jax.Array #= eqx.field(static=True)       # (n_out_modes, dim) int32
    idx_conj: jax.Array #= eqx.field(static=True)  # (n_out_modes, dim) int32
    has_conj_partner: jax.Array #= eqx.field(static=True)  # (n_out_modes,) bool

    # -------------------------
    # Learnable / leaf params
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
            *,
            key,
        ):
        self.dim = int(dim)
        self.N_mesh = tuple(int(x) for x in N_mesh)
        self.boxsize = boxsize
        self.include_dc = bool(include_dc)
        self.closed_loop = bool(closed_loop)
        self.zero = bool(zero)
        self.n_modes_space = int(n_modes_space)

        if self.dim != len(self.N_mesh):
            raise ValueError(f"dim={self.dim} must match len(N_mesh)={len(self.N_mesh)}")
        if self.dim != len(self.boxsize):
            raise ValueError(f"dim={self.dim} must match len(boxsize)={len(self.boxsize)}")
        
        # -------------------------
        # Precompute mode index sets
        # -------------------------
        # We control/use ONLY "non-DC low modes" as a tensor product:
        #   {1,...,n_modes}^dim  (size n_modes^dim)
        def _cart_prod_1_to_n(n):
            return list(itertools.product(range(1, n + 1), repeat=self.dim))

        mode_list = _cart_prod_1_to_n(self.n_modes_space)

        self.idx = jnp.array(mode_list, dtype=jnp.int32)  # (n_out^dim, dim)

        # Conjugate partner indices for real nD irfftn format:
        # For axes 0..dim-2 (full complex axes), partner is (-k) mod N.
        # For the last axis (rfft axis), we keep k as-is (no negative stored).
        if self.dim == 1:
            # No extra symmetry needed beyond rfft axis.
            self.idx_conj = self.idx
            self.has_conj_partner = jnp.zeros((self.idx.shape[0],), dtype=bool)
        else:
            N0 = jnp.array(self.N_mesh[:-1], dtype=jnp.int32)  # (dim-1,)
            idx = self.idx
            conj = idx.at[:, :-1].set(jnp.mod(-idx[:, :-1], N0))  # wrap negative
            # If all first dim-1 components are 0, partner is same; but our idx has 1..n, so always partner != idx.
            # Still keep a robust check:
            same = jnp.all(conj == idx, axis=1)
            self.idx_conj = conj
            self.has_conj_partner = jnp.logical_not(same)
        
        # -------------------------
        # Parameters
        # -------------------------
        self.u_max = u_max
        out_size = 2 * int(self.idx.shape[0])
        if self.include_dc:
            out_size += 1
        self.trajectory = trajectory
        if self.trajectory > 1:
            self._params = jnp.zeros((self.trajectory,out_size,self.dim), dtype=jnp.float64)
        else:
            self._params = jnp.zeros((out_size,self.dim), dtype=jnp.float64)
    
    def clamp_params(self,params):
        return self.u_max * jax.nn.tanh(params / self.u_max)

    @property
    def params(self):
        return self.clamp_params(self._params)
        
    def _scatter_modes_with_symmetry(self, idx: jax.Array, vals: jax.Array) -> jax.Array:
        """
        Scatter complex vals into spec at idx AND enforce Hermitian symmetry (for real irfftn format).
        idx: (M, dim), vals: (M,)
        """
        # Build empty spectrum in rfftn-format
        spec_shape = tuple(self.N_mesh[:-1]) + (self.N_mesh[-1] // 2 + 1,)
        spec = jnp.zeros(spec_shape, dtype=jnp.complex64)
        inds = tuple(idx[:, d] for d in range(self.dim))
        spec = spec.at[inds].set(vals)

        if self.dim > 1:
            # Add conjugate partner along full complex axes (0..dim-2).
            idx_conj = self.idx_conj  # (M, dim) aligned with out_idx
            # We only call this with out_idx, so use the precomputed conj partners.
            inds_conj = tuple(idx_conj[:, d] for d in range(self.dim))
            # Avoid overwriting if partner == original (rare here but safe).
            mask = self.has_conj_partner
            spec = spec.at[tuple(a[mask] for a in inds_conj)].set(jnp.conj(vals[mask]))

        return spec
    
    def __call__(self,n=None,params=None):
        if self.zero:
            return jnp.zeros(self.N_mesh, dtype=jnp.float32)

        if self.closed_loop:
            raise NotImplementedError("Closed loop control has not yet been implemented")
        
        modes = params
        if modes is None:
            modes = self.params
        if self.trajectory > 1:
            if n is None:
                raise ValueError("You must provide n if trajectory > 1")
            modes = modes[n.astype(int)]

        if self.include_dc:
            modes = modes[1:,:]
        
        modes = self.clamp_params(modes)

        n_modes = self.idx.shape[0]
        u_re = modes[:n_modes,:]
        u_im = modes[n_modes:,:]
        modes_complex = (u_re + 1j * u_im).astype(jnp.complex64)

        # Optional magnitude clipping (in complex plane)
        # TODO: Implement with sigmoid

        spec = jax.vmap(self._scatter_modes_with_symmetry, in_axes=(None,-1), out_axes=-1)(self.idx, modes_complex)

        if self.include_dc:
            spec = spec.at[(0,) * self.dim,:].set(jnp.array(modes[0], dtype=jnp.complex64))

        # Back to real space on the full grid
        E_ext = jnp.fft.irfftn(spec, s=self.N_mesh, axes=tuple(i for i in range(self.dim)), norm="ortho").real.astype(jnp.float64)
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
                "n_modes_space": int(self.n_modes_space),
                "include_dc": bool(self.include_dc),
                "trajectory": int(self.trajectory),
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
                include_dc=hyperparams.get("include_dc", False),
                zero=hyperparams.get("zero", False),
                closed_loop=hyperparams.get("closed_loop", True),
                n_modes_space=hyperparams.get("n_modes_space", 4),
                trajectory=hyperparams.get("trajectory",0),
                key=jax.random.PRNGKey(0),  # overwritten by deserialised leaves
            )
            return eqx.tree_deserialise_leaves(f, model)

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