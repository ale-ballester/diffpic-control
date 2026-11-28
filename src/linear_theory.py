"""
Linear kinetic theory of the symmetric two-stream instability (two drifting Maxwellians,
each of density n0/2, drifts +-vb, thermal speed vth; eps0 = m = q = 1 units):

    eps(k, w) = 1 + sum_s (w_ps^2 / (k^2 vth^2)) [1 + zeta_s Z(zeta_s)] = 0,
    zeta_s = (w - k v_s) / (sqrt(2) k vth),   w_ps^2 = n0/2,

Z is the plasma dispersion function, Z(z) = i sqrt(pi) w(z) (Faddeeva). Valid for Im w > 0.
"""
import numpy as np
from scipy.optimize import fsolve
from scipy.special import wofz


def _eps(w, k, n0, vb, vth):
    out = 1.0 + 0j
    for vs in (vb, -vb):
        z = (w - k * vs) / (np.sqrt(2) * k * vth)
        out += (0.5 * n0) / (k ** 2 * vth ** 2) * (1 + z * 1j * np.sqrt(np.pi) * wofz(z))
    return out


def growth_rate(k, n0=1.0, vb=2.4, vth=0.5):
    """Largest growth rate Im(w) > 0 at wavenumber k (0.0 if no unstable root found)."""
    best = (0.0, 0.0)
    with np.errstate(all="ignore"):
        for wr0 in (0.0, 0.5 * k * vb):
            for g0 in np.linspace(0.02, 1.5, 30):
                f = lambda x: [_eps(x[0] + 1j * x[1], k, n0, vb, vth).real,
                               _eps(x[0] + 1j * x[1], k, n0, vb, vth).imag]
                sol, _, ier, _ = fsolve(f, [wr0, g0], full_output=True)
                if ier == 1 and sol[1] > 1e-4 and abs(_eps(sol[0] + 1j * sol[1], k, n0, vb, vth)) < 1e-8:
                    if sol[1] > best[1]:
                        best = (sol[0], sol[1])
    return best[1], best[0]


def unstable_modes(boxsize, n0=1.0, vb=2.4, vth=0.5, m_max=10):
    """[(m, k, gamma, omega_r)] for all linearly unstable integer modes m <= m_max."""
    out = []
    for m in range(1, m_max + 1):
        k = 2 * np.pi * m / boxsize
        g, wr = growth_rate(k, n0, vb, vth)
        if g > 0:
            out.append((m, k, g, wr))
    return out


if __name__ == "__main__":
    for m, k, g, wr in unstable_modes(31.4159265359):
        print(f"m={m}  k={k:.3f}  gamma={g:.4f}  omega_r={wr:.3f}")
