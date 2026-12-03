"""Chunked evaluation of Lorenzo's polynomial fits on arrays of any shape.

    P_E(a, u_L, e)   energy-flux polynomial,           Edot = P_E / p**4
    P_L(a, u_L, e)   angular-momentum-flux polynomial, Ldot = P_L / p**2.5

The generated functions in lorenzo_scalar_flux.py keep ~2700 temporary arrays alive at once, so they are
called on chunks of at most `chunk` points. Inputs may have any (broadcastable) shape; the output has the
broadcast shape.
"""
import numpy as np

from lorenzo_scalar_flux import Edot_scalar, Ldot_scalar

# validity box of the fit
A_MAX = 0.99
U_L_MIN, U_L_MAX = 0.08, 0.97
E_MAX = 0.5


def _evaluate(func, a, u_L, e, p, chunk):
    a, u_L, e, p = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, u_L, e, p)))
    shape = a.shape
    a, u_L, e, p = (x.ravel() for x in (a, u_L, e, p))
    out = np.empty(a.size)
    for start in range(0, a.size, chunk):
        s = slice(start, start + chunk)
        out[s] = func(a[s], u_L[s], e[s], p[s])
    return out.reshape(shape)


def check_in_fit_range(a, u_L, e, tol=1e-9):
    """Raise ValueError if any point lies outside the box where the fit is valid."""
    a, u_L, e = (np.asarray(x, dtype=float) for x in (a, u_L, e))
    bad = (np.abs(a) > A_MAX + tol) | (u_L < U_L_MIN - tol) | (u_L > U_L_MAX + tol) | (e < -tol) | (e > E_MAX + tol)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} of {bad.size} points lie outside the validity box of the fit")


def P_E(a, u_L, e, chunk=4000):
    """Energy-flux polynomial P_E(a, u_L, e) = p**4 * Edot (the fit evaluated at p = 1)."""
    return _evaluate(Edot_scalar, a, u_L, e, 1.0, chunk)


def P_L(a, u_L, e, chunk=4000):
    """Angular-momentum-flux polynomial P_L(a, u_L, e) = p**2.5 * |Ldot| (the fit evaluated at p = 1)."""
    return _evaluate(Ldot_scalar, a, u_L, e, 1.0, chunk)


def Edot(a, u_L, e, p, chunk=4000):
    return _evaluate(Edot_scalar, a, u_L, e, p, chunk)


def Ldot(a, u_L, e, p, chunk=4000):
    return _evaluate(Ldot_scalar, a, u_L, e, p, chunk)
