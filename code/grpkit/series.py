"""Truncated power series and Chebyshev helpers used by implementation A (grpm_general.py) and by the specialised solvers
(grpm_euler.py, grpm_swe.py). Nothing here depends on the system of equations.

    bmul, TRI, dx, dt   bivariate series c[p, q] (coefficient of x^p t^q, total degree <= K): product, mask, derivatives
    compose             the univariate series of c(X(t), t) along a curve X(t) that starts at x = 0
    _scompose           composition f(g(t)) of univariate series
    cheb                Chebyshev points and differentiation matrix (Trefethen, Spectral Methods in MATLAB)
    _taylor_at          Taylor coefficients at a point of a function given by its values at the Chebyshev points of a fan
"""
import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial import chebyshev as Ch

jax.config.update("jax_enable_x64", True)


def bmul(a, b, K, xp=np):
    """Product of bivariate arrays c[p, q] (x^p t^q), truncated to total degree K."""
    rows = []
    for p in range(K + 1):
        acc = xp.zeros(K + 1)
        for i in range(p + 1):
            acc = acc + xp.convolve(a[i], b[p - i])[:K + 1]
        rows.append(acc)
    out = xp.stack(rows)
    return out * TRI(K)


_TRI = {}


def TRI(K):
    if K not in _TRI:
        _TRI[K] = (np.add.outer(np.arange(K + 1), np.arange(K + 1)) <= K).astype(float)
    return _TRI[K]


def dx(c, xp=np):
    K = c.shape[0] - 1
    return xp.concatenate([c[1:] * xp.arange(1, K + 1)[:, None], xp.zeros((1, K + 1))], axis=0)


def dt(c, xp=np):
    K = c.shape[0] - 1
    return xp.concatenate([c[:, 1:] * xp.arange(1, K + 1)[None, :], xp.zeros((K + 1, 1))], axis=1)


def compose(c, X, K, xp=np):
    """Univariate series of c(X(t), t) for a curve X(t) with X[0] = 0."""
    out = xp.zeros(K + 1)
    Xp = xp.zeros(K + 1).at[0].set(1.0) if xp is jnp else np.eye(1, K + 1)[0]
    for p in range(K + 1):
        out = out + xp.convolve(c[p], Xp)[:K + 1]
        Xp = xp.convolve(Xp, X)[:K + 1]
    return out


def _scompose(f, g, K):
    r = np.zeros(K + 1)
    for k in range(min(len(f), K + 1) - 1, -1, -1):
        r = np.convolve(r, g)[:K + 1]; r[0] += f[k]
    return r


def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


def _taylor_at(vals, fan, a0, K):
    xn = np.cos(np.pi * np.arange(fan["N"] + 1) / fan["N"])
    f = Ch.Chebyshev(Ch.chebfit(xn, vals, fan["N"]), domain=[fan["aH"], fan["aT"]])
    out, fac = [], 1.0
    for m in range(K + 1):
        out.append(f(a0) / fac)
        f = f.deriv(); fac *= (m + 1)
    return np.array(out)
