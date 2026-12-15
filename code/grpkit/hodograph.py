"""Truncated power series for the specialised shallow-water solver (grpm_swe.py): products, inverses, square roots and compositions
of series, and the Riemann invariants of data given as series."""
import numpy as np
from . import swe

G = swe.G


# ------------------------------------------------------------------------------- univariate series
def smul(a, b, K):
    return np.convolve(a, b)[:K + 1]


def sinv(a, K):
    b = np.zeros(K + 1); b[0] = 1 / a[0]
    for k in range(1, K + 1):
        b[k] = -np.dot(a[1:k + 1], b[k - 1::-1][:k]) / a[0]
    return b


def ssqrt(a, K):
    s = np.zeros(K + 1); s[0] = np.sqrt(a[0])
    for k in range(1, K + 1):
        s[k] = (a[k] - np.dot(s[1:k], s[k - 1:0:-1])) / (2 * s[0])
    return s


def scompose(f, g, K):
    """f(g(t)) with g[0] = 0."""
    r = np.zeros(K + 1)
    for k in range(min(len(f), K + 1) - 1, -1, -1):
        r = smul(r, g, K); r[0] += f[k]
    return r


def pad(a, K):
    out = np.zeros(K + 1); out[:min(len(a), K + 1)] = a[:K + 1]
    return out


def invariants_series(U, dU, d2U, K, higher=()):
    """R+(a), R-(a) as power series for data U + dU a + d2U a^2/2 + sum_{j>=3} U^(j) a^j/j! (conserved variables);
    higher = (third derivative, fourth derivative, ...)."""
    derivs = [U, dU, d2U] + [np.asarray(v, float) for v in higher]
    fact = np.cumprod([1.0] + list(range(1, len(derivs))))
    h = pad([derivs[j][0] / fact[j] for j in range(len(derivs))], K)
    q = pad([derivs[j][1] / fact[j] for j in range(len(derivs))], K)
    u = smul(q, sinv(h, K), K)
    c = ssqrt(G * h, K)
    return u + 2 * c, u - 2 * c


# ------------------------------------------------------------------------------- bivariate series
# homogeneous part of degree n: vector v[i] = coefficient of a^i * b^(n-i)
