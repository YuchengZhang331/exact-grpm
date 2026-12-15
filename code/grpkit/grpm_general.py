"""Exact GRP_m building blocks for a GENERAL strictly hyperbolic system V_t + A(V) V_x = 0.

The system is given by the functions of rp_general.System: the n x n matrix A(V) (nested lists, polynomial or rational in V), the
conserved variables U(V) and the fluxes F(V), written with the product `mul`, the reciprocal `inv` and the unit `one`, so that the
same code works on numbers, univariate and bivariate series.

Fan of family k in ray coordinates  x = X(alpha, t) = alpha t + sum_{j>=2} xi_j(alpha) t^j,  V = sum_j V_j(alpha) t^j.
No eigenvector series are needed: at order j the unknowns are V_j(alpha) AND xi_{j+1}(alpha), and the equations are
    [ X_alpha dV/dt + (A(V) - X_t I) V_alpha ]_j = 0            (n equations; X_t = alpha + sum_i i xi_i t^(i-1))
    [ det(X_t I - A(V)) ]_j = 0                                  (1 equation: the rays are k-characteristics)
an index-1 differential-algebraic system, affine in (V_j, xi_{j+1}). The determinant is computed by the Faddeev-LeVerrier
recursion, i.e. with series products only. At the head node the n equations are rotated by the (numerical) left
eigenvectors of A at the head state: the k-row is kept (it is the characteristic relation, automatically consistent
with the head data) and the other n-1 rows are replaced by the head values from the outer region.

The functions of alpha are values at N + 1 Chebyshev nodes (collocation), except in a narrow fan, where they are one Taylor
polynomial in alpha (fan_taylor, tfan).
"""
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
from .series import compose, cheb, bmul, TRI, dx, dt, _taylor_at, _scompose
from .rp_general import call_A

jax.config.update("jax_enable_x64", True)


LEVEL_TOL = 1e-8       # a larger relative change in the last Newton step of order 0: the equations could not be solved
ESTIMATE_TOL = 1e-6    # grpm warns if its error estimate (check = True) exceeds this at an order that is not negligible
JUMP_TOL = 1e-8        # largest relative residual of sigma [U] = [F] accepted for the states of order 0 (scaled variables)
NEGLIGIBLE = 1e-10     # V_j is negligible if |V_j| T^j is below this fraction of the size of the states (T: the time scale of the
                       # coefficients that have at least one correct digit, or else of the data; see _check)
UNIT_SPEED = 2.0       # the largest characteristic speed of the data in the scaled variables of grpm (System.scaled). The systems of
                       # order j contain the coefficients of x^p t^q, p + q = j, whose sizes differ like speed^q: with slow waves at
                       # speed << 1 they become ill-conditioned.


def clear_caches():
    """Free the memory of the compiled functions (JAX compiles them at every call of grpm; some are kept for the next call)."""
    jax.clear_caches()
    for f in (_order_fn, _order_fn_t):
        f.cache_clear()


def _toep(a):
    """T[k, l, ...] = a[k - l, ...] for k >= l, else 0 (series along axis 0)."""
    J1 = a.shape[0]
    d = np.arange(J1)[:, None] - np.arange(J1)[None, :]
    m = (d >= 0).astype(float).reshape((J1, J1) + (1,) * (a.ndim - 1))
    return jnp.asarray(a)[np.clip(d, 0, None)] * m


def smul(a, b):
    """Truncated product of series along axis 0 (one einsum: keeps the traced graph small)."""
    return jnp.einsum("kl...,l...->k...", _toep(a), b)


def sinv_v(a):
    """Reciprocal of a series along axis 0 (Newton iteration b <- 2b - b a b, quadratic convergence in the order)."""
    J1 = a.shape[0]
    b = jnp.zeros_like(a).at[0].set(1.0 / a[0])
    for _ in range(int(np.ceil(np.log2(max(J1, 2)))) + 1):
        b = 2 * b - smul(b, smul(a, b))
    return b


def binv_v(a, K):
    """Reciprocal of a bivariate array (x^p t^q), truncated to total degree <= K (Newton iteration)."""
    b = jnp.zeros_like(a).at[0, 0].set(1.0 / a[0, 0])
    for _ in range(int(np.ceil(np.log2(K + 1))) + 1):
        b = 2 * b - bmul_v(b, bmul_v(a, b, K), K)
    return b


def binv_np(a, K):
    b = np.zeros_like(a); b[0, 0] = 1.0 / a[0, 0]
    for _ in range(int(np.ceil(np.log2(K + 1))) + 1):
        b = 2 * b - bmul(b, bmul(a, b, K), K)
    return b


def bmul_v(a, b, K):
    """Product of bivariate arrays c[p, q] (x^p t^q) truncated to total degree <= K, vectorised."""
    K1 = K + 1
    d = np.arange(K1)[:, None] - np.arange(K1)[None, :]
    m = (d >= 0)
    dd = np.clip(d, 0, None)
    T = jnp.asarray(a)[dd[:, None, :, None], dd[None, :, None, :]] * (m[:, None, :, None] & m[None, :, None, :])
    return jnp.einsum("pqij,ij->pq", T, b) * TRI(K)


def compose_many(Vb, X, K):
    """Univariate series of Vb[c](X(t), t) for all components c at once (X[0] = 0). Vb: (n, K+1, K+1)."""
    P = [jnp.zeros(K + 1).at[0].set(1.0)]
    for _ in range(K):
        P.append(smul(P[-1], X))
    TP = _toep(jnp.stack(P).T)                                            # TP[k, l, p] = (X^p)[k - l]
    return jnp.einsum("klp,cpl->ck", TP, Vb)


def _amat(A, shape):
    return jnp.stack([jnp.stack([jnp.broadcast_to(jnp.asarray(e), shape) for e in row]) for row in A])   # (n, n, J+1, ...)


def charpoly_series_v(Aarr, one):
    """Faddeev-LeVerrier on a series matrix Aarr (n, n, J+1, ...): coefficients c_0..c_n (series) of det(lam I - A)."""
    n = Aarr.shape[0]
    TA = _toep(jnp.moveaxis(Aarr, 2, 0))                                  # (J+1, J+1, n, n, ...)
    eye = jnp.eye(n).reshape((n, n) + (1,) * (Aarr.ndim - 2))
    Mk = eye * one[None, None]                                            # (n, n, J+1, ...)
    c = [None] * (n + 1); c[n] = one
    for k in range(1, n + 1):
        AM = jnp.einsum("kmil...,mlj...->ijk...", TA, jnp.moveaxis(Mk, 2, 0))   # (n, n, J+1, ...): series matrix product
        c[n - k] = -jnp.trace(AM, axis1=0, axis2=1) / k
        Mk = AM + eye * c[n - k][None, None]
    return c


def _num_mul(a, b):
    return a * b


class DD:
    """Exact divided-difference arithmetic: a quantity q known on two states A, B, with q(B) - q(A) = sum_c d[c] [V]_c.
    Rules: d(xy) = xbar dy + ybar dx (xbar = mean), d(1/x) = -dx / (x_A x_B). Works for numbers and for series
    (through `mul`, `inv`). Used to write the jump conditions as (sigma Ubar - Fbar)[V] = 0 with EXACT averaged Jacobians
    Ubar = d U, Fbar = d F, a form that stays non-degenerate as the jump [V] -> 0."""
    __slots__ = ("a", "b", "d")
    __array_ufunc__ = None                                    # numpy scalars defer to DD's reflected operators

    def __init__(self, a, b, d):
        self.a, self.b, self.d = a, b, d

    def _c(self, x):
        return x if isinstance(x, DD) else DD(x, x, [0 * di for di in self.d])

    def __add__(self, o):
        o = self._c(o); return DD(self.a + o.a, self.b + o.b, [x + y for x, y in zip(self.d, o.d)])
    __radd__ = __add__

    def __neg__(self):
        return DD(-self.a, -self.b, [-x for x in self.d])

    def __sub__(self, o):
        return self + (-self._c(o))

    def __rsub__(self, o):
        return self._c(o) - self

    def __mul__(self, s):                                     # scalar only
        assert not isinstance(s, DD)
        return DD(s * self.a, s * self.b, [s * x for x in self.d])
    __rmul__ = __mul__

    def __truediv__(self, s):
        assert not isinstance(s, DD)
        return self * (1.0 / s)


def dd_ops(mul, inv):
    def dmul(x, y):
        xm, ym = 0.5 * (x.a + x.b), 0.5 * (y.a + y.b)
        return DD(mul(x.a, y.a), mul(x.b, y.b), [mul(xm, dy) + mul(ym, dx_) for dx_, dy in zip(x.d, y.d)])

    def dinv(x):
        ia, ib = inv(x.a), inv(x.b); f = -mul(ia, ib)
        return DD(ia, ib, [mul(f, dx_) for dx_ in x.d])
    dmul.base = (mul, inv)                                    # the arithmetic below; elementary.py adds roots, powers, exp, log
    return dmul, dinv


def averaged_jacobians(sys, VA, VB, mul, inv, one):
    """Exact Ubar, Fbar (n x n nested lists) with U(VB) - U(VA) = Ubar (VB - VA), same for F."""
    n = sys.n
    zero = 0 * one
    V = [DD(VA[c], VB[c], [one if i == c else zero for i in range(n)]) for c in range(n)]
    dmul, dinv = dd_ops(mul, inv)
    done = DD(one, one, [zero] * n)
    Uq, Fq = sys.U_fn(V, dmul, dinv, done), sys.F_fn(V, dmul, dinv, done)
    return [[u.d[c] for c in range(n)] for u in Uq], [[f.d[c] for c in range(n)] for f in Fq]


def jump_projectors(sys, VA, VB, sigma):
    """Numerical rows L_i (i != k) for the jump of speed sigma between VA and VB: left eigenvectors of
    Ahat = Ubar^-1 Fbar times Ubar^-1; k = the eigenvalue of Ahat closest to sigma (excluded)."""
    Ub, Fb = averaged_jacobians(sys, np.asarray(VA, float), np.asarray(VB, float), lambda a, b: a * b, lambda a: 1.0 / a, 1.0)
    Ub, Fb = np.array(Ub, float), np.array(Fb, float)
    Ah = np.linalg.solve(Ub, Fb)
    lam, Rm = np.linalg.eig(Ah); o = np.argsort(lam.real); lam, Rm = lam.real[o], Rm.real[:, o]
    Lm = np.linalg.inv(Rm) @ np.linalg.inv(Ub)
    k = int(np.argmin(np.abs(lam - sigma)))
    return Lm[[i for i in range(sys.n) if i != k]], k, lam


def eig_left_right(Anum, k):
    """Numerical eigen-decomposition of a real matrix with real distinct eigenvalues, sorted ascending.
    Returns lam, R (columns), L (rows), with L R = I."""
    lam, Rm = np.linalg.eig(Anum)
    o = np.argsort(lam.real)
    lam, Rm = lam.real[o], Rm.real[:, o]
    return lam, Rm, np.linalg.inv(Rm)


@lru_cache(maxsize=64)
def _order_fn(A_fn, n, j, N):
    def res(Vj, xj1, Vlow, xis, al, D):
        S = jnp.concatenate([Vlow, Vj[None]], axis=0)                       # (j+1, n, N+1)
        V = [S[:, c] for c in range(n)]
        one = jnp.zeros((j + 1, N + 1)).at[0].set(1.0)
        Aarr = _amat(call_A(A_fn, V, smul, one, sinv_v), one.shape)        # (n, n, j+1, N+1)
        Va = jnp.einsum("mn,qcn->qcm", D, S)
        Vt = S[1:] * jnp.arange(1, j + 1)[:, None, None]                     # dV/dt series (orders 0..j-1)
        Xt = jnp.concatenate([al[None], xis[1:] * jnp.arange(2, j + 1)[:, None], xj1[None] * (j + 1)], axis=0)  # (j+1, N+1)
        Xa = jnp.concatenate([jnp.zeros((1, N + 1)), jnp.ones((1, N + 1)),
                              jnp.einsum("mn,qn->qm", D, xis[1:])], axis=0)[:j + 1]                         # X_alpha
        # order-j coefficient only: sum_p Xa[p] Vt[j-p] + sum_m (A[m] - Xt[m] I) Va[j-m]
        ti = jnp.einsum("pn,pin->in", Xa[1:], Vt[::-1][:j])                    # Vt[j-p], p = 1..j
        AVa = jnp.einsum("icmn,mcn->in", Aarr, Va[::-1]) - jnp.einsum("mn,min->in", Xt, Va[::-1])
        r = ti + AVa
        c = charpoly_series_v(Aarr, one)
        p, lam_pow = 0.0, one
        for m in range(n + 1):
            p = p + smul(c[m], lam_pow)
            lam_pow = smul(lam_pow, Xt)
        return jnp.concatenate([r, p[j][None]], axis=0)
    f = jax.jit(res)
    J = jax.jit(jax.jacfwd(res, argnums=(0, 1)))
    return f, J


def fan(A_fn, n, k, V0, al, VO, K, N):
    """k-fan: V0 = order-0 profile at the Chebyshev nodes al (node 0 = tail, node N = head), shape (n, N+1);
    VO = outer bivariate arrays (n, K+1, K+1) for the head data. Returns V_j (j = 0..K) and xi_j (j = 2..K+1)."""
    aH, aT = al[N], al[0]
    D, _ = cheb(N); D = D * 2 / (aT - aH)
    Dj = jnp.asarray(D); alj = jnp.asarray(al)
    VL = V0[:, N]
    lam, Rm, Lm = eig_left_right(np.array(call_A(A_fn, list(VL), _num_mul, 1.0, lambda x: 1.0 / x), float), k)
    V = [np.asarray(V0, float)]
    xi = {}
    for j in range(1, K + 1):
        XH = np.zeros(j + 1); XH[1] = aH
        for i in range(2, j + 1):
            XH[i] = xi[i][N]
        head = np.array([compose(VO[c][:j + 1, :j + 1], XH, j)[j] for c in range(n)])
        xis = np.zeros((j, N + 1))                                           # xis[i-1] = xi_i, i = 2..j (row 0 unused)
        for i in range(2, j + 1):
            xis[i - 1] = xi[i]
        f, Jf = _order_fn(A_fn, n, j, N)
        args = (jnp.asarray(np.array(V)), jnp.asarray(xis), alj, Dj)
        z0, x0 = jnp.zeros((n, N + 1)), jnp.zeros(N + 1)
        b0 = np.asarray(f(z0, x0, *args)).reshape(-1)
        JV, Jx = Jf(z0, x0, *args)
        nu = n * (N + 1)
        M = np.concatenate([np.asarray(JV).reshape((n + 1) * (N + 1), nu), np.asarray(Jx).reshape((n + 1) * (N + 1), N + 1)], axis=1)
        rhs = -b0
        # head node: rotate the n PDE rows by the left eigenvectors of A at the head state; keep row k, replace the others by BCs
        rows = [i * (N + 1) + N for i in range(n)]
        Mh, rh = M[rows].copy(), rhs[rows].copy()
        Mrot, rrot = Lm @ Mh, Lm @ rh
        for i in range(n):
            if i == k:
                M[rows[i]], rhs[rows[i]] = Mrot[i], rrot[i]
            else:
                M[rows[i]] = 0.0
                M[rows[i], [c * (N + 1) + N for c in range(n)]] = Lm[i]
                rhs[rows[i]] = Lm[i] @ head
        sol = np.linalg.solve(M, rhs)
        V.append(sol[:nu].reshape(n, N + 1))
        xi[j + 1] = sol[nu:]
    return dict(V=V, xi=xi, alpha=al, aH=aH, aT=aT, N=N)


# =========================================================================================== full GRP_m driver
from scipy.integrate import solve_ivp


def fan_at_x0(f, K):
    """Sonic case: V(0, t) along the ray X(alpha(t), t) = 0 inside the fan (any n)."""
    n = len(f["V"][0])
    if "taylor" in f:                                                       # re-centre the alpha-polynomial at alpha = 0
        from math import comb
        ac, VT, XT_ = f["taylor"]["ac"], f["taylor"]["V"], f["taylor"]["xi"]
        M1 = VT.shape[2]
        Sh = np.array([[comb(m, p) * (-ac) ** (m - p) if m >= p else 0.0 for m in range(M1)] for p in range(min(K, M1 - 1) + 1)])
        at0 = lambda c: np.pad(Sh @ c, (0, K + 1 - len(Sh)))
        xiT = {j: at0(XT_[j]) for j in XT_ if j <= K + 1}
        VT0 = [[at0(VT[j, c]) for c in range(n)] for j in range(K + 1)]
    else:
        xiT = {j: _taylor_at(f["xi"][j], f, 0.0, K) for j in f["xi"] if j <= K + 1}
        VT0 = [[_taylor_at(f["V"][j][c], f, 0.0, K) for c in range(n)] for j in range(K + 1)]
    a = np.zeros(K + 1)
    for _ in range(K + 2):
        new = np.zeros(K + 1)
        for j, cj in xiT.items():
            new[j - 1:] -= _scompose(cj, a, K)[:K + 2 - j]
        a = new
    a[0] = 0.0
    out = np.zeros((n, K + 1))
    for c in range(n):
        for j in range(K + 1):
            out[c, j:] += _scompose(VT0[j][c], a, K)[:K + 1 - j]
    return out, a


# ------------------------------------------------------------------------------- narrow fans: Taylor series in the ray alpha
def _toep2(a):
    """T[k, m, i, p] = a[k - i, m - p] for a (t, alpha) coefficient array a (J+1, M+1) (zero for negative indices)."""
    J1, M1 = a.shape
    dk = np.arange(J1)[:, None] - np.arange(J1)[None, :]; dm = np.arange(M1)[:, None] - np.arange(M1)[None, :]
    mask = (dk >= 0)[:, None, :, None] & (dm >= 0)[None, :, None, :]
    return jnp.asarray(a)[np.clip(dk, 0, None)[:, None, :, None], np.clip(dm, 0, None)[None, :, None, :]] * mask


def mul_ta(a, b):
    """Product of coefficient arrays (powers of t along axis 0, of alpha - alpha_c along axis 1), truncated."""
    return jnp.einsum("kmip,ip->km", _toep2(a), b)


def inv_ta(a):
    b = jnp.zeros_like(a).at[0, 0].set(1.0 / a[0, 0])
    for _ in range(int(np.ceil(np.log2(sum(a.shape)))) + 1):
        b = 2 * b - mul_ta(b, mul_ta(a, b))
    return b


def _charpoly_at(Aarr, lam, one):
    """det(lam I - A) for series arrays A (n, n, J+1, M+1), lam (J+1, M+1) (Faddeev-LeVerrier, then Horner)."""
    n = Aarr.shape[0]
    TA = jax.vmap(jax.vmap(_toep2))(Aarr)                                   # (n, n, k, m, i, p)
    eye = jnp.eye(n)[:, :, None, None]; Mk = eye * one[None, None]; c = [None] * (n + 1); c[n] = one
    for k in range(1, n + 1):
        AM = jnp.einsum("rlkmip,lcip->rckm", TA, Mk)
        c[n - k] = -jnp.trace(AM, axis1=0, axis2=1) / k
        Mk = AM + eye * c[n - k][None, None]
    out = c[n]; TL = _toep2(lam)
    for m in range(n - 1, -1, -1):
        out = jnp.einsum("kmip,ip->km", TL, out) + c[m]
    return out


def _dalpha(S):
    M1 = S.shape[-1]
    return jnp.concatenate([S[..., 1:] * jnp.arange(1, M1), jnp.zeros(S.shape[:-1] + (1,))], axis=-1)


@lru_cache(maxsize=64)
def _order_fn_t(A_fn, n, j, M):
    """Order-j equations of a fan in Taylor coefficients of alpha: n PDE rows and the characteristic row, (n+1, M+1)."""
    def res(Vj, xj1, Vlow, xis, ac):
        S = jnp.concatenate([Vlow, Vj[None]], axis=0)                            # (j+1, n, M+1)
        one = jnp.zeros((j + 1, M + 1)).at[0, 0].set(1.0)
        Aarr = _amat(call_A(A_fn, [S[:, c] for c in range(n)], mul_ta, one, inv_ta), one.shape)
        Va = _dalpha(S)
        al = jnp.zeros(M + 1).at[0].set(ac).at[1].set(1.0)
        Xt = jnp.concatenate([al[None], xis[1:] * jnp.arange(2, j + 1)[:, None], xj1[None] * (j + 1)], axis=0)
        Xa = jnp.concatenate([jnp.zeros((1, M + 1)), jnp.zeros((1, M + 1)).at[0, 0].set(1.0), _dalpha(xis[1:])], axis=0)[:j + 1]
        Vt = jnp.concatenate([S[1:] * jnp.arange(1, j + 1)[:, None, None], jnp.zeros((1, n, M + 1))], axis=0)
        r = jnp.einsum("mip,inp->nm", _toep2(Xa)[j], Vt) + jnp.einsum("ncmip,icp->nm", jax.vmap(jax.vmap(lambda a: _toep2(a)[j]))(Aarr), Va) \
            - jnp.einsum("mip,inp->nm", _toep2(Xt)[j], Va)
        return jnp.concatenate([r, _charpoly_at(Aarr, Xt, one)[j][None]], axis=0)
    return jax.jit(res), jax.jit(jax.jacfwd(res, argnums=(0, 1)))


def fan_taylor0(sys, Vc, k, ac, M):
    """Taylor coefficients (n, M+1) in alpha - ac of the centred rarefaction profile with V_0(ac) = Vc."""
    n = sys.n; lam, R, L = sys.eig(Vc); r, _ = sys.r_normalised(Vc, k)

    def res(C):
        S = jnp.concatenate([jnp.asarray(Vc)[:, None], C.reshape(n, M)], axis=1)[None]
        one = jnp.zeros((1, M + 1)).at[0, 0].set(1.0); al = jnp.zeros((1, M + 1)).at[0, 0].set(ac).at[0, 1].set(1.0)
        Aarr = _amat(call_A(sys.A_fn, [S[:, c] for c in range(n)], mul_ta, one, inv_ta), one.shape); Va = _dalpha(S)
        pde = jnp.einsum("ncmip,icp->nm", jax.vmap(jax.vmap(lambda a: _toep2(a)[0]))(Aarr), Va) - jnp.einsum("mip,inp->nm", _toep2(al)[0], Va)
        return jnp.concatenate([pde[:, :M].reshape(-1), _charpoly_at(Aarr, al, one)[0, 1:]])
    # coefficient by coefficient: C_1 = r (normalised eigenvector); for m >= 2 the PDE rows of order m - 1 and the characteristic
    # row of order m are affine in C_m (n + 1 consistent equations for n unknowns)
    f, J = jax.jit(res), jax.jit(jax.jacfwd(res)); C = np.zeros((n, M)); C[:, 0] = r
    for m in range(2, M + 1):
        rows = [i * M + m - 1 for i in range(n)] + [n * M + m - 1]; cols = [i * M + m - 1 for i in range(n)]
        Jm = np.asarray(J(C.reshape(-1)))[np.ix_(rows, cols)]
        C[:, m - 1] = np.linalg.lstsq(Jm, -np.asarray(f(C.reshape(-1)))[rows], rcond=None)[0]
    return np.concatenate([np.asarray(Vc, float)[:, None], C.reshape(n, M)], axis=1)


def _taylor_fan_dict(Vt, xt, ac, aN, a0, N):
    """Fan dictionary (nodal values for the existing consumers, node 0 at a0, node N at aN) from Taylor coefficients."""
    _, xn = cheb(N); al = 0.5 * (a0 + aN) + 0.5 * (a0 - aN) * xn; P = (al - ac)[None, :] ** np.arange(Vt.shape[2])[:, None]
    return dict(V=[v @ P for v in Vt], xi={j: x @ P for j, x in xt.items()}, alpha=al, aH=aN, aT=a0, N=N, taylor=dict(ac=ac, V=Vt, xi=xt))


def fan_taylor(sys, k, VH, aH, aT, VO, K, M, N=16):
    """Exterior fan of any (small) width: V_j, xi_{j+1} as Taylor polynomials in alpha about the centre (tau method: the top
    alpha-coefficients of the n - 1 non-characteristic rows are replaced by the head values from the outer region)."""
    n = sys.n; ac = 0.5 * (aH + aT); Vc = fan_profile(sys, VH, k, np.array([ac]))[:, 0]; Lc, Lh = sys.eig(Vc)[2], sys.eig(VH)[2]
    V = [fan_taylor0(sys, Vc, k, ac, M)]; xi = {}; eh = (aH - ac) ** np.arange(M + 1); M1 = M + 1
    for j in range(1, K + 1):
        XH = np.zeros(j + 1); XH[1] = aH
        for i in range(2, j + 1):
            XH[i] = xi[i] @ eh
        head = np.array([compose(VO[c][:j + 1, :j + 1], XH, j)[j] for c in range(n)])
        xis = np.zeros((j, M1))
        for i in range(2, j + 1):
            xis[i - 1] = xi[i]
        f, Jf = _order_fn_t(sys.A_fn, n, j, M); args = (jnp.asarray(np.array(V)), jnp.asarray(xis), ac); z0, x0 = jnp.zeros((n, M1)), jnp.zeros(M1)
        JV, Jx = Jf(z0, x0, *args); rhs = -np.asarray(f(z0, x0, *args)).reshape(-1)
        Mx = np.concatenate([np.asarray(JV).reshape((n + 1) * M1, n * M1), np.asarray(Jx).reshape((n + 1) * M1, M1)], axis=1)
        rows = [i * M1 + M for i in range(n)]; Mr, rr = Lc @ Mx[rows], Lc @ rhs[rows]
        for i in range(n):
            if i == k:
                Mx[rows[i]], rhs[rows[i]] = Mr[i], rr[i]
            else:
                Mx[rows[i]] = 0.0; rhs[rows[i]] = Lh[i] @ head
                for c in range(n):
                    Mx[rows[i], c * M1:(c + 1) * M1] = Lh[i, c] * eh
        sol = np.linalg.solve(Mx, rhs); V.append(sol[:n * M1].reshape(n, M1)); xi[j + 1] = sol[n * M1:]
    return _taylor_fan_dict(np.array(V), xi, ac, aH, aT, N)


def _is_narrow(sys, VA, VB, k, aA, aB, rel=0.03):
    if sys.n == 1:                                       # no other speed to compare with: collocation (V_0 is the inverse of lambda)
        return False
    lA, lB = sys.eig(VA)[0], sys.eig(VB)[0]
    gap = min(min(abs(lA[i] - aA), abs(lB[i] - aB)) for i in range(sys.n) if i != k)
    return abs(aB - aA) < rel * gap


def ck_general(A_fn, Vx, K):
    """Cauchy-Kowalevskaya for V_t = -A(V) V_x; Vx = (n, >= K+1) x-series. Returns (n, K+1, K+1)."""
    n = len(Vx)
    V = np.zeros((n, K + 1, K + 1))
    for c in range(n):
        V[c, :, 0] = np.asarray(Vx[c])[:K + 1]
    mul = lambda a, b: bmul(a, b, K)
    one = np.zeros((K + 1, K + 1)); one[0, 0] = 1.0
    for q in range(K):
        A = call_A(A_fn, [V[c] for c in range(n)], mul, one, lambda a: binv_np(a, K))
        for i in range(n):
            r = -sum(bmul(A[i][c], dx(V[c]), K) for c in range(n))
            V[i, :K - q, q + 1] = r[:K - q, q] / (q + 1)
    return V


def fan_profile(sys, VH, k, al):
    """Order-0 centred k-rarefaction through the head state VH at the rays al (lambda_k = alpha)."""
    aH = sys.eig(VH)[0][k]
    r0, _ = sys.r_normalised(VH, k)
    rhs = lambda e, V: sys.r_normalised(V, k, rref=r0)[0]
    e = np.asarray(al) - aH
    o = np.argsort(np.abs(e))
    sol = solve_ivp(rhs, (0.0, e[o[-1]]), np.array(VH, float), dense_output=True, rtol=1e-13, atol=1e-14, method="DOP853")
    return np.array([sol.sol(x) for x in e]).T


def _sinv(a):
    J = a.shape[0] - 1
    b = [1.0 / a[0]]
    for k in range(1, J + 1):
        b.append(-sum(a[i] * b[k - i] for i in range(1, k + 1)) / a[0])
    return jnp.stack(b)


def star_solve_general(sys, K, waves, Vstar, tol=1e-13, rh="robust"):
    """Star regions + interior waves, level by level (Theorem 1): order 0 by Newton's method from the star states of the
Riemann problem, then one linear system for each order j = 1..K (JAX forward-mode derivatives for the matrices).
    waves[k] (k = 0..n-1, family k) is one of
      ('fan', X_T, V_T)               exterior fan, precomputed: tail curve and tail values (n, K+1);
      ('jump', V_outer_biv or None, s0)  shock or contact with unknown path (outer polynomial for exterior waves); for n = 1,
                                      ('jump', V_left_biv, s0, V_right_biv), with outer regions on both sides;
      ('ifan', al, V0, Ll, Lr)        INTERIOR fan: Chebyshev rays al (node 0 = right edge, node N = left edge), order-0
                                      profile V0 (n, N+1), left eigenvectors at the left / right edge states. Its V_j and
                                      xi_{j+1} (j = 1..K) are unknowns: families i > k enter from the left neighbour,
                                      i < k from the right one (two-point boundary-value problem), and the fan returns
                                      families i < k to the left star region and i > k to the right one.
      ('tfan', ac, aL, aR, V0, Ll, Lr, Lc)  narrow INTERIOR fan: as 'ifan', but V_j and xi_{j+1} are one Taylor polynomial in
                                      alpha - ac (edges aL, aR); V0: Taylor coefficients (n, M+1) of the order-0 profile; Ll, Lr,
                                      Lc: left eigenvectors at the left edge, right edge and centre states.
    Vstar: the n-1 order-0 star states. Unknowns: n-1 bivariate polynomials (n components), one path per jump, interior fans.
    rh = "robust" (default): jump rows det(sigma Ubar - Fbar) = 0 and L_i (sigma Ubar - Fbar)[V] = 0 (i != k) with exact averaged
    Jacobians (divided differences); equivalent to sigma [U] = [F] but non-degenerate for weak or zero-strength jumps.
    rh = "conservative": the n rows sigma [U] - [F] = 0 (degenerate as [V] -> 0)."""
    n = sys.n
    tri = np.argwhere(TRI(K) > 0); ntri = len(tri)
    tri1 = np.argwhere(np.add.outer(np.arange(K + 1), np.arange(K + 1)) <= K - 1)
    nreg = n - 1
    jumps = [k for k, w in enumerate(waves) if w[0] == "jump"]
    ifans = [k for k, w in enumerate(waves) if w[0] in ("ifan", "tfan")]
    nfan = lambda w: w[4].shape[1] if w[0] == "tfan" else len(w[1])              # unknowns per component and order of a fan
    r_outer = lambda w: w[3] if len(w) > 3 else w[1]                              # the outer polynomial right of an exterior jump
    Ls = [sys.eig(V)[2] for V in Vstar]
    bm = lambda a, b: bmul_v(a, b, K)
    sm = lambda a, b: jnp.convolve(a, b)[:K + 1]
    one2 = jnp.zeros((K + 1, K + 1)).at[0, 0].set(1.0)
    one1 = jnp.zeros(K + 1).at[0].set(1.0)
    fan_sz = {}
    for k in ifans:
        Np1 = nfan(waves[k])
        fan_sz[k] = (Np1, K * n * Np1 + K * Np1)
    proj = {}
    if rh == "robust":
        for k, w in enumerate(waves):
            if w[0] == "jump":
                VA0 = np.asarray(Vstar[k - 1]) if k >= 1 else np.array([w[1][c][0, 0] for c in range(n)])
                VB0 = np.asarray(Vstar[k]) if k <= n - 2 else np.array([r_outer(w)[c][0, 0] for c in range(n)])
                proj[k] = jump_projectors(sys, VA0, VB0, w[2])[0]
    o_paths = nreg * n * ntri
    o_fans = o_paths + len(jumps) * (K + 1)

    def unpack(z):
        regs = []
        for r in range(nreg):
            regs.append(jnp.stack([jnp.zeros((K + 1, K + 1)).at[tri[:, 0], tri[:, 1]].set(z[(r * n + c) * ntri:(r * n + c + 1) * ntri])
                                   for c in range(n)]))
        paths = {k: z[o_paths + i * (K + 1):o_paths + (i + 1) * (K + 1)] for i, k in enumerate(jumps)}
        fans, o = {}, o_fans
        for k in ifans:
            Np1, sz = fan_sz[k]
            blk = z[o:o + sz]; o += sz
            Vs = blk[:K * n * Np1].reshape(K, n, Np1)
            xs = blk[K * n * Np1:].reshape(K, Np1)                 # xi_2 .. xi_{K+1}
            fans[k] = (Vs, xs)
        return regs, paths, fans

    def along(Vb, X):
        return compose_many(jnp.asarray(Vb), X, K)

    def residual(z):
        regs, paths, fans = unpack(z)
        res = []
        for S in regs:
            Aarr = _amat(call_A(sys.A_fn, [S[c] for c in range(n)], bm, one2, lambda a: binv_v(a, K)), one2.shape)
            Sx = jnp.stack([dx(S[c], jnp) for c in range(n)])
            d0 = np.arange(K + 1)[:, None] - np.arange(K + 1)[None, :]; m0 = d0 >= 0; dd = np.clip(d0, 0, None)
            mask = (m0[:, None, :, None] & m0[None, :, None, :])
            TS = Sx[:, dd[:, None, :, None], dd[None, :, None, :]] * mask       # (n, p, q, i, j): Sx[c, p-i, q-j]
            prod = jnp.einsum("rcab,cpqab->rpq", Aarr, TS) * TRI(K)
            for i in range(n):
                r = dt(S[i], jnp) + prod[i]
                res.append(r[tri1[:, 0], tri1[:, 1]])
        for k, w in enumerate(waves):
            left = regs[k - 1] if k >= 1 else None          # region left of wave k (None = outer)
            right = regs[k] if k <= n - 2 else None
            if w[0] == "fan":
                S, Lk = (right, Ls[k]) if k == 0 else (left, Ls[k - 1])
                d = along(S, jnp.asarray(w[1])) - jnp.asarray(w[2])
                res += [jnp.asarray(Lk[i]) @ d for i in range(n) if i != k]
            elif w[0] == "jump":
                s = paths[k]
                X = jnp.concatenate([jnp.zeros(1), s[:K]]); sig = s * jnp.arange(1, K + 2)
                A_ = along(left, X) if left is not None else along(jnp.asarray(w[1]), X)
                B_ = along(right, X) if right is not None else along(jnp.asarray(r_outer(w)), X)
                if rh == "robust":
                    Ub, Fb = averaged_jacobians(sys, [A_[c] for c in range(n)], [B_[c] for c in range(n)], sm, _sinv, one1)
                    Ua, Fa = _amat(Ub, (K + 1,)), _amat(Fb, (K + 1,))                    # (n, n, K+1)
                    M = jnp.einsum("kl,icl->ick", _toep(sig), Ua) - Fa                  # sigma Ubar - Fbar (series)
                    res.append(charpoly_series_v(M, one1)[0])                           # det(-M) = 0
                    MdV = jnp.einsum("icm,kmc->ik", M, _toep((B_ - A_).T))               # (sigma Ubar - Fbar)[V], series
                    res += list(jnp.asarray(proj[k]) @ MdV)
                else:
                    UA = sys.U_fn([A_[c] for c in range(n)], sm, _sinv, one1); UB = sys.U_fn([B_[c] for c in range(n)], sm, _sinv, one1)
                    FA = sys.F_fn([A_[c] for c in range(n)], sm, _sinv, one1); FB = sys.F_fn([B_[c] for c in range(n)], sm, _sinv, one1)
                    res += [sm(sig, UB[c] - UA[c]) - (FB[c] - FA[c]) for c in range(n)]
            elif w[0] == "tfan":                                                   # narrow interior fan: Taylor coefficients in alpha
                _, ac, aL, aR, V0, Ll, Lr, Lc = w; M1 = V0.shape[1]; M = M1 - 1
                eL, eR = jnp.asarray((aL - ac) ** np.arange(M1)), jnp.asarray((aR - ac) ** np.arange(M1))
                Vs, xs = fans[k]; Vall = jnp.concatenate([jnp.asarray(V0)[None], Vs], axis=0); xi_full = jnp.concatenate([jnp.zeros((1, M1)), xs], axis=0)
                XL = jnp.concatenate([jnp.array([0.0, aL]), xs[:K - 1] @ eL]); XR = jnp.concatenate([jnp.array([0.0, aR]), xs[:K - 1] @ eR])
                dLft = along(left, XL) - (Vall @ eL).T; dRgt = along(right, XR) - (Vall @ eR).T
                LlJ, LrJ, LcJ = jnp.asarray(Ll), jnp.asarray(Lr), jnp.asarray(Lc)
                res += [LlJ[i] @ dLft for i in range(n) if i < k]
                res += [LrJ[i] @ dRgt for i in range(n) if i > k]
                for j in range(1, K + 1):
                    rows = _order_fn_t(sys.A_fn, n, j, M)[0](Vall[j], xs[j - 1], Vall[:j], xi_full[:j], ac)
                    top = LcJ @ rows[:n, M]
                    top = jnp.stack([LlJ[i] @ dLft[:, j] if i > k else (LrJ[i] @ dRgt[:, j] if i < k else top[i]) for i in range(n)])
                    res += [rows[:n, :M].reshape(-1), top, rows[n]]
            else:
                _, al, V0, Ll, Lr = w
                Np1 = len(al); N = Np1 - 1
                al_j = jnp.asarray(al); D, _ = cheb(N); Dj = jnp.asarray(D * 2 / (al[0] - al[N]))
                Vs, xs = fans[k]
                Vall = jnp.concatenate([jnp.asarray(V0)[None], Vs], axis=0)          # (K+1, n, N+1)
                xi_full = jnp.concatenate([jnp.zeros((1, Np1)), xs], axis=0)           # row i-1 = xi_i (i >= 2)
                XL = jnp.concatenate([jnp.zeros(1), al_j[N:N + 1], xs[:K - 1, N]])     # left edge curve up to t^K
                XR = jnp.concatenate([jnp.zeros(1), al_j[0:1], xs[:K - 1, 0]])
                SLv, SRv = along(left, XL), along(right, XR)                           # (n, K+1) star values on the edges
                dLft = SLv - Vall[:, :, N].T                                           # (n, K+1)
                dRgt = SRv - Vall[:, :, 0].T
                LlJ, LrJ = jnp.asarray(Ll), jnp.asarray(Lr)
                res += [LlJ[i] @ dLft for i in range(n) if i < k]                    # star conditions
                res += [LrJ[i] @ dRgt for i in range(n) if i > k]
                for j in range(1, K + 1):
                    f, _ = _order_fn(sys.A_fn, n, j, N)
                    rows = f(Vall[j], xs[j - 1], Vall[:j], xi_full[:j], al_j, Dj)     # (n+1, N+1)
                    RN = LlJ @ rows[:n, N]; R0 = LrJ @ rows[:n, 0]
                    RN = jnp.stack([LlJ[i] @ dLft[:, j] if i > k else RN[i] for i in range(n)])
                    R0 = jnp.stack([LrJ[i] @ dRgt[:, j] if i < k else R0[i] for i in range(n)])
                    res += [R0, rows[:n, 1:N].reshape(-1), RN, rows[n]]
        return jnp.concatenate(res)

    def row_weights():
        """Weights for the REPORTED residual. The equations of a narrow fan are Taylor coefficients in alpha - ac; coefficient m
        grows like (distance to the next wave speed)^-m and contributes only (w/2)^m times its size on the fan (half-width w/2)."""
        out = [np.ones(nreg * n * len(tri1))]
        for k, w in enumerate(waves):
            if w[0] == "tfan":
                M1 = w[4].shape[1]; M = M1 - 1; p = (0.5 * abs(w[3] - w[2])) ** np.arange(M1); top = np.ones(n); top[k] = p[M]
                out += [np.ones((n - 1) * (K + 1))] + [np.concatenate([np.tile(p[:M], n), top, p])] * K
            elif w[0] == "ifan":
                out.append(np.ones((n - 1) * (K + 1) + K * (n + 1) * len(w[1])))
            else:
                out.append(np.ones((n - 1 if w[0] == "fan" else n) * (K + 1)))
        return np.concatenate(out)

    z = np.zeros(o_fans + sum(sz for _, sz in fan_sz.values()))
    for r in range(nreg):
        for c in range(n):
            z[(r * n + c) * ntri] = Vstar[r][c]
    for i, k in enumerate(jumps):
        z[o_paths + i * (K + 1)] = waves[k][2]
    z = jnp.asarray(z)
    F = jax.jit(residual)
    m = int(z.shape[0])
    if m == 0:                                                              # n = 1 and the wave is a fan: nothing to solve
        return dict(regions=[], paths={}, fans={}, residual=0.0, nunknowns=0, stalled=0.0)
    # ---- level-by-level solve: rows/cols of level j (total degree / t-order j) form a square block; equations of
    # level j involve only unknowns of levels <= j, so after level 0 (nonlinear, Newton) each level is one linear solve.
    rl, cl = [], []
    for _ in range(nreg):
        for _ in range(n):
            rl.append(tri1.sum(axis=1) + 1)
    for k, w in enumerate(waves):
        if w[0] == "fan":
            rl += [np.arange(K + 1)] * (n - 1)
        elif w[0] == "jump":
            rl += [np.arange(K + 1)] * n
        else:
            Np1 = nfan(w)
            rl += [np.arange(K + 1)] * (n - 1)
            for j in range(1, K + 1):
                rl.append(np.full((n + 1) * Np1, j))
    rl = np.concatenate(rl)
    cl = [np.tile(tri.sum(axis=1), nreg * n)] + [np.arange(K + 1)] * len(jumps)
    for k in ifans:
        Np1, _ = fan_sz[k]
        cl += [np.repeat(np.arange(1, K + 1), n * Np1), np.repeat(np.arange(1, K + 1), Np1)]
    cl = np.concatenate(cl)
    assert len(cl) == m and len(rl) == m, (len(cl), len(rl), m)
    B = 64
    jv = jax.jit(jax.vmap(lambda zz, v: jax.jvp(residual, (zz,), (v,))[1], in_axes=(None, 0)))
    zn = np.array(z)
    import os, time as _time
    verbose = bool(os.environ.get("GRPM_VERBOSE")); _t0 = _time.time()
    stalled = 0.0
    for lev in range(K + 1):
        if verbose:
            print(f"  level {lev}: {len(np.flatnonzero(cl == lev))} unknowns, {_time.time() - _t0:.1f}s", flush=True)
        cols = np.flatnonzero(cl == lev); rows = np.flatnonzero(rl == lev)
        assert len(cols) == len(rows), (lev, len(cols), len(rows))
        Jb = None
        for _ in range(8 if lev == 0 else 3):                        # level 0: Newton; level j >= 1: one solve + refinement
            r = np.asarray(F(jnp.asarray(zn)))[rows]
            if Jb is None or lev == 0:                                   # a level j >= 1 is affine in its unknowns
                Jb = []
                for i in range(0, len(cols), B):
                    idx = cols[i:i + B]
                    V = np.zeros((B, m)); V[np.arange(len(idx)), idx] = 1.0
                    Jb.append(np.asarray(jv(jnp.asarray(zn), jnp.asarray(V)))[:len(idx)][:, rows])
                Jb = np.concatenate(Jb, axis=0).T
            dz = np.linalg.solve(Jb, -r)
            zn[cols] += dz
            change = np.abs(dz).max() / max(np.abs(zn[cols]).max(), 1e-300)  # relative to the unknowns of this level
            if change < tol:
                break
        if not np.all(np.isfinite(zn[cols])) or (lev == 0 and change >= LEVEL_TOL):
            raise RuntimeError(f"Order {lev}: the equations could not be solved (relative change {change:.0e} in the last step).")
        stalled = max(stalled, change)                                   # round-off of an ill-conditioned order (kept as 'stalled')
    z = jnp.asarray(zn)
    regs, paths, fans = unpack(z)
    fan_out = {}
    for k in ifans:
        Vs, xs = (np.asarray(v) for v in fans[k])
        if waves[k][0] == "tfan":
            _, ac, aL, aR, V0 = waves[k][:5]
            fan_out[k] = _taylor_fan_dict(np.concatenate([np.asarray(V0)[None], Vs]), {i: xs[i - 2] for i in range(2, K + 2)}, ac, aL, aR, 16)
            continue
        _, al, V0, _, _ = waves[k]
        N = len(al) - 1
        fan_out[k] = dict(V=[np.asarray(V0)] + [Vs[j] for j in range(K)], xi={i: xs[i - 2] for i in range(2, K + 2)},
                          alpha=np.asarray(al), aH=al[N], aT=al[0], N=N)
    out_ = dict(regions=[np.asarray(S) for S in regs], paths={k: np.asarray(v) for k, v in paths.items()}, fans=fan_out,
                residual=float((np.abs(np.asarray(F(z))) * row_weights()).max()), nunknowns=m, stalled=float(stalled))
    return out_


def first_crossing(s):
    """Smallest t > 0 with s_0 t + s_1 t^2 + ... = 0 (x = 0 is crossed by the wave edge with this path series), else inf."""
    s = np.asarray(s, float)
    if not np.all(np.isfinite(s)):
        return np.nan
    s = np.trim_zeros(s, "b")
    if len(s) < 2 or s[0] == 0.0:
        return np.inf
    r = np.roots(s[::-1]); r = r[(np.abs(r.imag) < 1e-9 * (1 + np.abs(r))) & (r.real > 0)].real
    return float(r.min()) if len(r) else np.inf


def exit_time(out, n, K):
    """Estimate (from the truncated path series) of the time at which a wave edge first crosses x = 0: the interface series is
    the solution only up to that time. Uses the two waves that bound the region containing x = 0."""
    reg = out["region"]; st = out.get("star", {}); fans = {**out.get("ext_fans", {}), **st.get("fans", {})}; t = [np.inf]

    def edge(k, which):                                                        # path series [s_0, s_1, ...] of an edge of wave k
        if k in st.get("paths", {}):
            return st["paths"][k]
        if k not in fans:
            return None
        f = fans[k]; left0 = f["alpha"][0] < f["alpha"][-1]; i = (0 if left0 else -1) if which == "left" else (-1 if left0 else 0)
        return np.r_[f["alpha"][i], [f["xi"][j][i] for j in range(2, K + 2)]]
    if reg[0] == "fan":
        e = [edge(reg[1] - 1, "left"), edge(reg[1] - 1, "right")]
    elif reg[0] == "star":
        e = [edge(reg[1] - 1, "right"), edge(reg[1], "left") if reg[1] < n else None]
    else:
        e = []
    return min(t + [first_crossing(x) for x in e if x is not None])


def dilation_scale(sys, VxL, VxR):
    """Length L such that the dilated data V(L x) and the resulting time series have coefficients of moderate size: the data's own
    scale min_j (|V_0| / |c_j|)^(1/j) divided by the largest wave speed (t-coefficients grow like (speed / length)^j)."""
    g = [1e-300]
    for v in (VxL, VxR):
        v = np.abs(np.asarray(v, float)); j = np.arange(1, v.shape[1]); g.append(float(((v[:, 1:].max(axis=0) / v[:, 0].max()) ** (1.0 / j)).max()))
    lam = max(np.abs(sys.eig(np.array([v[0] for v in d], float))[0]).max() for d in (VxL, VxR))
    return 1.0 / max(1.0, max(g) * max(1.0, lam))


def _undo_dilation(o, L):
    """Results for the data V(x) from the results o for the dilated data V(L x)."""
    pw = lambda m: L ** -np.arange(m, dtype=float)
    reg = lambda S: np.asarray(S) * np.array([[L ** -float(p + q) for q in range(S.shape[2])] for p in range(S.shape[1])])

    def fan_(f):
        f = dict(f); f["V"] = [np.asarray(v) * L ** -float(j) for j, v in enumerate(f["V"])]; f["xi"] = {j: np.asarray(x) * L ** -float(j - 1) for j, x in f["xi"].items()}
        if "taylor" in f:
            t = dict(f["taylor"]); t["V"] = np.asarray(t["V"]) * pw(len(t["V"]))[:, None, None]; t["xi"] = {j: np.asarray(x) * L ** -float(j - 1) for j, x in t["xi"].items()}; f["taylor"] = t
        return f
    o = dict(o); o["V"] = np.asarray(o["V"]) * pw(np.shape(o["V"])[1])
    if "S" in o:
        o["S"] = reg(o["S"])
    if "outer" in o:
        o["outer"] = [reg(S) for S in o["outer"]]
    if "ext_fans" in o:
        o["ext_fans"] = {k: fan_(f) for k, f in o["ext_fans"].items()}
    if "star" in o:
        st = dict(o["star"]); st["regions"] = [reg(S) for S in st["regions"]]; st["paths"] = {k: np.asarray(v) * pw(len(v)) for k, v in st["paths"].items()}
        st["fans"] = {k: fan_(f) for k, f in st["fans"].items()}; o["star"] = st
    if "t_exit" in o:
        o["t_exit"] = o["t_exit"] * L
    o["dilation"] = L
    return o


def _undo_units(o, d, sigma):
    """Results in the user's variables from the results o for the scaled system (System.scaled): V = d W, the same x, and the time
    divided by sigma, so that V_j = d W_j sigma^j, speeds and alpha are multiplied by sigma, xi_j by sigma^j, and the Taylor
    coefficient of degree m in alpha by sigma^-m."""
    d = np.asarray(d, float)
    tp = lambda m: sigma ** np.arange(m, dtype=float)
    bivariate = lambda S: np.asarray(S) * d[:, None, None] * tp(np.shape(S)[2])[None, None, :]

    def taylor(T, centre):                                                  # Taylor coefficients in alpha - centre: V[j][c, m], xi[j][m]
        V = np.asarray(T["V"]); m = V.shape[-1]
        T = dict(T, V=V * d[None, :, None] * tp(len(V))[:, None, None] / tp(m)[None, None, :],
                 xi={j: np.asarray(x) * sigma ** float(j) / tp(len(x)) for j, x in T["xi"].items()})
        T[centre] = T[centre] * sigma
        return T

    def fan_(f):
        f = dict(f); f["V"] = [np.asarray(v) * d[:, None] * sigma ** float(j) for j, v in enumerate(f["V"])]
        f["xi"] = {j: np.asarray(x) * sigma ** float(j) for j, x in f["xi"].items()}
        for key in ("alpha", "aH", "aT"):
            if key in f:
                f[key] = np.asarray(f[key]) * sigma
        if "taylor" in f:
            f["taylor"] = taylor(f["taylor"], "ac")
        return f
    o = dict(o); o["V"] = np.asarray(o["V"]) * d[:, None] * tp(np.shape(o["V"])[1])
    rp = dict(o["rp"]); rp["states"] = [np.asarray(W) * d for W in rp["states"]]
    rp["waves"] = [{key: v * sigma if key in ("speed", "head", "tail") else v for key, v in w.items()} for w in rp["waves"]]; o["rp"] = rp
    if "S" in o:
        o["S"] = bivariate(o["S"])
    if "outer" in o:
        o["outer"] = [bivariate(S) for S in o["outer"]]
    if "ext_fans" in o:
        o["ext_fans"] = {k: fan_(f) for k, f in o["ext_fans"].items()}
    if "star" in o:
        st = dict(o["star"]); st["regions"] = [bivariate(S) for S in st["regions"]]
        st["paths"] = {k: np.asarray(v) * sigma * tp(len(v)) for k, v in st["paths"].items()}              # X = sum_j s_j t^(j+1)
        st["fans"] = {k: fan_(f) for k, f in st["fans"].items()}; o["star"] = st
    if "t_exit" in o:
        o["t_exit"] = o["t_exit"] / sigma
    o["units"] = dict(d=d, sigma=sigma)
    return o


def _check(o, T, WL, WR, K, N, rh, narrow):
    """The error estimate of grpm (check = True) for its result o for the scaled system T and data WL, WR. The orders are computed
    again with the data dilated, (x, t) -> (L x, L t) with L = 0.8 and 1.25, an exact symmetry that changes only the round-off, and,
    if a fan uses collocation, with N - 8 and N + 8 points; the estimate of V_j is the smaller of the two relative changes (the
    larger if no fan uses collocation, so that only the round-off changes). If a narrow fan is one Taylor polynomial, they are also
    computed without the narrow-fan rule (narrow = 0: collocation in every fan), and the estimate is at least that change. A warning
    is given if the estimate exceeds ESTIMATE_TOL at an order that is not negligible: |V_j| T^j at least
    NEGLIGIBLE times the size of the states, with T the time scale of the coefficients that have at least one correct digit
    (T = min |V_j / size|^(-1/j)), or else of the data."""
    import warnings
    fanlist = list(o.get("ext_fans", {}).values()) + list(o.get("star", {}).get("fans", {}).values())
    kinds = {"narrow" if "taylor" in f else "collocation" for f in fanlist}
    L0, j = o.get("dilation", 1.0), np.arange(K + 1)
    dil = lambda v, L: v * L ** np.arange(v.shape[1], dtype=float)

    def run(Lc, M, nar):                                                  # V of the same problem, dilated by Lc (the order 0 is reused)
        L = L0 * Lc
        r = grpm(T, dil(WL, L), dil(WR, L), K=K, N=M, rh=o.get("rh", rh), narrow=nar, dilate=False, units=False, check=False,
                 _rp=o["rp"])
        return np.asarray(r["V"]) / L ** j

    V1 = np.asarray(o["V"])
    size = np.maximum(np.max([np.abs(np.asarray(w)) for w in o["rp"]["states"]], axis=0), 1.0)[:, None]   # scaled variables: size 1
    rel = lambda V: np.abs((V - V1) / size).max(0) / np.maximum(np.abs(V1 / size).max(0), 1e-300)
    fail = (RuntimeError, FloatingPointError, ValueError, np.linalg.LinAlgError)
    other = []
    for M, Lc in ((N - 8, 0.8), (N + 8, 1.25)) if "collocation" in kinds else ((N, 0.8), (N, 1.25)):
        try:
            other.append(rel(run(Lc, M, narrow)))
        except fail:
            pass                                                           # too few points for a fan
    est = (np.min if "collocation" in kinds else np.max)(other, axis=0) if other else np.full(K + 1, np.inf)   # only dilations: the larger
    if "narrow" in kinds:                                                  # a narrow fan as one Taylor polynomial: against collocation
        try:
            est = np.maximum(est, rel(run(1.0, N, 0.0)))
        except fail:
            pass
    with np.errstate(all="ignore"):
        c = (np.abs(V1) / size).max(0)                                     # the coefficients relative to the size of the states
        good = (j >= 1) & (est < 0.1) & (c > 0)                            # coefficients with at least one correct digit
        if good.any():                                                     # the time scale of the series itself
            tscale = float(np.min(c[good] ** (-1.0 / j[good])))
        else:                                                              # the time scale of the data, 1 / (g lam)
            m = min(WL.shape[1], WR.shape[1], K + 1)
            g = max(float(((np.abs(v[:, 1:m]) / size).max(0) ** (1.0 / j[1:m])).max(initial=0.0)) for v in (WL, WR))
            lam = max([UNIT_SPEED] + [abs(x) for w in o["rp"]["waves"] for x in (w.get("speed", 0.0), w.get("head", 0.0), w.get("tail", 0.0))])
            tscale = 1.0 / (g * lam) if g > 0 else 1.0
        weight = np.nan_to_num(c * tscale ** j.astype(float), nan=0.0, posinf=1e300)
    keep = weight >= NEGLIGIBLE
    worst = float(est[keep].max()) if keep.any() else 0.0
    o["estimate"] = est
    if worst > ESTIMATE_TOL:
        how = "the data dilated" + (" and with N - 8 or N + 8 points in the fans" if "collocation" in kinds else "") + \
              (", and with collocation in the narrow fans" if "narrow" in kinds else "")
        warnings.warn(f"The coefficients change by up to {worst:.0e} (relative) when the orders are computed again with {how}: "
                      f"round-off{' or the resolution of the fans' if kinds else ''} limits their accuracy.", stacklevel=3)


def _jump_residual(sys, VA, VB, sigma):
    """Relative residual of the original jump conditions sigma [U] = [F] between the states VA and VB."""
    UA, UB, FA, FB = (np.asarray(x, float) for x in (sys.U(VA), sys.U(VB), sys.F(VA), sys.F(VB)))
    scale = abs(sigma) * (np.abs(UA) + np.abs(UB)) + np.abs(FA) + np.abs(FB) + 1e-300
    return float(np.max(np.abs(sigma * (UB - UA) - (FB - FA)) / scale))


def _riemann_ok(sys, rp):
    """The Riemann solution satisfies the original jump conditions across shocks and contacts, the Lax inequalities across shocks,
    the same speed on both sides of a contact, and increasing speeds across a fan."""
    W = [np.asarray(w, float) for w in rp["states"]]; lam = [sys.eig(w)[0] for w in W]
    tol = JUMP_TOL * (1 + max(np.abs(l).max() for l in lam))
    for k, w in enumerate(rp["waves"]):
        a, b = lam[k][k], lam[k + 1][k]                                     # lambda_k on the left and on the right of wave k
        if w["type"] == "rare":
            ok = b >= a - tol
        else:
            ok = _jump_residual(sys, W[k], W[k + 1], w["speed"]) <= JUMP_TOL
            ok = ok and (abs(b - a) <= tol if w["type"] == "contact" else b - tol <= w["speed"] <= a + tol)
        if not ok:
            return False
    return True


def _star_ok(sys, st, rp, waves):
    """The states and speeds of order 0 of the star solve satisfy the original jump conditions across every shock and contact."""
    n = sys.n
    W = [np.asarray(rp["states"][0], float)] + [np.asarray(S)[:, 0, 0] for S in st["regions"]] + [np.asarray(rp["states"][n], float)]
    return all(_jump_residual(sys, W[k], W[k + 1], float(st["paths"][k][0])) <= JUMP_TOL for k, w in enumerate(waves) if w[0] == "jump")


def grpm(sys, VxL, VxR, K=8, N=24, rh="robust", narrow=0.03, dilate=True, units=True, check=True, full=False, _rp=None):
    """Exact interface Taylor coefficients V(0, t) (n, K+1) for x-series data VxL, VxR (n, >= K+1) in the variables V
    of the system. Every wave type: exterior fans (computed first, from the outer data), interior fans (two-point
    boundary-value problems inside the star solve), shocks and contacts (jump conditions along unknown paths, see JUMPS).
    Returns V (n, K+1) and, for the skeleton, rp, star (regions, paths, interior fans), ext_fans and outer (the two outer regions);
    t_exit = estimated time at which a wave edge first crosses x = 0 (the series is the interface value only before it).
    FULL: if x = 0 lies in an outer region or an exterior fan, only that piece is computed, unless full = True.
    JUMPS: the Riemann solution must satisfy the original jump conditions sigma [U] = [F], the Lax inequalities and constant speeds
    across contacts (else RuntimeError). rh = "robust" solves the jump conditions with averaged Jacobians (divided differences); if
    the states of order 0 of that solve violate sigma [U] = [F], the conservative form is solved instead (o["rh"]), and if it fails
    too, RuntimeError.
    FANS: Chebyshev collocation with N + 1 points; it applies the differentiation matrix once more at every order, so that round-off
    grows with N and K, most where x = 0 lies inside a fan whose rays bend. A narrow fan (width < narrow x distance to the next wave
    speed) is one Taylor polynomial in alpha (fan_taylor, "tfan").
    UNITS: the whole problem is solved for the scaled system (System.scaled), in which all numbers of the data are of size 1, and
    the results are mapped back exactly (_undo_units), so that they do not depend on the units (units = False switches this off).
    CHECK: the orders are computed again with dilated data and N - 8 and N + 8 points, and narrow fans with collocation (_check);
    o["estimate"][j] is the relative change of V_j, with a warning if it exceeds ESTIMATE_TOL at an order that is not negligible
    (check = False switches this off; it needs units = True).
    DILATION: if the coefficients are expected to span more than 16 orders of magnitude (high K, small radius of convergence), the
    data are rescaled by the exact symmetry (x, t) -> (L x, L t) first (dilate = False switches this off)."""
    n = sys.n
    if units:                                                     # the same problem in scaled variables, and back to the user's
        VxL, VxR = np.asarray(VxL, float), np.asarray(VxR, float)
        T, d, sigma = sys.scaled(VxL[:, 0], VxR[:, 0], exact=True, speed=UNIT_SPEED)
        WL, WR = VxL / d[:, None], VxR / d[:, None]
        o = grpm(T, WL, WR, K=K, N=N, rh=rh, narrow=narrow, dilate=dilate, units=False, full=full)
        if check:                                                 # the error estimate (relative, so the same in the user's units)
            _check(o, T, WL, WR, K, N, rh, narrow)
        return _undo_units(o, d, sigma)
    if dilate:
        L = dilation_scale(sys, VxL, VxR)
        if L ** -float(K) > 1e16:                                 # exact symmetry (x, t) -> (L x, L t): V_j is multiplied by L^j
            sc_ = lambda v: np.asarray(v, float) * L ** np.arange(np.shape(v)[1], dtype=float)
            return _undo_dilation(grpm(sys, sc_(VxL), sc_(VxR), K=K, N=N, rh=rh, narrow=narrow, dilate=False, units=False, full=full), L)
    VL = np.array([v[0] for v in VxL], float); VR = np.array([v[0] for v in VxR], float)
    rp = sys.riemann(VL, VR) if _rp is None else _rp                    # _rp: the Riemann solution, if known (_check)
    if _rp is None and not _riemann_ok(sys, rp):
        raise RuntimeError("The general Riemann solver failed for these data: its states violate the jump conditions, the Lax "
                           "inequalities or the constant speed of a contact.")
    reg = sys.region_at_zero(rp)
    out = dict(rp=rp, region=reg, types=[w["type"] for w in rp["waves"]])
    if reg[0] == "outer" and not full:
        S = ck_general(sys.A_fn, VxL if reg[1] == 0 else VxR, K)
        out.update(V=S[:, 0, :], S=S)
        return out
    VOL, VOR = ck_general(sys.A_fn, VxL, K), ck_general(sys.A_fn, VxR, K)

    def make_fan(k):
        side_left = (k == 0)
        VH = rp["states"][0] if side_left else rp["states"][n]
        VT = rp["states"][1] if side_left else rp["states"][n - 1]
        aH, aT = sys.eig(VH)[0][k], sys.eig(VT)[0][k]
        if _is_narrow(sys, VH, VT, k, aH, aT, narrow):
            return fan_taylor(sys, k, VH, aH, aT, VOL if side_left else VOR, K, K + 8)
        _, xn = cheb(N)
        al = 0.5 * (aH + aT) + 0.5 * (aT - aH) * xn
        V0 = fan_profile(sys, VH, k, al)
        return fan(sys.A_fn, n, k, V0, al, VOL if side_left else VOR, K, N)
    x0_ext = reg[0] == "fan" and reg[1] - 1 in (0, n - 1)                  # x = 0 inside an exterior fan
    if x0_ext and not full:
        f = make_fan(reg[1] - 1)
        V0, _ = fan_at_x0(f, K)
        out.update(V=V0, ext_fans={reg[1] - 1: f}); out["t_exit"] = exit_time(out, n, K)
        return out
    waves = []
    for k, w in enumerate(rp["waves"]):
        if w["type"] == "rare" and k not in (0, n - 1):
            Vl, Vr = rp["states"][k], rp["states"][k + 1]
            al_l, al_r = sys.eig(Vl)[0][k], sys.eig(Vr)[0][k]
            if _is_narrow(sys, Vl, Vr, k, al_l, al_r, narrow):
                ac = 0.5 * (al_l + al_r); Vc = fan_profile(sys, Vl, k, np.array([ac]))[:, 0]
                waves.append(("tfan", ac, al_l, al_r, fan_taylor0(sys, Vc, k, ac, K + 8), sys.eig(Vl)[2], sys.eig(Vr)[2], sys.eig(Vc)[2]))
                continue
            _, xn = cheb(N)
            al = 0.5 * (al_l + al_r) + 0.5 * (al_r - al_l) * xn                  # node 0 = right edge, node N = left edge
            V0 = fan_profile(sys, Vl, k, al)
            waves.append(("ifan", al, V0, sys.eig(Vl)[2], sys.eig(Vr)[2]))
        elif w["type"] == "rare":
            f = make_fan(k)
            out.setdefault("ext_fans", {})[k] = f
            XT = np.zeros(K + 1); XT[1] = f["aT"]
            for i in range(2, K + 1):
                XT[i] = f["xi"][i][0]
            VTs = np.array([[f["V"][j][c][0] for j in range(K + 1)] for c in range(n)])
            waves.append(("fan", XT, VTs))
        else:
            outer = VOL if k == 0 else (VOR if k == n - 1 else None)
            waves.append(("jump", outer, w["speed"]) if n > 1 else ("jump", VOL, w["speed"], VOR))     # n = 1: outer on both sides
    st, used = star_solve_general(sys, K, waves, rp["states"][1:n], rh=rh), rh
    if not _star_ok(sys, st, rp, waves):                                    # order 0 must satisfy sigma [U] = [F] itself
        if rh != "conservative":
            st, used = star_solve_general(sys, K, waves, rp["states"][1:n], rh="conservative"), "conservative"
        if not _star_ok(sys, st, rp, waves):
            raise RuntimeError("The states of order 0 of the star regions violate the jump conditions.")
    out.update(rh=used, outer=[VOL, VOR])
    if reg[0] == "outer":                                                   # full = True: x = 0 in an outer region
        S = VOL if reg[1] == 0 else VOR
        out.update(V=S[:, 0, :], S=S, star=st)
        return out
    if reg[0] == "fan":                                                     # x = 0 inside a fan
        f = out["ext_fans"][reg[1] - 1] if x0_ext else st["fans"][reg[1] - 1]
        V0, _ = fan_at_x0(f, K)
        out.update(V=V0, star=st); out["t_exit"] = exit_time(out, n, K)
        return out
    kreg = reg[1]                                                        # x = 0 in rp["states"][kreg], kreg in 1..n-1
    # contact or shock with zero speed: pick the side from the path series (first non-negligible coefficient)
    speed = max(abs(e) for w in rp["waves"] for e in (w.get("speed", 0.0), w.get("head", 0.0), w.get("tail", 0.0)))
    for k in st["paths"]:
        if k in (kreg - 1, kreg):
            p = st["paths"][k]
            if abs(p[0]) <= 1e-12 * speed:                                    # the wave is at rest: its next coefficient decides
                nz = np.flatnonzero(np.abs(p[1:]) > 0)
                if len(nz):
                    kreg = k if p[1 + nz[0]] > 0 else k + 1
            else:
                kreg = k if p[0] > 0 else k + 1
    S = st["regions"][kreg - 1]
    out.update(V=S[:, 0, :], S=S, star=st, region=("star", kreg)); out["t_exit"] = exit_time(out, n, K)
    return out
