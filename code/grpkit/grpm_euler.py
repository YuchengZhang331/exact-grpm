"""Exact GRP_m for the 1D Euler equations (gamma-law gas): interface Taylor series U(0, t) of ANY order, for data of
ANY degree, in EVERY wave configuration (1-wave rarefaction or shock, contact, 3-wave rarefaction or shock, sonic fans,
supersonic outer states).

Variables V = (tau, u, p), tau = 1/rho. The equations are then POLYNOMIAL (quadratic):
    tau_t + u tau_x - tau u_x = 0,   u_t + u u_x + tau p_x = 0,   p_t + u p_x + gamma p u_x = 0,
with A(V) = [[u, -tau, 0], [0, u, tau], [0, gamma p, u]], eigenvalues u - c, u, u + c, c^2 = gamma p tau, and left
eigenvectors l1 = (0, -c, tau), l2 = (gamma p, 0, tau), l3 = (0, c, tau).

The solution near the origin is assembled from truncated power series of total order K (as for shallow water,
grpm_swe.py, but with a contact and three families):
 * outer regions: Cauchy-Kowalevskaya Taylor polynomials in (x, t), exact;
 * centred 1-fan in ray coordinates x = X(alpha, t) = alpha t + sum_{j>=2} xi_j(alpha) t^j, V = sum_j V_j(alpha) t^j,
   where the rays alpha = const are 1-characteristics (X_t = lambda_1(V)). The PDE becomes
       X_alpha dV/dt + (A(V) - lambda_1(V)) V_alpha = 0,   X_alpha = t Y,  Y = 1 + sum_{j>=2} xi_j' t^(j-1).
   Projected on the left eigenvectors l_i(V):
       1-row (algebraic):   l_1(V) . t dV/dt = 0                                (characteristic relation on the ray)
       i-rows (i = 2, 3):   Y l_i(V) . t dV/dt + (lambda_i - lambda_1)(V) l_i(V) . V_alpha = 0   (regular linear ODEs)
   At order t^j both are AFFINE in V_j(alpha): one linear initial-value problem in alpha per order (Chebyshev collocation),
   with head data from the outer polynomial along the head characteristic; then xi_{j+1} = [lambda_1(V)]_j / (j+1).
   3-fans by mirror symmetry (x -> -x, u -> -u).
 * star regions: TWO unknown Taylor polynomials (left and right of the contact) satisfying the PDE, coupled by the
   contact x_c(t) ([u] = [p] = 0, x_c' = u) and closed on each side by either the fan-tail values (2 components:
   families 2, 3 on the 1-tail; 1, 2 on the 3-tail) or Rankine-Hugoniot along an unknown shock path. Square at every
   order (7 + #shocks conditions per order). Solved by Newton (JAX jacfwd).
 * x = 0 is sampled in the region that contains it; sonic case: along the fan ray with X(alpha(t), t) = 0.
"""
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
from . import euler as eu
from .series import bmul, TRI, dx, dt, compose, cheb, _scompose, _taylor_at

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------- univariate series along axis 0 (jax)
def smul(a, b):
    J = a.shape[0] - 1
    return jnp.stack([sum(a[i] * b[k - i] for i in range(k + 1)) for k in range(J + 1)])


def ssqrt(a):
    J = a.shape[0] - 1
    s = [jnp.sqrt(a[0])]
    for k in range(1, J + 1):
        acc = a[k] - sum(s[i] * s[k - i] for i in range(1, k))
        s.append(acc / (2 * s[0]))
    return jnp.stack(s)


def sinv_np(a, K):
    b = np.zeros(K + 1); b[0] = 1 / a[0]
    for k in range(1, K + 1):
        b[k] = -np.dot(a[1:k + 1], b[k - 1::-1][:k]) / a[0]
    return b


def pad(a, K):
    out = np.zeros(K + 1); n = min(len(a), K + 1); out[:n] = a[:n]
    return out


# --------------------------------------------------------------------------- data -> V series in x
def data_series(derivs, K, g):
    """derivs = [U, U', U'', ...] (conserved) -> x-series of (tau, u, p), each length K+1."""
    fact = np.cumprod([1.0] + list(range(1, len(derivs))))
    co = np.array([np.asarray(d, float) / f for d, f in zip(derivs, fact)])      # (deg+1, 3)
    r, m, E = (pad(co[:, i], K) for i in range(3))
    tau = sinv_np(r, K)
    u = np.convolve(m, tau)[:K + 1]
    p = (g - 1) * (E - 0.5 * np.convolve(m, u)[:K + 1])
    return np.array([tau, u, p])


def mirror_series(V):
    """x -> -x, u -> -u for x-series (3, n) or bivariate arrays (3, n, m) (first index after component = x power)."""
    V = np.array(V, float)
    s = (-1.0) ** np.arange(V.shape[1])
    s = s.reshape((-1,) + (1,) * (V.ndim - 2))
    out = V * s
    out[1] *= -1
    return out


# --------------------------------------------------------------------------- outer regions (Cauchy-Kowalevskaya)
def ck(Vx, K, g):
    T = np.zeros((K + 1, K + 1)); U = np.zeros((K + 1, K + 1)); P = np.zeros((K + 1, K + 1))
    T[:, 0], U[:, 0], P[:, 0] = Vx[0][:K + 1], Vx[1][:K + 1], Vx[2][:K + 1]
    for q in range(K):
        rT = -bmul(U, dx(T), K) + bmul(T, dx(U), K)
        rU = -bmul(U, dx(U), K) - bmul(T, dx(P), K)
        rP = -bmul(U, dx(P), K) - g * bmul(P, dx(U), K)
        T[:K - q, q + 1] = rT[:K - q, q] / (q + 1)
        U[:K - q, q + 1] = rU[:K - q, q] / (q + 1)
        P[:K - q, q + 1] = rP[:K - q, q] / (q + 1)
    return np.array([T, U, P])


def pde_res(V, K, g, xp=jnp):
    T, U, P = V
    rT = dt(T, xp) + bmul(U, dx(T, xp), K, xp) - bmul(T, dx(U, xp), K, xp)
    rU = dt(U, xp) + bmul(U, dx(U, xp), K, xp) + bmul(T, dx(P, xp), K, xp)
    rP = dt(P, xp) + bmul(U, dx(P, xp), K, xp) + g * bmul(P, dx(U, xp), K, xp)
    return rT, rU, rP


# --------------------------------------------------------------------------- eigen-structure (series or plain)
def lam_l(S, g, sq=ssqrt, mul=smul):
    tau, u, p = S[:, 0], S[:, 1], S[:, 2]
    c = sq(g * mul(p, tau))
    lam = (u - c, u, u + c)
    z = jnp.zeros_like(u)
    l = ((z, -c, tau), (g * p, z, tau), (z, c, tau))
    return lam, l


def lvec0(V, g):
    tau, u, p = V
    c = np.sqrt(g * p * tau)
    return np.array([[0.0, -c, tau], [g * p, 0.0, tau], [0.0, c, tau]])


# --------------------------------------------------------------------------- centred 1-fan
def fan_profile0(VL, al, g):
    """Order-0 centred 1-rarefaction through VL = (tau, u, p) at the rays alpha (array)."""
    tL, uL, pL = VL
    cL = np.sqrt(g * pL * tL)
    c = (g - 1) / (g + 1) * (uL + 2 * cL / (g - 1) - al)
    return np.array([tL * (c / cL) ** (-2 / (g - 1)), al + c, pL * (c / cL) ** (2 * g / (g - 1))])


@lru_cache(maxsize=None)
def _fan_order_fn(j, N, g):
    def res(Vj, Vlow, Y, D):
        S = jnp.concatenate([Vlow, Vj[None]], axis=0)                 # (j+1, 3, N+1)
        lam, l = lam_l(S, g)
        Tt = S * jnp.arange(j + 1)[:, None, None]                     # t dV/dt
        Va = jnp.einsum("mn,qcn->qcm", D, S)                          # dV/dalpha

        def dot(lv, W):
            return sum(smul(lv[c], W[:, c]) for c in range(3))
        r1 = dot(l[0], Tt)[j]
        r2 = (smul(Y, dot(l[1], Tt)) + smul(lam[1] - lam[0], dot(l[1], Va)))[j]
        r3 = (smul(Y, dot(l[2], Tt)) + smul(lam[2] - lam[0], dot(l[2], Va)))[j]
        return jnp.stack([r1, r2, r3])
    f = jax.jit(res)
    J = jax.jit(jax.jacfwd(res))
    return f, J


@lru_cache(maxsize=None)
def _lam1_fn(j, g):
    def f(S):
        lam, _ = lam_l(S, g)
        return lam[0][j]
    return jax.jit(f)


def left_fan(VO, aT, K, g, N=48):
    """1-fan from the head ray (lambda_1 of the left state) to the tail ray aT. VO = outer bivariate arrays (3, K+1, K+1).
    Returns node values of V_j (j = 0..K), xi_j (j = 2..K+1), tail series X_T, V_T."""
    VL = VO[:, 0, 0]
    aH = VL[1] - np.sqrt(g * VL[2] * VL[0])
    D, xn = cheb(N)
    al = 0.5 * (aH + aT) + 0.5 * (aT - aH) * xn                       # node 0 = tail, node N = head
    D = D * 2 / (aT - aH)
    V = [fan_profile0(VL, al, g)]                                      # list of (3, N+1)
    xi = {}
    lH = lvec0(VL, g)
    Dj = jnp.asarray(D)
    for j in range(1, K + 1):
        XH = np.zeros(j + 1); XH[1] = aH
        for i in range(2, j + 1):
            XH[i] = xi[i][N]
        head = np.array([compose(VO[c][:j + 1, :j + 1], XH, j)[j] for c in range(3)])
        Y = np.zeros((j + 1, N + 1)); Y[0] = 1.0
        for i in range(2, j + 1):
            Y[i - 1] = D @ xi[i]
        f, Jf = _fan_order_fn(j, N, g)
        Vlow = jnp.asarray(np.array(V))
        z = jnp.zeros((3, N + 1))
        b0 = np.asarray(f(z, Vlow, jnp.asarray(Y), Dj)).reshape(-1)
        A = np.array(Jf(z, Vlow, jnp.asarray(Y), Dj)).reshape(3 * (N + 1), 3 * (N + 1))
        rhs = -b0
        for row, i in ((1 * (N + 1) + N, 1), (2 * (N + 1) + N, 2)):    # replace i-rows at the head node by BCs
            A[row] = 0.0
            A[row, [N, (N + 1) + N, 2 * (N + 1) + N]] = lH[i]
            rhs[row] = lH[i] @ head
        Vj = np.linalg.solve(A, rhs).reshape(3, N + 1)
        V.append(Vj)
        S = jnp.asarray(np.array(V))
        xi[j + 1] = np.asarray(_lam1_fn(j, g)(S)) / (j + 1)
    XT = np.zeros(K + 1); XT[1] = aT
    for i in range(2, K + 1):
        XT[i] = xi[i][0]
    VT = np.array([[V[j][c][0] for j in range(K + 1)] for c in range(3)])
    return dict(alpha=al, V=V, xi=xi, XT=XT, VT=VT, aH=aH, aT=aT, N=N)


def fan_at_x0(fan, K):
    """Sonic case: V(0, t) along the ray X(alpha(t), t) = 0."""
    xiT = {j: _taylor_at(fan["xi"][j], fan, 0.0, K) for j in fan["xi"] if j <= K + 1}
    a = np.zeros(K + 1)
    for _ in range(K + 2):
        new = np.zeros(K + 1)
        for j, cj in xiT.items():
            comp = _scompose(cj, a, K)
            new[j - 1:] -= comp[:K + 2 - j]
        a = new
    a[0] = 0.0
    out = np.zeros((3, K + 1))
    for c in range(3):
        for j in range(K + 1):
            out[c, j:] += _scompose(_taylor_at(fan["V"][j][c], fan, 0.0, K), a, K)[:K + 1 - j]
    return out, a


# --------------------------------------------------------------------------- star regions
def _rh(A, B, sig, g):
    """Rankine-Hugoniot residuals (polynomial form) between states A, B (univariate series (3, K+1)), speed sig."""
    tA, uA, pA = A; tB, uB, pB = B
    m = lambda x, y: jnp.convolve(x, y)[:len(sig)]
    wA, wB = uA - sig, uB - sig
    r1 = m(wA, tB) - m(wB, tA)
    r2 = m(m(wA, wA), tB) + m(m(pA, tA), tB) - m(m(wB, wB), tA) - m(m(pB, tA), tB)
    r3 = g / (g - 1) * (m(pA, tA) - m(pB, tB)) + 0.5 * (m(wA, wA) - m(wB, wB))
    return [r1, r2, r3]


def star_solve(K, left, right, VsL, VsR, g, tol=1e-13, maxit=40):
    """left: ("fan", X_T, V_T) or ("shock", VO, sigma0); right likewise (3-wave). VsL/VsR: order-0 star states.
    Unknowns: two bivariate polynomials (3 components each), contact path, shock paths."""
    tri = np.argwhere(TRI(K) > 0); ntri = len(tri)
    tri1 = np.argwhere(np.add.outer(np.arange(K + 1), np.arange(K + 1)) <= K - 1)
    nsL = K + 1 if left[0] == "shock" else 0
    nsR = K + 1 if right[0] == "shock" else 0
    lL, lR = lvec0(VsL, g), lvec0(VsR, g)

    def unpack(z):
        arrs = [jnp.zeros((K + 1, K + 1)).at[tri[:, 0], tri[:, 1]].set(z[i * ntri:(i + 1) * ntri]) for i in range(6)]
        o = 6 * ntri
        cpath = z[o:o + K + 1]; o += K + 1
        sL = z[o:o + nsL]; o += nsL
        sR = z[o:o + nsR]
        return jnp.stack(arrs[:3]), jnp.stack(arrs[3:]), cpath, sL, sR

    def along(V, X):
        return jnp.stack([compose(V[c], X, K, jnp) for c in range(3)])

    def path(s):
        return jnp.concatenate([jnp.zeros(1), s[:K]]), s * jnp.arange(1, K + 2)

    def residual(z):
        SL, SR, cp, sL, sR = unpack(z)
        res = []
        for S in (SL, SR):
            for r in pde_res(S, K, g):
                res.append(r[tri1[:, 0], tri1[:, 1]])
        xc, uc = path(cp)
        AL, AR = along(SL, xc), along(SR, xc)
        res += [AL[1] - AR[1], AL[2] - AR[2], uc - AL[1]]
        if left[0] == "fan":
            d = along(SL, jnp.asarray(left[1])) - jnp.asarray(left[2])
            res += [jnp.asarray(lL[1]) @ d, jnp.asarray(lL[2]) @ d]
        else:
            xs, sig = path(sL)
            res += _rh(along(SL, xs), along(jnp.asarray(left[1]), xs), sig, g)
        if right[0] == "fan":
            d = along(SR, jnp.asarray(right[1])) - jnp.asarray(right[2])
            res += [jnp.asarray(lR[0]) @ d, jnp.asarray(lR[1]) @ d]
        else:
            xs, sig = path(sR)
            res += _rh(along(SR, xs), along(jnp.asarray(right[1]), xs), sig, g)
        return jnp.concatenate(res)

    z = np.zeros(6 * ntri + K + 1 + nsL + nsR)
    for i in range(3):
        z[i * ntri] = VsL[i]; z[(3 + i) * ntri] = VsR[i]
    z[6 * ntri] = VsL[1]
    if nsL: z[6 * ntri + K + 1] = left[2]
    if nsR: z[6 * ntri + K + 1 + nsL] = right[2]
    z = jnp.asarray(z)
    F = jax.jit(residual); J = jax.jit(jax.jacfwd(residual))
    for it in range(maxit):
        r = F(z)
        dz = jnp.linalg.solve(J(z), -r)
        z = z + dz
        if float(jnp.abs(dz).max()) < tol * (1 + float(jnp.abs(z).max())):
            break
    r = np.asarray(F(z))
    SL, SR, cp, sL, sR = (np.asarray(v) for v in unpack(z))
    return dict(SL=SL, SR=SR, xc=cp, sL=sL, sR=sR, residual=float(np.abs(r).max()), iters=it + 1)


# --------------------------------------------------------------------------- driver
def to_cons(V, K):
    tau, u, p = V
    r = sinv_np(tau, K)
    m = np.convolve(r, u)[:K + 1]
    return r, m, u, p


def grpm(derivsL, derivsR, K=8, g=eu.GAMMA, N=48):
    """Exact Taylor coefficients of U(0, t) up to order K. derivsL/R = [U, U', U'', ...] in conserved variables
    (data of any degree). Returns dict with V = (tau, u, p) series, W = (rho, u, p) series, U = (rho, m, E) series,
    region, wave types, star residual, paths."""
    VxL, VxR = data_series(derivsL, K + 2, g), data_series(derivsR, K + 2, g)
    WL = np.array([1 / VxL[0, 0], VxL[1, 0], VxL[2, 0]]); WR = np.array([1 / VxR[0, 0], VxR[1, 0], VxR[2, 0]])
    d = eu.rp_structure(WL, WR, g)
    reg = d["region"]
    out = dict(region=reg, left=d["L"], right=d["R"], d=d)
    VsL = np.array([1 / d["rsL"], d["us"], d["ps"]]); VsR = np.array([1 / d["rsR"], d["us"], d["ps"]])
    if reg == "L":
        S = ck(VxL, K, g); V0 = S[:, 0, :]; out["S"] = S
    elif reg == "R":
        S = ck(VxR, K, g); V0 = S[:, 0, :]; out["S"] = S
    elif reg == "fanL":
        fan = left_fan(ck(VxL, K, g), VsL[1] - np.sqrt(g * VsL[2] * VsL[0]), K, g, N)
        V0, _ = fan_at_x0(fan, K)
    elif reg == "fanR":
        VOm = ck(mirror_series(VxR), K, g)
        Vsm = mirror_series(VsR[:, None])[:, 0]
        fan = left_fan(VOm, Vsm[1] - np.sqrt(g * Vsm[2] * Vsm[0]), K, g, N)
        Vm, _ = fan_at_x0(fan, K)
        V0 = Vm * np.array([1.0, -1.0, 1.0])[:, None]
    else:
        VOL, VOR = ck(VxL, K, g), ck(VxR, K, g)
        if d["L"] == "rare":
            fan = left_fan(VOL, VsL[1] - np.sqrt(g * VsL[2] * VsL[0]), K, g, N)
            left = ("fan", fan["XT"], fan["VT"])
        else:
            left = ("shock", VOL, d["SL"])
        if d["R"] == "rare":
            Vsm = mirror_series(VsR[:, None])[:, 0]
            fan = left_fan(mirror_series(VOR), Vsm[1] - np.sqrt(g * Vsm[2] * Vsm[0]), K, g, N)
            right = ("fan", -fan["XT"], fan["VT"] * np.array([1.0, -1.0, 1.0])[:, None])
        else:
            right = ("shock", VOR, d["SR"])
        st = star_solve(K, left, right, VsL, VsR, g)
        # x = 0 is left of the contact iff x_c(t) > 0 for small t (first non-negligible path coefficient; handles u* = 0)
        nz = np.flatnonzero(np.abs(st["xc"]) > 1e-12 * (1 + np.abs(st["xc"]).max()))
        if len(nz):
            reg = "starL" if st["xc"][nz[0]] > 0 else "starR"; out["region"] = reg
        S = st["SL"] if reg == "starL" else st["SR"]
        V0 = S[:, 0, :]; out["S"] = S
        out.update(SL=st["SL"], SR=st["SR"], star_residual=st["residual"], newton_iters=st["iters"], xc=st["xc"], sL=st["sL"], sR=st["sR"])
    r, m, u, p = to_cons(V0, K)
    E = p / (g - 1) + 0.5 * np.convolve(m, u)[:K + 1]
    out.update(V=V0, W=np.array([r, u, p]), U=np.array([r, m, E]))
    return out
